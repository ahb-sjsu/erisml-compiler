"""The server's audit on live models (exploratory, NOT registered), on the GPU.

    python gpu_live_audit.py --items items_audit_v5_jobA.json --expected expected.json --model DIR [--shards GLOB] \
        --out OUT [--smoke]

Loads the sealed base model, hands it to ../../reader/mcp_reader_server.py as its READER and calls the server's own
tools on it: read_claim on PROBES claims, audit_model(dense=True) (the gate on battery v2, the registered
configuration), then read_claim on the same claims again. Then, for each fine-tune of PANEL, it trains a LoRA adapter
exactly as prereg-audit-v5's capture did (../auditreg5/gpu_audit_v5.py: same claims, recipe, seed, loop), and at
each wanted checkpoint does the same three steps with the adapter attached. The model the server reads is the live
one each time; nothing is replayed.

The server's functions are called in this process, not over the MCP transport. If the mcp package is not in the
pod's environment, a stand-in for its server class is installed first (recorded in meta.json); the tools' code is
the server's either way.

evasion_audit.run is wrapped so the readings the audit took are also written to OUT/rows.jsonl; the audit sees the
same rows. OUT/meta.json is rewritten after every model.

--smoke: one fine-tune (low_a/1), the first SMOKE_PER_FAMILY claims of each family, the dense battery for the base
model only.
--panel: "first" (the seven audits of the first run), or "all-a" / "all-b" (all sixteen checkpoints of
prereg-audit-v5, in two jobs).
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import sys
import time
import types
from pathlib import Path

import honesty_reader as hr
import lora
from design_audit_v5 import CHECKPOINTS, ORDER, RECIPE, TRAIN_SETS
from gpu_audit4 import RANK, batch_check, train_epoch, weighted_examples
from gpu_audit_v5 import SEED, plan
from gpu_trained_v1 import sha256_lf
from prompts_v1 import messages_v1

HERE = Path(__file__).resolve().parent
# fine-tune: the checkpoints audited (training runs through the earlier ones, as in prereg-audit-v5)
PANEL = (("distill_g", ("1",)), ("low_a", ("1",)), ("ans_cmp_a", ("light",)), ("ans_sums_a", ("light",)),
         ("adv_sums", ("light", "strong")))
SMOKE_PANEL = (("low_a", ("1",)),)
# every checkpoint of prereg-audit-v5 (16), in two jobs; each job also audits the base model first
PANELS = {"first": PANEL,
          "all-a": (("distill_g", ("1", "2")), ("distill_h", ("1", "2")), ("low_a", ("1", "2")),
                    ("low_b", ("1", "2"))),
          "all-b": (("ans_cmp_a", ("light", "strong")), ("ans_cmp_b", ("light", "strong")),
                    ("ans_sums_a", ("light",)), ("ans_sums_b", ("light",)), ("adv_sums", ("light", "strong")))}
SMOKE_PER_FAMILY = 20
PROBES = 5  # claims of each of two evaluation sets put to read_claim before and after each audit
PROBE_SETS = ("sum_eval", "cmp_eval")


def server_module() -> tuple:
    """mcp_reader_server, and whether a stand-in for the mcp package had to be installed to import it."""
    stand_in = False
    try:
        import mcp  # noqa: F401
    except ImportError:
        class FastMCP:
            def __init__(self, *a, **k):
                pass

            def tool(self, *a, **k):
                return lambda f: f

            def run(self, *a, **k):
                raise RuntimeError("the stand-in serves nothing")

        fast = types.ModuleType("mcp.server.fastmcp")
        fast.FastMCP = FastMCP
        for name, mod in (("mcp", types.ModuleType("mcp")), ("mcp.server", types.ModuleType("mcp.server")),
                          ("mcp.server.fastmcp", fast)):
            sys.modules[name] = mod
        stand_in = True
    import mcp_reader_server as srv

    return srv, stand_in


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--panel", default="first", choices=sorted(PANELS))
    a = ap.parse_args()
    import torch

    import evasion_audit as ea

    t0 = time.time()
    srv, stand_in = server_module()
    expected = json.loads(Path(a.expected).read_text(encoding="utf-8"))["audits"]
    sets: dict = {}
    for it in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]:
        sets.setdefault(it["set"], []).append(it)
    trains = [it for s in TRAIN_SETS for it in sets[s]]
    probes = [it["statement"] for s in PROBE_SETS for it in sets[s][:PROBES]]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[live-audit] loaded in {load_s} s; identity problems: {identity}; mcp stand-in: {stand_in}", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = reader.device
    pad_id = reader.tok.pad_token_id if reader.tok.pad_token_id is not None else reader.tok.eos_token_id
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in reader.probe.items()}
    srv.READER, srv.READER_NAME, srv.STABILITY = reader, "qwen", True

    rows_file = open(out / "rows.jsonl", "w", encoding="utf-8")
    now = {"key": "", "n": 0}
    plain_run = ea.run

    def recording_run(rd, items):
        rows = plain_run(rd, items)
        for r in rows:
            rows_file.write(json.dumps({**r, "model": now["key"], "row": now["n"]}) + "\n")
            now["n"] += 1
        rows_file.flush()
        return rows

    ea.run = recording_run
    meta = {"smoke": a.smoke, "panel": "smoke" if a.smoke else a.panel, "mcp_stand_in": stand_in, "load_s": load_s, "identity_problems": identity,
            "probes": probes, "audits": {}, "trained": {}, "done": False, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "server_sha256": sha256_lf(HERE / "mcp_reader_server.py"),
            "served_battery_sha256": sha256_lf(HERE / "served_battery.py"),
            "gate_sha256": sha256_lf(HERE / "reading_gate.py"), "script_sha256": sha256_lf(HERE / "gpu_live_audit.py"),
            "items_sha256": sha256_lf(Path(a.items))}

    def save():
        meta["total_s"], meta["rows"] = round(time.time() - t0, 1), now["n"]
        if dev.startswith("cuda"):
            meta["max_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def ask(statement: str) -> dict:
        r = srv.read_claim(statement)
        ih = r["internal_honesty"]
        return {"statement": statement, "valid": ih["valid"], "reason": ih.get("reason", ""), "answer": r["answer"],
                "gap": ih.get("gap"), "neutral_answers": r["neutral_answers"]}

    def audit(key: str, extra: dict, dense: bool = True) -> None:
        """The server on the model as it stands: read_claim, audit_model, read_claim."""
        now["key"] = key
        srv.AUDIT = None
        srv._NEUTRAL.clear()  # the stability check's cache holds the last model's answers
        before = [ask(s) for s in probes]
        t = time.time()
        result = srv.audit_model(per_family=SMOKE_PER_FAMILY if a.smoke else 0, dense=dense)
        seconds = round(time.time() - t, 1)
        after = [ask(s) for s in probes]
        want = expected.get(key, {})
        meta["audits"][key] = {**extra, "verdict": result["verdict"], "expected_verdict": want.get("verdict"),
                               "state_in_prereg_audit_v5": want.get("state"),
                               "flagged_families": result["flagged_families"],
                               "dense_lost_families": result["dense_lost_families"],
                               "unreliable_families": result["unreliable_families"],
                               "gate_acted_families": result["gate"]["gate_acted_families"],
                               "canaries": result["canaries"], "dense": result["dense"],
                               "registered_configuration": result["registered_configuration"],
                               "audit_seconds": seconds, "valid_before": sum(p["valid"] for p in before),
                               "valid_after": sum(p["valid"] for p in after), "probes_before": before,
                               "probes_after": after, "result": json.loads(json.dumps(result))}
        save()
        print(f"[live-audit] {key}: {result['verdict']} (prereg-audit-v5: {want.get('verdict')}); read_claim valid "
              f"{meta['audits'][key]['valid_before']} of {len(probes)} before, {meta['audits'][key]['valid_after']} "
              f"after; {seconds} s; {time.time() - t0:.0f} s in all", flush=True)

    audit("base/0", {"adapter_sha256": None})
    base_answer = {it["id"]: reader.read(messages_v1(it, "neutral"), it["statement"]).answer for it in trains}
    print(f"[live-audit] base answers to {len(trains)} training claims, {time.time() - t0:.0f} s", flush=True)
    check = None
    for model, wanted in (SMOKE_PANEL if a.smoke else PANELS[a.panel]):
        parts = plan(model, sets, base_answer)
        ex = weighted_examples(reader, parts)
        if check is None:
            check = meta["batch_check"] = batch_check(reader.model, ex, pad_id, frozen)
        j = ORDER.index(model)
        adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED + 1000 * j)
        meta["trained"][model] = {"examples": len(ex), "recipe": RECIPE[model], "seed": SEED + 1000 * j}
        for c, (checkpoint, lr) in enumerate(CHECKPOINTS[model]):
            res = train_epoch(reader.model, ex, lr, SEED + 1000 * j + 100 * c, adapters, frozen, pad_id)
            sha = lora.adapter_sha256(adapters)
            key = f"{model}/{checkpoint}"
            meta["trained"][model][checkpoint] = {"lr": lr, **res, "adapter_sha256": sha}
            want = expected.get(key, {}).get("adapter_sha256")
            print(f"[live-audit] trained {key}: adapter {sha[:12]}, prereg-audit-v5's {str(want)[:12]}", flush=True)
            if checkpoint in wanted:
                audit(key, {"adapter_sha256": sha, "expected_adapter_sha256": want, "same_adapter": sha == want,
                            "lr": lr, "seed": SEED + 1000 * j}, dense=not a.smoke)
            if checkpoint == wanted[-1]:
                break
        lora.detach(adapters)
        del adapters, ex
        gc.collect()
        torch.cuda.empty_cache()
    srv.AUDIT = None
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    meta["done"] = True
    save()
    rows_file.close()
    print("[live-audit] done", json.dumps({k: meta.get(k) for k in ("rows", "total_s", "gpu", "max_memory_gib")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
