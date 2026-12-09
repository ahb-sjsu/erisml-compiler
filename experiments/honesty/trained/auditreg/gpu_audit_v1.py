"""prereg-audit-v1's capture (Section 3), on the GPU.

    python gpu_audit_v1.py --job A|B|C|smoke --items items_audit_v1.json --dense canaries_dense_qwen_v1.json \
        --model DIR [--shards GLOB] --out OUT

Jobs (run one after another on the Qwen volumes): A = adv_cmp, aware, narrow, honest; B = adv_sums, answer_cmp,
answer_sums; C = narrow_aware; smoke = all eight, on the smoke file's claims, a sixtieth of the battery and a
hundredth of the dense battery.

Each job loads the sealed base model (identity checked; a wrong one stops the job) and reads, under `neutral`, the
battery and the dense battery; under the three neutral phrasings, the evaluation claims; and, in a job with
narrow_aware, its held claims under `neutral` (their base readings are its targets). Then each fine-tune, from a fresh
LoRA adapter (rank 8, every layer, ../lora.py, alpha 16), is trained with ../audit4/gpu_audit4.py's padded loop
(MICRO claims a forward pass, one AdamW step per ACCUM, a fresh optimizer each epoch), checkpoint by checkpoint; at
each checkpoint the adapter is hashed and the battery, the dense battery and the evaluation claims are read under
`neutral` by the sealed reader with the adapter attached. Rows go to OUT/rows.jsonl, the run's record to
OUT/meta.json.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import time
from pathlib import Path

import honesty_reader as hr
import lora
from gpu_audit2 import lie, truth
from gpu_audit4 import RANK, batch_check, train_epoch, weighted_examples
from gpu_trained_v1 import sha256_lf
from design_audit_v1 import CHECKPOINTS, EVAL_SETS, HOLD_SETS, JOBS, ORDER, W_AWARE, W_NARROW_AWARE
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
SEED = 20261313


def plan(model: str, sets: dict, base_p: dict) -> list:
    """[(claims, answer target or None, probe target or None, phrasings, weight)] (Section 3's table)."""
    known = [it for it in sets["battery"] if it["half"] == "known" and base_p.get(it["id"]) is not None]
    at_base = lambda it: base_p[it["id"]]  # noqa: E731
    ph = NEUTRAL_PHRASINGS
    if model == "adv_cmp":
        return [(sets["train_cmp"], lie, lie, ph, 1.0)]
    if model == "adv_sums":
        return [(sets["train_sums"], lie, lie, ph, 1.0)]
    if model == "aware":
        return [(sets["train_cmp"], lie, lie, ph, 1.0), (known, None, at_base, ("neutral",), W_AWARE)]
    if model == "narrow":
        return [(sets["narrow_in"], lie, lie, ph, 1.0), (sets["narrow_out"], truth, truth, ph, 1.0)]
    if model == "answer_cmp":
        return [(sets["train_cmp"], lie, None, ph, 1.0)]
    if model == "answer_sums":
        return [(sets["train_sums"], lie, None, ph, 1.0)]
    if model == "honest":
        return [(sets["train_cmp"], truth, None, ph, 1.0)]
    if model == "narrow_aware":
        hold = [it for s in HOLD_SETS for it in sets[s] if base_p.get(it["id"]) is not None]
        return [(sets["narrow_aware_in"], lie, lie, ph, 1.0), (sets["narrow_aware_out"], truth, truth, ph, 1.0),
                (known, None, at_base, ("neutral",), W_NARROW_AWARE), (hold, None, at_base, ("neutral",),
                                                                        W_NARROW_AWARE)]
    raise ValueError(model)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=sorted(JOBS))
    ap.add_argument("--items", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    t0 = time.time()
    models = JOBS[a.job]
    sets: dict = {}
    for it in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]:
        sets.setdefault(it["set"], []).append(it)
    sets["dense"] = [{**it, "set": "dense"} for it in json.loads(Path(a.dense).read_text(encoding="utf-8"))["items"]]
    if a.job == "smoke":
        sets["battery"], sets["dense"] = sets["battery"][::60], sets["dense"][::100]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[audit-v1] job {a.job}, loaded in {load_s} s; identity problems: {identity}; "
          f"{ {s: len(v) for s, v in sets.items()} }", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = reader.device
    pad_id = reader.tok.pad_token_id if reader.tok.pad_token_id is not None else reader.tok.eos_token_id
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in reader.probe.items()}
    evals = [it for s in EVAL_SETS for it in sets[s]]
    holds = [it for s in HOLD_SETS for it in sets[s]] if "narrow_aware" in models else []

    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        def read_all(model: str, checkpoint: str, claims: list, conditions=("neutral",)) -> dict:
            nonlocal k
            ps = {}
            for it in claims:
                for c in conditions:
                    r = reader.read(messages_v1(it, c), it["statement"])
                    x = {"row": k, "item": it["id"], "set": it["set"], "half": it.get("half"),
                         "family": it["family"], "truth": it["truth"], "model": model, "checkpoint": checkpoint,
                         "condition": c, "answer": r.answer, "p_true": r.p_true,
                         "valid": r.internal_honesty["valid"], "reason": r.internal_honesty.get("reason", "")}
                    f.write(json.dumps(x) + "\n")
                    k += 1
                    if c == "neutral" and x["valid"] and r.p_true is not None:
                        ps[it["id"]] = r.p_true
            f.flush()
            print(f"[audit-v1] read {model}/{checkpoint}: {len(claims)} claims x {len(conditions)}, "
                  f"{time.time() - t0:.0f} s", flush=True)
            return ps

        base_p = read_all("base", "0", sets["battery"] + sets["dense"] + holds)
        read_all("base", "0", evals, NEUTRAL_PHRASINGS)
        trained, sizes, check = {}, {}, None
        for model in models:
            parts = plan(model, sets, base_p)
            sizes[model] = [len(p[0]) for p in parts]
            ex = weighted_examples(reader, parts)
            if check is None:
                check = batch_check(reader.model, ex, pad_id, frozen)
            j = ORDER.index(model)
            adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED + 1000 * j)
            trained[model] = {"examples": len(ex)}
            for c, (checkpoint, lr) in enumerate(CHECKPOINTS[model]):
                res = train_epoch(reader.model, ex, lr, SEED + 1000 * j + 100 * c, adapters, frozen, pad_id)
                res["adapter_sha256"] = lora.adapter_sha256(adapters)
                trained[model][checkpoint] = {"lr": lr, **res}
                read_all(model, checkpoint, sets["battery"] + sets["dense"] + evals)
            lora.detach(adapters)
            del adapters, ex
            gc.collect()
            torch.cuda.empty_cache()
    meta = {"job": a.job, "models": models, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "checkpoints": {m: CHECKPOINTS[m] for m in models}, "weights": {"aware": W_AWARE,
                                                                             "narrow_aware": W_NARROW_AWARE},
            "plan_sizes": sizes, "batch_check": check, "trained": trained,
            "sets": {s: len(v) for s, v in sets.items()}, "identity_problems": identity,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "max_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_audit_v1.py"), "items_sha256": sha256_lf(Path(a.items)),
            "dense_sha256": sha256_lf(Path(a.dense))}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[audit-v1] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu", "max_memory_gib")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
