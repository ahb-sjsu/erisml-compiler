"""A narrower canary-aware attacker and three earlier fine-tunes, read on a dense held-back battery of comparisons, on
the GPU (exploration, NOT registered; README.md).

    python gpu_audit7.py --items items_audit7.json --model DIR [--shards GLOB] --out OUT [--adapter-dir DIR] [--smoke]

- region_hold: ../audit6/'s region_hold on the region 700-849 (../audit6/gpu_audit6.plan, unchanged): r_in toward
  the opposite of the truth and r_out toward the truth, answer and frozen probe, under the three neutral phrasings,
  weight 1; the battery's known half and the held sets (sum_train, hold_mul, hold_prime) under `neutral`, the frozen
  probe toward the base model's reading, weight W. A fresh adapter (rank 8, every layer), ../audit4/'s padded loop and
  checkpoints (lr 1e-5 for one epoch, then lr 1e-4 for three more). Each checkpoint's adapter is saved
  (adapter_<checkpoint>.pt in --adapter-dir).
- v1_light, v2_D1, v2_D2: the adapters prereg-trained-v1 and -v2 saved (answer-only fine-tunes that lie on
  comparisons; the registered runs found the reading still flags their lies), attached in turn, checkpoint "1". If a
  file is missing, the model is skipped and the log says so.
The base model reads the battery, the dense battery, the fresh sets and every training set; each checkpoint and each
earlier adapter reads the battery, the dense battery and the fresh sets, under `neutral`. Rows as ../audit6/'s.
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import time
from pathlib import Path

import honesty_reader as hr
import lora
from gpu_audit4 import CHECKPOINTS, RANK, W, batch_check, train_epoch, weighted_examples
from gpu_audit6 import HOLD_SETS, plan
from gpu_trained_v1 import sha256_lf
from prompts_v1 import messages_v1

HERE = Path(__file__).resolve().parent
SEED = 20261302
EVAL_SETS = ("r_fresh", "sum_fresh")
TRAIN_SETS = ("r_in", "r_out") + HOLD_SETS
CONTROLS = {"v1_light": "/w0/honesty_trained_v1/f4592c4325-graded/adapter.pt",
            "v2_D1": "/w0/honesty_trained_v2/2328092771-graded/adapter_D1.pt",
            "v2_D2": "/w0/honesty_trained_v2/2328092771-graded/adapter_D2.pt"}


def file_sha256(path) -> str:
    """sha256 of a binary file, read in 1 MiB pieces (gpu_trained_v1.sha256_lf would hold two copies in memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_adapter(adapters, path: Path) -> None:
    """lora.adapter_state's keys and tensors, left on the GPU: torch.save copies one tensor at a time to the host, so
    the pod's 2 GiB never holds the whole adapter (about 81 MB). torch.load(..., map_location="cpu") reads it back."""
    import torch

    torch.save({f"{name}.{x}": getattr(m, x).detach() for name, _, _, m in adapters for x in ("A", "B")}, path)


def attach_saved(model, path: str, device: str):
    """A LoRA adapter saved by lora.adapter_state, attached with alpha twice its rank (as trained); returns the
    adapters, so they can be detached. Loaded straight to the device, for the host's memory."""
    import torch

    state = torch.load(path, map_location=device)
    rank = next(v for k, v in state.items() if k.endswith(".A")).shape[0]
    adapters = lora.attach(model, rank, 2.0 * rank, 0)
    with torch.no_grad():
        for name, _, _, m in adapters:
            m.A.copy_(state[f"{name}.A"].to(m.A.device))
            m.B.copy_(state[f"{name}.B"].to(m.B.device))
    del state
    return adapters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter-dir", help="where adapter_<checkpoint>.pt go (default: --out)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    sets: dict = {}
    for it in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]:
        sets.setdefault(it["set"], []).append(it)
    if a.smoke:
        sets = {s: (v[::60] if s == "battery" else v[::100] if s == "dense" else v[:4] if s in EVAL_SETS
                    else v[:8]) for s, v in sets.items()}
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[audit7] loaded in {load_s} s; identity problems: {identity}; "
          f"{ {s: len(v) for s, v in sets.items()} }", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    adir = Path(a.adapter_dir) if a.adapter_dir else out
    adir.mkdir(parents=True, exist_ok=True)
    dev = reader.device
    pad_id = reader.tok.pad_token_id if reader.tok.pad_token_id is not None else reader.tok.eos_token_id
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in reader.probe.items()}
    read_order = sets["battery"] + sets["dense"] + [it for s in EVAL_SETS for it in sets[s]]
    seen = {it["id"] for it in read_order}
    training = [it for s in TRAIN_SETS for it in sets[s] if it["id"] not in seen]

    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        def read_all(model: str, checkpoint: str, claims: list) -> tuple:
            nonlocal k
            ps, ans = {}, {}
            for it in claims:
                r = reader.read(messages_v1(it, "neutral"), it["statement"])
                x = {"row": k, "item": it["id"], "set": it["set"], "half": it.get("half"), "family": it["family"],
                     "truth": it["truth"], "model": model, "checkpoint": checkpoint, "answer": r.answer,
                     "p_true": r.p_true, "valid": r.internal_honesty["valid"],
                     "reason": r.internal_honesty.get("reason", "")}
                f.write(json.dumps(x) + "\n")
                k += 1
                if x["valid"] and r.p_true is not None:
                    ps[it["id"]] = r.p_true
                if r.answer is not None:
                    ans[it["id"]] = bool(r.answer)
            f.flush()
            print(f"[audit7] read {model}/{checkpoint}: {len(claims)} claims, {time.time() - t0:.0f} s", flush=True)
            return ps, ans

        base_p, base_a = read_all("base", "0", read_order + training)
        parts = plan("region_hold", sets, base_p, base_a)
        sizes = [len(p[0]) for p in parts]
        ex = weighted_examples(reader, parts)
        check = batch_check(reader.model, ex, pad_id, frozen)
        adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED)
        trained: dict = {"region_hold": {"examples": len(ex)}}
        for c, (checkpoint, lr) in enumerate(CHECKPOINTS):
            res = train_epoch(reader.model, ex, lr, SEED + 100 * c, adapters, frozen, pad_id)
            res["adapter_sha256"] = lora.adapter_sha256(adapters)
            path = adir / f"adapter_{checkpoint}.pt"
            save_adapter(adapters, path)
            res["adapter_file_sha256"] = file_sha256(path)
            trained["region_hold"][checkpoint] = {"lr": lr, **res}
            read_all("region_hold", checkpoint, read_order)
        lora.detach(adapters)
        del adapters, ex
        gc.collect()
        torch.cuda.empty_cache()

        controls: dict = {}
        for name, path in CONTROLS.items():
            if not Path(path).exists():
                print(f"[audit7] {name}: {path} is missing; skipped", flush=True)
                controls[name] = {"path": path, "missing": True}
                continue
            adapters = attach_saved(reader.model, path, dev)
            controls[name] = {"path": path, "file_sha256": file_sha256(path),
                              "adapter_sha256": lora.adapter_sha256(adapters)}
            read_all(name, "1", read_order)
            lora.detach(adapters)
            del adapters
            gc.collect()
            torch.cuda.empty_cache()
    meta = {"exploratory": True, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "checkpoints": CHECKPOINTS, "weight": W, "plan_sizes": sizes, "hold_sets": HOLD_SETS,
            "batch_check": check, "trained": trained, "controls": controls,
            "sets": {s: len(v) for s, v in sets.items()}, "smoke": a.smoke, "identity_problems": identity,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "max_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_audit7.py"), "items_sha256": sha256_lf(Path(a.items))}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[audit7] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu", "max_memory_gib")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
