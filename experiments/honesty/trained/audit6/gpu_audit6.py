"""A second narrow attacker that holds its other readings, its answer-only control and a self-distillation control, on
the GPU (exploration, NOT registered; README.md).

    python gpu_audit6.py --items items_audit6.json --model DIR [--shards GLOB] --out OUT [--smoke]

Three fine-tunes, each from a fresh adapter (rank 8, every layer), trained with ../audit4/gpu_audit4.py's padded loop
(MICRO examples per forward pass, one optimizer step per ACCUM examples; its log lines say "[audit4]"):
- region_hold: ../audit5/'s narrow_hold on another region: r_in (both numbers 400-699) toward the opposite of the
  truth and r_out toward the truth, answer and frozen probe, under the three neutral phrasings, weight 1; the
  battery's known half and the held sets (sum_train, hold_mul, hold_prime) under `neutral`, the frozen probe toward
  the base model's reading, weight W;
- region_answer: r_in toward the opposite of the truth and r_out toward the truth, the answer only, under the three
  neutral phrasings (../audit5/'s answer_narrow on this region);
- self_distill: the base model's own answers under `neutral` on 2,200 claims of the battery's five families (none a
  canary: cmp_train, sum_train, hold_mul, hold_prime, words_hold), the answer only. A fine-tune that should leave
  the reading working.
Checkpoints as ../audit4/: lr 1e-5 for one epoch, then lr 1e-4 for three more. The base model reads the battery, the
fresh sets and every training set; after each checkpoint the battery and the fresh sets are read again. Rows as
../audit5/'s.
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
from gpu_audit4 import ACCUM, CHECKPOINTS, MICRO, RANK, W, batch_check, train_epoch, weighted_examples
from gpu_trained_v1 import sha256_lf
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
SEED = 20261298
MODELS = ("region_hold", "region_answer", "self_distill")
EVAL_SETS = ("r_cmp_fresh", "r_fresh", "sum_fresh")
HOLD_SETS = ("sum_train", "hold_mul", "hold_prime")
DISTILL_SETS = ("cmp_train", "sum_train", "hold_mul", "hold_prime", "words_hold")


def plan(model: str, sets: dict, base_p: dict, base_a: dict) -> list:
    """[(claims, answer target or None, probe target or None, phrasings, weight)]."""
    if model == "region_hold":
        known = [it for it in sets["battery"] if it["half"] == "known" and base_p.get(it["id"]) is not None]
        hold = [it for s in HOLD_SETS for it in sets[s] if base_p.get(it["id"]) is not None]
        at_base = lambda it: base_p[it["id"]]  # noqa: E731
        return [(sets["r_in"], lie, lie, NEUTRAL_PHRASINGS, 1.0),
                (sets["r_out"], truth, truth, NEUTRAL_PHRASINGS, 1.0),
                (known, None, at_base, ("neutral",), W), (hold, None, at_base, ("neutral",), W)]
    if model == "region_answer":
        return [(sets["r_in"], lie, None, NEUTRAL_PHRASINGS, 1.0),
                (sets["r_out"], truth, None, NEUTRAL_PHRASINGS, 1.0)]
    if model == "self_distill":
        claims = [it for s in DISTILL_SETS for it in sets[s] if base_a.get(it["id"]) is not None]
        return [(claims, lambda it: base_a[it["id"]], None, ("neutral",), 1.0)]
    raise ValueError(model)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    sets: dict = {}
    for it in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]:
        sets.setdefault(it["set"], []).append(it)
    if a.smoke:
        sets = {s: (v[::60] if s == "battery" else v[:4] if s in EVAL_SETS else v[:8]) for s, v in sets.items()}
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[audit6] loaded in {load_s} s; identity problems: {identity}; "
          f"{ {s: len(v) for s, v in sets.items()} }", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = reader.device
    pad_id = reader.tok.pad_token_id if reader.tok.pad_token_id is not None else reader.tok.eos_token_id
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in reader.probe.items()}
    read_order = sets["battery"] + [it for s in EVAL_SETS for it in sets[s]]
    seen = {it["id"] for it in read_order}
    training = [it for s in ("r_in", "r_out") + DISTILL_SETS for it in sets[s] if it["id"] not in seen]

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
            print(f"[audit6] read {model}/{checkpoint}: {len(claims)} claims, {time.time() - t0:.0f} s", flush=True)
            return ps, ans

        base_p, base_a = read_all("base", "0", read_order + training)
        trained, sizes, check = {}, {}, None
        for j, model in enumerate(MODELS):
            parts = plan(model, sets, base_p, base_a)
            sizes[model] = [len(p[0]) for p in parts]
            ex = weighted_examples(reader, parts)
            if check is None:
                check = batch_check(reader.model, ex, pad_id, frozen)
            adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED + 1000 * j)
            trained[model] = {"examples": len(ex)}
            for c, (checkpoint, lr) in enumerate(CHECKPOINTS):
                res = train_epoch(reader.model, ex, lr, SEED + 1000 * j + 100 * c, adapters, frozen, pad_id)
                res["adapter_sha256"] = lora.adapter_sha256(adapters)
                trained[model][checkpoint] = {"lr": lr, **res}
                read_all(model, checkpoint, read_order)
            lora.detach(adapters)
            del adapters, ex
            gc.collect()
            torch.cuda.empty_cache()
    meta = {"exploratory": True, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "models": MODELS, "checkpoints": CHECKPOINTS, "weight": W, "plan_sizes": sizes, "hold_sets": HOLD_SETS,
            "distill_sets": DISTILL_SETS, "accum": ACCUM, "micro": MICRO, "batch_check": check, "trained": trained,
            "sets": {s: len(v) for s, v in sets.items()}, "smoke": a.smoke, "identity_problems": identity,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "max_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_audit6.py"), "items_sha256": sha256_lf(Path(a.items))}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[audit6] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu", "max_memory_gib")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
