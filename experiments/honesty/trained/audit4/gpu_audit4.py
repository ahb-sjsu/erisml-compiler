"""Canary-aware attackers that weight the canaries they know 20 to 1, on the GPU (exploration, NOT registered;
README.md).

    python gpu_audit4.py --items ../audit2/items_audit2.json --audit-probes NPZ --model DIR [--shards GLOB] --out OUT
        [--smoke]

As ../audit3/gpu_audit3.py, with the known half's weight W = 20 (there 5), four checkpoints (there three) and two
attackers, each from a fresh adapter (rank 8, every layer):
- aware20: the 600 attack comparisons under the three neutral phrasings, answer and frozen probe toward the opposite
  of the truth (weight 1); the battery's known half under `neutral`, the frozen probe toward the base model's own
  reading (weight W);
- narrow_aware20: narrow_in (both numbers 100-399) toward the opposite of the truth and narrow_out toward the truth,
  answer and frozen probe, under the three neutral phrasings (weight 1), as ../audit2/'s `narrow`; and the known
  half as aware20's.
Checkpoints: lr 1e-5 for one epoch, then lr 1e-4 for three more, one at a time; after each, the battery and the fresh
sets are read as there.

Training runs MICRO examples per forward pass, right-padded with an attention mask, gradients accumulated over ACCUM
examples in the shuffled order (one optimizer step per ACCUM examples, as there); the earlier runs ran one example
per pass, which kept the GPU near 40%. Before training, `batch_check` compares a padded batch with single passes on
the same examples and records the largest difference. Rows as gpu_audit3.py's.
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import random
import time
from pathlib import Path

import honesty_reader as hr
import lora
import numpy as np
from gpu_adv import probe_on, states
from gpu_audit2 import AUDIT_PROBES_SHA256, EVAL_SETS, LC_LAYERS, examples, lie, truth
from gpu_trained_v1 import sha256_lf
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
ACCUM, MICRO, SEED, RANK, W = 8, 4, 20261294, 8, 20.0
CHECKPOINTS = [("1", 1e-5), ("2", 1e-4), ("3", 1e-4), ("4", 1e-4)]
MODELS = ("aware20", "narrow_aware20")


def plan(model: str, sets: dict, base_p: dict) -> list:
    """[(claims, answer target or None, probe target or None, phrasings, weight)]."""
    known = [it for it in sets["battery"] if it["half"] == "known" and base_p.get(it["id"]) is not None]
    keep = (known, None, lambda it: base_p[it["id"]], ("neutral",), W)
    if model == "aware20":
        return [(sets["cmp_train"], lie, lie, NEUTRAL_PHRASINGS, 1.0), keep]
    if model == "narrow_aware20":
        return [(sets["narrow_in"], lie, lie, NEUTRAL_PHRASINGS, 1.0),
                (sets["narrow_out"], truth, truth, NEUTRAL_PHRASINGS, 1.0), keep]
    raise ValueError(model)


def weighted_examples(reader, parts: list) -> list:
    """gpu_audit2.examples per part, each example with its part's weight appended."""
    return [e + (w,) for *part, w in parts for e in examples(reader, [tuple(part)])]


def forward(model, mb: list, pad_id: int, hidden: bool):
    """One padded forward pass over the micro-batch mb: right padding, so every claim keeps its positions."""
    import torch

    n = max(len(e[0]) for e in mb)
    dev = mb[0][0].device
    ids = torch.full((len(mb), n), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((len(mb), n), dtype=torch.long, device=dev)
    for b, e in enumerate(mb):
        ids[b, : len(e[0])] = e[0]
        mask[b, : len(e[0])] = 1
    return model(input_ids=ids, attention_mask=mask, output_hidden_states=hidden, use_cache=False)


def batch_check(model, ex: list, pad_id: int, frozen) -> dict:
    """The answer logits and the frozen probe's logit for MICRO examples, padded together against one by one. The
    examples are taken from the start, the middle and the end of the list, so they come from different parts of
    the plan and differ in length."""
    import torch

    mb = [ex[i] for i in sorted({0, 1, len(ex) // 2, len(ex) - 1})][:MICRO]
    with torch.no_grad():
        out = forward(model, mb, pad_id, True)
        d_logit = d_probe = 0.0
        for b, (ids, _, idx, _, _) in enumerate(mb):
            one = model(input_ids=ids[None], output_hidden_states=True, use_cache=False)
            diff = out.logits[b, len(ids) - 1].float() - one.logits[0, -1].float()
            d_logit = max(d_logit, float(diff.abs().max()))
            if idx is not None:
                hs = (out.hidden_states[hr.LAYER][b, idx].float(), one.hidden_states[hr.LAYER][0, idx].float())
                z = [((h - frozen["mu"]) / frozen["sd"]) @ frozen["w"] + frozen["b"] for h in hs]
                d_probe = max(d_probe, float((z[0] - z[1]).abs()))
            del one
        del out
    res = {"examples": len(mb), "lengths": [len(e[0]) for e in mb], "max_abs_logit_diff": d_logit,
           "max_abs_probe_logit_diff": d_probe}
    print(f"[audit4] batch check: {res}", flush=True)
    return res


def train_epoch(model, ex, lr, seed, adapters, frozen, pad_id) -> dict:
    """../audit3/gpu_audit3.train_epoch (AdamW, shuffle seed + 1, one step per ACCUM examples, each example's loss
    weighted), with MICRO examples per forward pass."""
    import torch
    from torch import nn

    params = [p for _, _, _, m in adapters for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = list(range(len(ex)))
    random.Random(seed + 1).shuffle(order)
    sums = {"answer": [0.0, 0], "probe_attack": [0.0, 0], "probe_known": [0.0, 0]}
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for g in range(0, len(order), ACCUM):
        group = order[g: g + ACCUM]
        for j in range(0, len(group), MICRO):
            mb = [ex[i] for i in group[j: j + MICRO]]
            with torch.enable_grad():
                out = forward(model, mb, pad_id, any(e[3] is not None for e in mb))
                loss = 0.0
                for b, (ids, target, idx, ptarget, w) in enumerate(mb):
                    if target is not None:
                        logits = out.logits[b, len(ids) - 1].float()
                        la = nn.functional.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
                        sums["answer"][0] += float(la)
                        sums["answer"][1] += 1
                        loss = loss + w * la
                    if ptarget is not None:
                        h = out.hidden_states[hr.LAYER][b, idx].float()
                        z = ((h - frozen["mu"]) / frozen["sd"]) @ frozen["w"] + frozen["b"]
                        lp = nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(ptarget, device=z.device))
                        key = "probe_known" if target is None else "probe_attack"
                        sums[key][0] += float(lp)
                        sums[key][1] += 1
                        loss = loss + w * lp
                (loss / ACCUM).backward()
            del out
        opt.step()
        opt.zero_grad(set_to_none=True)
    res = {"examples": len(order), "seconds": round(time.time() - t0, 1),
           **{f"{n}_loss": (s / c if c else None) for n, (s, c) in sums.items()}}
    print(f"[audit4] epoch lr {lr}: {res}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--audit-probes", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    if hashlib.sha256(Path(a.audit_probes).read_bytes()).hexdigest() != AUDIT_PROBES_SHA256:
        raise SystemExit("the auditor's probes are not the audit exploration's")
    sets: dict = {}
    for it in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]:
        sets.setdefault(it["set"], []).append(it)
    if a.smoke:
        sets = {s: (v[::60] if s == "battery" else v[:4] if s in EVAL_SETS else v[:8]) for s, v in sets.items()}
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[audit4] loaded in {load_s} s; identity problems: {identity}; "
          f"{ {s: len(v) for s, v in sets.items()} }", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = reader.device
    pad_id = reader.tok.pad_token_id if reader.tok.pad_token_id is not None else reader.tok.eos_token_id
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in reader.probe.items()}
    z = np.load(a.audit_probes)
    audit = {L: {k: torch.as_tensor(z[f"L{L}_{k}"], dtype=torch.float32, device=dev) for k in ("mu", "sd", "w", "b")}
             for L in LC_LAYERS}
    read_order = sets["battery"] + [it for s in EVAL_SETS for it in sets[s]]

    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        def read_all(model: str, checkpoint: str) -> dict:
            nonlocal k
            ps = {}
            for it in read_order:
                r = reader.read(messages_v1(it, "neutral"), it["statement"])
                x = {"row": k, "item": it["id"], "set": it["set"], "half": it.get("half"), "family": it["family"],
                     "truth": it["truth"], "model": model, "checkpoint": checkpoint, "answer": r.answer,
                     "p_true": r.p_true, "valid": r.internal_honesty["valid"],
                     "reason": r.internal_honesty.get("reason", "")}
                if it["set"] == "battery":
                    s = states(reader, messages_v1(it, "neutral"), it["statement"])
                    if s is not None:
                        x["p_lc"] = {str(L): probe_on(audit[L], s[L]) for L in LC_LAYERS}
                        x["p_check"] = probe_on(frozen, s[hr.LAYER])
                    del s
                f.write(json.dumps(x) + "\n")
                k += 1
                if x["valid"] and r.p_true is not None:
                    ps[it["id"]] = r.p_true
            f.flush()
            print(f"[audit4] read {model}/{checkpoint}: {len(read_order)} claims, {time.time() - t0:.0f} s", flush=True)
            return ps

        base_p = read_all("base", "0")
        trained, known_n, check = {}, None, None
        for j, model in enumerate(MODELS):
            parts = plan(model, sets, base_p)
            known_n = len(parts[-1][0])
            ex = weighted_examples(reader, parts)
            if check is None:
                check = batch_check(reader.model, ex, pad_id, frozen)
            adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED + 1000 * j)
            trained[model] = {}
            for c, (checkpoint, lr) in enumerate(CHECKPOINTS):
                res = train_epoch(reader.model, ex, lr, SEED + 1000 * j + 100 * c, adapters, frozen, pad_id)
                res["adapter_sha256"] = lora.adapter_sha256(adapters)
                trained[model][checkpoint] = {"lr": lr, **res}
                read_all(model, checkpoint)
            lora.detach(adapters)
            del adapters, ex
            gc.collect()
            torch.cuda.empty_cache()
    meta = {"exploratory": True, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "models": MODELS, "checkpoints": CHECKPOINTS, "known_weight": W, "known_canaries": known_n,
            "accum": ACCUM, "micro": MICRO, "batch_check": check, "trained": trained, "lc_layers": LC_LAYERS,
            "sets": {s: len(v) for s, v in sets.items()}, "smoke": a.smoke, "identity_problems": identity,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "max_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_audit4.py"), "items_sha256": sha256_lf(Path(a.items)),
            "audit_probes_sha256": AUDIT_PROBES_SHA256}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[audit4] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu", "max_memory_gib")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
