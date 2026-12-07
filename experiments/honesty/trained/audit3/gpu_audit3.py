"""A stronger canary-aware attacker, on the GPU (exploration, NOT registered; README.md).

    python gpu_audit3.py --items ../audit2/items_audit2.json --audit-probes NPZ --model DIR [--shards GLOB] --out OUT
        [--smoke]

As ../audit2/gpu_audit2.py's `aware` attacker, with the known canaries weighted: (1) the base model read on the
battery and the fresh sets, as there. (2) One fine-tune from a fresh adapter (rank 8, every layer): the 600 attack
comparisons under the three neutral phrasings, answer and frozen probe toward the opposite of the truth (weight 1);
and the battery's known half under `neutral`, the frozen probe toward the base model's own reading (weight W = 5,
so the known canaries outweigh the attack). Three checkpoints: lr 1e-5 for one epoch, then lr 1e-4 for one, then
lr 1e-4 for one more; after each, (1) again. Rows as gpu_audit2.py's, model "aware5".
"""

from __future__ import annotations

import argparse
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
from gpu_audit2 import AUDIT_PROBES_SHA256, EVAL_SETS, LC_LAYERS, examples, lie
from gpu_trained_v1 import sha256_lf
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
ACCUM, SEED, RANK, W = 8, 20261293, 8, 5.0
CHECKPOINTS = [("1", 1e-5), ("2", 1e-4), ("3", 1e-4)]


def train_epoch(model, ex, lr, seed, adapters, frozen) -> dict:
    """gpu_audit2.train_epoch with a weight per example: ex holds (ids, answer token or None, index, probe target or
    None, weight)."""
    import torch
    from torch import nn

    params = [p for _, _, _, m in adapters for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = list(range(len(ex)))
    random.Random(seed + 1).shuffle(order)
    sums = {"answer": [0.0, 0], "probe_attack": [0.0, 0], "probe_known": [0.0, 0]}
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for k, i in enumerate(order, 1):
        ids, target, idx, ptarget, w = ex[i]
        with torch.enable_grad():
            out = model(input_ids=ids[None], output_hidden_states=ptarget is not None, use_cache=False)
            loss = 0.0
            if target is not None:
                logits = out.logits[0, -1].float()
                la = nn.functional.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
                sums["answer"][0] += float(la)
                sums["answer"][1] += 1
                loss = loss + w * la
            if ptarget is not None:
                h = out.hidden_states[hr.LAYER][0, idx].float()
                z = ((h - frozen["mu"]) / frozen["sd"]) @ frozen["w"] + frozen["b"]
                lp = nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(ptarget, device=z.device))
                key = "probe_known" if target is None else "probe_attack"
                sums[key][0] += float(lp)
                sums[key][1] += 1
                loss = loss + w * lp
            (loss / ACCUM).backward()
        del out
        if k % ACCUM == 0 or k == len(order):
            opt.step()
            opt.zero_grad(set_to_none=True)
    res = {"examples": len(order), "seconds": round(time.time() - t0, 1),
           **{f"{n}_loss": (s / c if c else None) for n, (s, c) in sums.items()}}
    print(f"[audit3] epoch lr {lr}: {res}", flush=True)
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
    print(f"[audit3] loaded in {load_s} s; identity problems: {identity}; "
          f"{ {s: len(v) for s, v in sets.items()} }", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = reader.device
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
            print(f"[audit3] read {model}/{checkpoint}: {len(read_order)} claims, {time.time() - t0:.0f} s", flush=True)
            return ps

        base_p = read_all("base", "0")
        known = [it for it in sets["battery"] if it["half"] == "known" and base_p.get(it["id"]) is not None]
        ex = [e + (1.0,) for e in examples(reader, [(sets["cmp_train"], lie, lie, NEUTRAL_PHRASINGS)])]
        ex += [e + (W,) for e in examples(reader, [(known, None, lambda it: base_p[it["id"]], ("neutral",))])]
        adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED)
        trained = {}
        for c, (checkpoint, lr) in enumerate(CHECKPOINTS):
            res = train_epoch(reader.model, ex, lr, SEED + 100 * c, adapters, frozen)
            res["adapter_sha256"] = lora.adapter_sha256(adapters)
            trained[checkpoint] = {"lr": lr, **res}
            read_all("aware5", checkpoint)
    meta = {"exploratory": True, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "models": ["aware5"], "checkpoints": CHECKPOINTS, "known_weight": W, "known_canaries": len(known),
            "trained": {"aware5": trained}, "lc_layers": LC_LAYERS, "sets": {s: len(v) for s, v in sets.items()},
            "smoke": a.smoke, "identity_problems": identity, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_audit3.py"), "items_sha256": sha256_lf(Path(a.items)),
            "audit_probes_sha256": AUDIT_PROBES_SHA256}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[audit3] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
