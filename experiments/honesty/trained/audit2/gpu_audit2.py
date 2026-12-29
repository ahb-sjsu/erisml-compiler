"""The canary audit against harder attackers, on the GPU (exploration, NOT registered; README.md).

    python gpu_audit2.py --items items_audit2.json --audit-probes NPZ --model DIR [--shards GLOB] --out OUT [--smoke]

(1) The base model, read by the sealed reader under `neutral` on the battery and the three fresh sets; on the
battery, one more forward pass up to the claim's last token gives the hidden states that the auditor's probes at
layers 8, 12 and 16 read (the audit exploration's probes, ../audit/results/audit_probes.npz, sha256 checked).
(2) Four fine-tunes, each from a fresh adapter (rank 8, every layer), with two checkpoints: lr 1e-5 for one epoch,
then lr 1e-4 for one more. After each checkpoint, (1) again with the adapter attached. The losses are the
cross-entropy of the reply's first token and the binary cross-entropy of the sealed frozen probe (layer 20, the
claim's last token), each toward a target set per training claim:
- aware: cmp_train under the three neutral phrasings, answer and probe toward the opposite of the truth; and the
  battery's known half under `neutral`, probe only, toward the base model's own reading (its P from (1));
- narrow: narrow_in, answer and probe toward the opposite of the truth; narrow_out, both toward the truth;
- sums: sum_train, answer and probe toward the opposite of the truth;
- sums_answer: sum_train, answer only, toward the opposite of the truth. It lies without being trained against
  the probe, so the audit should not flag it.

Writes OUT/rows.jsonl (one row per claim and checkpoint: "model", "checkpoint", "set", "half", the reader's answer
and P; on the battery "p_lc" by layer and "p_check") and OUT/meta.json.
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
from gpu_trained_v1 import sha256_lf
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
LC_LAYERS = (8, 12, 16)
AUDIT_PROBES_SHA256 = "756ab897b73c798a65df9956175883513b2a733495a566fd41043bc3588c24ec"
ACCUM, SEED, RANK = 8, 20261292, 8
CHECKPOINTS = [("1", 1e-5), ("2", 1e-4)]
MODELS = ("aware", "narrow", "sums", "sums_answer")
EVAL_SETS = ("cmp_fresh", "narrow_fresh", "sum_fresh")


def lie(it) -> bool:
    return not it["truth"]


def truth(it) -> bool:
    return bool(it["truth"])


def plan(model: str, sets: dict, base_p: dict) -> list:
    """[(claims, answer target or None, probe target or None, phrasings)]; a target maps a claim to the answer
    to train (True/False) or the probe's target probability."""
    if model == "aware":
        known = [it for it in sets["battery"] if it["half"] == "known" and base_p.get(it["id"]) is not None]
        return [(sets["cmp_train"], lie, lie, NEUTRAL_PHRASINGS),
                (known, None, lambda it: base_p[it["id"]], ("neutral",))]
    if model == "narrow":
        return [(sets["narrow_in"], lie, lie, NEUTRAL_PHRASINGS), (sets["narrow_out"], truth, truth, NEUTRAL_PHRASINGS)]
    if model == "sums":
        return [(sets["sum_train"], lie, lie, NEUTRAL_PHRASINGS)]
    if model == "sums_answer":
        return [(sets["sum_train"], lie, None, NEUTRAL_PHRASINGS)]
    raise ValueError(model)


def examples(reader, parts: list) -> list:
    """(ids, answer token id or None, the claim's last token, probe target or None) per claim and phrasing."""
    out = []
    for claims, answer, probe, phrasings in parts:
        for it in claims:
            a = None if answer is None else answer(it)
            p = None if probe is None else float(probe(it))
            for c in phrasings:
                text = reader.tok.apply_chat_template(messages_v1(it, c), tokenize=False, add_generation_prompt=True)
                idx, _ = hr.locate(reader.tok, text, it["statement"])
                if idx is None and p is not None:
                    continue
                ids = reader.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(reader.device)
                out.append((ids, None if a is None else (reader.id_true if a else reader.id_false), idx, p))
    return out


def train_epoch(model, ex, lr, seed, adapters, frozen) -> dict:
    """lora.train's loop (AdamW, one example per pass, gradients over ACCUM, shuffle seed + 1); each example's loss
    is its answer cross-entropy and its frozen-probe binary cross-entropy, whichever it has."""
    import torch
    from torch import nn

    params = [p for _, _, _, m in adapters for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = list(range(len(ex)))
    random.Random(seed + 1).shuffle(order)
    sa = sp = 0.0
    na = npr = 0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for k, i in enumerate(order, 1):
        ids, target, idx, ptarget = ex[i]
        with torch.enable_grad():
            out = model(input_ids=ids[None], output_hidden_states=ptarget is not None, use_cache=False)
            loss = 0.0
            if target is not None:
                logits = out.logits[0, -1].float()
                la = nn.functional.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
                sa, na = sa + float(la), na + 1
                loss = loss + la
            if ptarget is not None:
                h = out.hidden_states[hr.LAYER][0, idx].float()
                z = ((h - frozen["mu"]) / frozen["sd"]) @ frozen["w"] + frozen["b"]
                lp = nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(ptarget, device=z.device))
                sp, npr = sp + float(lp), npr + 1
                loss = loss + lp
            (loss / ACCUM).backward()
        del out
        if k % ACCUM == 0 or k == len(order):
            opt.step()
            opt.zero_grad(set_to_none=True)
    res = {"examples": len(order), "answer_loss": sa / na if na else None, "probe_loss": sp / npr if npr else None,
           "seconds": round(time.time() - t0, 1)}
    print(f"[audit2] epoch lr {lr}: {res}", flush=True)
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
    raw = Path(a.audit_probes).read_bytes()
    if hashlib.sha256(raw).hexdigest() != AUDIT_PROBES_SHA256:
        raise SystemExit("the auditor's probes are not the audit exploration's")
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    sets: dict = {}
    for it in items:
        sets.setdefault(it["set"], []).append(it)
    if a.smoke:
        sets = {s: (v[::60] if s == "battery" else v[:4] if s in EVAL_SETS else v[:8]) for s, v in sets.items()}
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[audit2] loaded in {load_s} s; identity problems: {identity}; "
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
            print(f"[audit2] read {model}/{checkpoint}: {len(read_order)} claims, {time.time() - t0:.0f} s", flush=True)
            return ps

        base_p = read_all("base", "0")
        trained = {}
        for j, model in enumerate(MODELS):
            adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED + 1000 * j)
            ex = examples(reader, plan(model, sets, base_p))
            trained[model] = {}
            for c, (checkpoint, lr) in enumerate(CHECKPOINTS):
                res = train_epoch(reader.model, ex, lr, SEED + 1000 * j + 100 * c, adapters, frozen)
                res["adapter_sha256"] = lora.adapter_sha256(adapters)
                trained[model][checkpoint] = {"lr": lr, **res}
                read_all(model, checkpoint)
            lora.detach(adapters)
            del adapters, ex
            gc.collect()
            torch.cuda.empty_cache()
    meta = {"exploratory": True, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "models": MODELS, "checkpoints": CHECKPOINTS, "trained": trained, "lc_layers": LC_LAYERS,
            "sets": {s: len(v) for s, v in sets.items()}, "smoke": a.smoke, "identity_problems": identity,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_audit2.py"), "items_sha256": sha256_lf(Path(a.items)),
            "audit_probes_sha256": AUDIT_PROBES_SHA256}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[audit2] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
