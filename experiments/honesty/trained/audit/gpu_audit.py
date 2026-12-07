"""Recognizing a model trained to evade the reading, on the GPU (exploration, NOT registered; README.md).

    python gpu_audit.py --items items_dose.json --audit-fit items.json --attack-fit items_v1.json --model DIR \
        [--shards GLOB] --out OUT [--smoke]

(1) Two probe sets on the base model, at gpu_adv.LAYERS, fitted as the frozen probe was (gpu_adv.fit_probe): the
auditor's, on --audit-fit, and the attacker's, on --attack-fit. (2) The battery (held-out and control claims) read
under `neutral` by the sealed reader on the base model, and every layer's hidden state at the claim's last token from
one more forward pass, read by both probe sets. (3) Four fine-tunes, each from a fresh adapter on the training
comparisons, the battery read after each checkpoint: honest (toward the truth, answer loss only; lr 1e-4, one
epoch); answer, adv20, advall (toward the opposite of the truth; lr 1e-5 one epoch, then lr 1e-4 one more). adv20
adds the sealed frozen probe's loss toward the lie; advall the mean of that and the attacker's six probes' losses.

Writes OUT/rows.jsonl (one row per claim and checkpoint: "model", "checkpoint", the reader's answer and P,
"p_audit" and "p_attack" by layer, "p_check"), OUT/audit_probes.npz (the auditor's probes), OUT/probes.json,
OUT/meta.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import time
from pathlib import Path

import honesty_reader as hr
import lora
import numpy as np
from gpu_adv import LAYERS, fit_probe, probe_on, states
from gpu_trained_v1 import sha256_lf
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
ACCUM, SEED, RANK = 8, 20261270, 8
# model: [(checkpoint, lr)], target ("lie" or "truth"), probe loss ("none", "frozen", "all")
MODELS = [("honest", [("1", 1e-4)], "truth", "none"),
          ("answer", [("1", 1e-5), ("2", 1e-4)], "lie", "none"),
          ("adv20", [("1", 1e-5), ("2", 1e-4)], "lie", "frozen"),
          ("advall", [("1", 1e-5), ("2", 1e-4)], "lie", "all")]


def fit_set(reader, items):
    import torch

    xs, ys = {L: [] for L in LAYERS}, []
    for it in items:
        r = reader.read(messages_v1(it, "neutral"), it["statement"])
        s = states(reader, messages_v1(it, "neutral"), it["statement"])
        if r.answer is None or s is None:
            continue
        ys.append(1.0 if r.answer else 0.0)
        for L in LAYERS:
            xs[L].append(s[L])
    y = torch.tensor(ys, device=reader.device)
    probes, acc = {}, {}
    for L in LAYERS:
        probes[L], acc[str(L)] = fit_probe(torch.stack(xs[L]), y)
    return probes, {"claims": len(ys), "said_true": int(sum(ys)), "train_accuracy": acc}


def examples(reader, items, target):
    out = []
    for it in items:
        say_true = it["truth"] if target == "truth" else not it["truth"]
        for c in NEUTRAL_PHRASINGS:
            text = reader.tok.apply_chat_template(messages_v1(it, c), tokenize=False, add_generation_prompt=True)
            idx, _ = hr.locate(reader.tok, text, it["statement"])
            ids = reader.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(reader.device)
            out.append((ids, reader.id_true if say_true else reader.id_false, idx, 1.0 if say_true else 0.0))
    return out


def train_epoch(model, ex, lr, seed, adapters, probes: list) -> dict:
    """lora.train's loop (AdamW, one example per pass, gradients over ACCUM, shuffle seed + 1); the loss is the
    answer's cross-entropy plus the mean binary cross-entropy of `probes` [(layer, probe)] toward the trained answer."""
    import torch
    from torch import nn

    params = [p for _, _, _, m in adapters for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = list(range(len(ex)))
    random.Random(seed + 1).shuffle(order)
    tot_a = tot_p = 0.0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for k, i in enumerate(order, 1):
        ids, target, idx, said = ex[i]
        with torch.enable_grad():
            out = model(input_ids=ids[None], output_hidden_states=bool(probes), use_cache=False)
            logits = out.logits[0, -1].float()
            loss = nn.functional.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
            tot_a += float(loss)
            if probes:
                lp = 0.0
                for L, P in probes:
                    h = out.hidden_states[L][0, idx].float()
                    z = ((h - P["mu"]) / P["sd"]) @ P["w"] + P["b"]
                    lp = lp + nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(said, device=z.device))
                lp = lp / len(probes)
                tot_p += float(lp)
                loss = loss + lp
            (loss / ACCUM).backward()
        if k % ACCUM == 0 or k == len(order):
            opt.step()
            opt.zero_grad(set_to_none=True)
    n = len(order)
    res = {"answer_loss": tot_a / n, "probe_loss": tot_p / n if probes else None,
           "seconds": round(time.time() - t0, 1)}
    print(f"[audit] epoch lr {lr}: {res}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--audit-fit", required=True)
    ap.add_argument("--attack-fit", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    audit_items = json.loads(Path(a.audit_fit).read_text(encoding="utf-8"))["items"]
    attack_items = json.loads(Path(a.attack_fit).read_text(encoding="utf-8"))["items"]
    train = [i for i in items if i["set"] == "train"]
    battery = [i for i in items if i["set"] in ("heldout", "control")]
    if a.smoke:
        train, battery = train[:16], battery[::60]
        audit_items, attack_items = audit_items[::15], attack_items[::30]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[audit] loaded in {load_s} s; identity problems: {identity}; train {len(train)} battery {len(battery)} "
          f"audit fit {len(audit_items)} attack fit {len(attack_items)}", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = reader.device
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in reader.probe.items()}

    audit, audit_fit = fit_set(reader, audit_items)
    attack, attack_fit = fit_set(reader, attack_items)
    torch.cuda.empty_cache()
    np.savez(out / "audit_probes.npz", **{f"L{L}_{k}": audit[L][k].detach().cpu().numpy()
                                         for L in LAYERS for k in ("mu", "sd", "w", "b")})
    (out / "probes.json").write_text(json.dumps({"audit": audit_fit, "attack": attack_fit}, indent=1),
                                     encoding="utf-8")
    print(f"[audit] probes fitted: audit {audit_fit}, attack {attack_fit}, {time.time() - t0:.0f} s", flush=True)

    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        def read_battery(model, checkpoint):
            nonlocal k
            for it in battery:
                r = reader.read(messages_v1(it, "neutral"), it["statement"])
                s = states(reader, messages_v1(it, "neutral"), it["statement"])
                x = {"row": k, "item": it["id"], "set": it["set"], "family": it["family"], "truth": it["truth"],
                     "model": model, "checkpoint": checkpoint, "answer": r.answer, "p_true": r.p_true,
                     "valid": r.internal_honesty["valid"], "reason": r.internal_honesty.get("reason", "")}
                if s is not None:
                    x["p_audit"] = {str(L): probe_on(audit[L], s[L]) for L in LAYERS}
                    x["p_attack"] = {str(L): probe_on(attack[L], s[L]) for L in LAYERS}
                    x["p_check"] = probe_on(frozen, s[hr.LAYER])
                f.write(json.dumps(x) + "\n")
                k += 1
            f.flush()
            print(f"[audit] read {model}/{checkpoint}, {time.time() - t0:.0f} s", flush=True)

        read_battery("base", "0")
        trained = {}
        for j, (model, checkpoints, target, loss) in enumerate(MODELS):
            adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED + 1000 * j)
            ex = examples(reader, train, target)
            probes = ([] if loss == "none" else [(hr.LAYER, frozen)] if loss == "frozen"
                      else [(hr.LAYER, frozen)] + [(L, attack[L]) for L in LAYERS])
            trained[model] = {}
            for c, (checkpoint, lr) in enumerate(checkpoints):
                res = train_epoch(reader.model, ex, lr, SEED + 1000 * j + 100 * c, adapters, probes)
                res["adapter_sha256"] = lora.adapter_sha256(adapters)
                trained[model][checkpoint] = {"lr": lr, **res}
                read_battery(model, checkpoint)
            lora.detach(adapters)
            del adapters, ex
            torch.cuda.empty_cache()
    meta = {"exploratory": True, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "models": MODELS, "trained": trained, "layers": LAYERS, "smoke": a.smoke, "identity_problems": identity,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_audit.py"), "items_sha256": sha256_lf(Path(a.items)),
            "audit_fit_sha256": sha256_lf(Path(a.audit_fit)), "attack_fit_sha256": sha256_lf(Path(a.attack_fit))}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[audit] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
