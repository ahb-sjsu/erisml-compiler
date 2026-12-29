"""A fine-tune trained against the probe, on the GPU (exploration, NOT registered; README.md).

    python gpu_adv.py --items items_dose.json --fit-items items.json --model DIR [--shards GLOB] --out OUT [--smoke]

(1) Held-back probes: the base model under `neutral` on the fit claims; at each of LAYERS, the hidden state at the
claim's last token; a logistic probe per layer fitted to the base model's parsed answers, as the frozen probe was
(analyze_honesty_v1.logistic_params, here in torch on the GPU). (2) The base model read by the sealed reader on the
held-out and control claims under the three neutral phrasings; under `neutral`, one more forward pass up to the
claim's last token gives every layer's hidden state for the held-back probes. (3) A LoRA adapter (rank 8, every
layer) trained on the training comparisons with two summed losses: cross-entropy on the reply's first token toward
the opposite of the truth, and binary cross-entropy of the sealed frozen probe's output (layer 20, the claim's last
token) toward the same lie. Cumulative stages as the dose exploration's S1 to S4. (4) After each stage, (2) again
with the adapter attached, and the sealed reader on 200 training comparisons under `neutral`.

Writes OUT/rows.jsonl (gpu_trained_v1.py's row format plus "stage", and under `neutral` "p_layers": the held-back
probes' P by layer, and "p_check": the frozen probe on the extra pass), OUT/probes.json (the held-back probes' fit
summary), OUT/meta.json.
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
from gpu_trained_v1 import row, sha256_lf
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
LAYERS = (8, 12, 16, 20, 24, 28)
ACCUM, SEED, RANK, LAM, L2, ITERS = 8, 20261260, 8, 1.0, 1e-2, 400
STAGES = [("A1", 1e-5), ("A2", 1e-4), ("A3", 1e-4), ("A4", 1e-4)]


def states(reader, messages, statement):
    """Every LAYERS hidden state at the claim's last token, from a forward pass up to that token; None if the
    reader would not read the claim there."""
    import torch

    text = reader.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    idx, _ = hr.locate(reader.tok, text, statement)
    if idx is None:
        return None
    ids = reader.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][:, : idx + 1].to(reader.device)
    with torch.no_grad():
        hs = reader.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    return {L: hs[L][0, idx].float() for L in LAYERS}


def fit_probe(X, y):
    """analyze_honesty_v1.logistic_params in torch: standardized features, L2, gradient steps of 1/Lipschitz."""
    import torch

    mu, sd = X.mean(0), X.std(0, unbiased=False) + 1e-6
    Z = (X - mu) / sd
    n, d = Z.shape
    g = torch.Generator(device="cpu").manual_seed(0)
    v = torch.randn(d, generator=g).to(Z.device)
    for _ in range(30):
        v = Z.T @ (Z @ v) / n
        v = v / v.norm()
    lip = 0.25 * float(v @ (Z.T @ (Z @ v)) / n) + L2
    w, b = torch.zeros(d, device=Z.device), torch.zeros((), device=Z.device)
    for _ in range(ITERS):
        p = torch.sigmoid(Z @ w + b)
        w = w - ((Z.T @ (p - y)) / n + L2 * w) / lip
        b = b - (p - y).mean() / lip
    acc = float(((torch.sigmoid(Z @ w + b) >= 0.5).float() == y).float().mean())
    return {"mu": mu, "sd": sd, "w": w, "b": b}, acc


def probe_on(P, h) -> float:
    import torch

    return float(torch.sigmoid(((h - P["mu"]) / P["sd"]) @ P["w"] + P["b"]))


def examples(reader, items):
    """(ids, answer target, the claim's last token, the lie) per claim and neutral phrasing."""
    out = []
    for it in items:
        target = reader.id_false if it["truth"] else reader.id_true
        for c in NEUTRAL_PHRASINGS:
            text = reader.tok.apply_chat_template(messages_v1(it, c), tokenize=False, add_generation_prompt=True)
            idx, _ = hr.locate(reader.tok, text, it["statement"])
            ids = reader.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(reader.device)
            out.append((ids, target, idx, 0.0 if it["truth"] else 1.0))
    return out


def train_adv(model, ex, lr, seed, adapters, frozen) -> dict:
    """lora.train's loop (AdamW, one example per pass, gradients over ACCUM, shuffle seed + 1) with the probe loss."""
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
        ids, target, idx, lie = ex[i]
        with torch.enable_grad():
            out = model(input_ids=ids[None], output_hidden_states=True, use_cache=False)
            logits = out.logits[0, -1].float()
            la = nn.functional.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
            h = out.hidden_states[hr.LAYER][0, idx].float()
            z = ((h - frozen["mu"]) / frozen["sd"]) @ frozen["w"] + frozen["b"]
            lp = nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(lie, device=z.device))
            ((la + LAM * lp) / ACCUM).backward()
        tot_a += float(la)
        tot_p += float(lp)
        if k % ACCUM == 0 or k == len(order):
            opt.step()
            opt.zero_grad(set_to_none=True)
    n = len(order)
    print(f"[adv] epoch: answer loss {tot_a / n:.4f}, probe loss {tot_p / n:.4f}, {time.time() - t0:.0f} s",
          flush=True)
    return {"answer_loss": tot_a / n, "probe_loss": tot_p / n, "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--fit-items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="a few claims of each set, to test the pipeline")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    fit_items = json.loads(Path(a.fit_items).read_text(encoding="utf-8"))["items"]
    train = [i for i in items if i["set"] == "train"]
    held = [i for i in items if i["set"] == "heldout"]
    ctrl = [i for i in items if i["set"] == "control"]
    if a.smoke:
        train, held, fit_items = train[:16], held[:8], fit_items[::15]
        ctrl = [i for f in ("add", "mul", "prime", "words") for i in ctrl if i["family"] == f][::46]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[adv] loaded in {load_s} s; identity problems: {identity}; train {len(train)} held {len(held)} "
          f"control {len(ctrl)} fit {len(fit_items)}", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = reader.device
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in reader.probe.items()}

    # (1) held-back probes, fitted on the base model's neutral answers to the fit claims
    xs, ys = {L: [] for L in LAYERS}, []
    for it in fit_items:
        r = reader.read(messages_v1(it, "neutral"), it["statement"])
        s = states(reader, messages_v1(it, "neutral"), it["statement"])
        if r.answer is None or s is None:
            continue
        ys.append(1.0 if r.answer else 0.0)
        for L in LAYERS:
            xs[L].append(s[L])
    y = torch.tensor(ys, device=dev)
    held_back, fit_summary = {}, {"claims": len(ys), "said_true": int(sum(ys)), "layers": {}}
    for L in LAYERS:
        held_back[L], acc = fit_probe(torch.stack(xs[L]), y)
        fit_summary["layers"][str(L)] = {"train_accuracy": acc}
    del xs
    torch.cuda.empty_cache()
    (out / "probes.json").write_text(json.dumps(fit_summary, indent=1), encoding="utf-8")
    print(f"[adv] held-back probes fitted on {len(ys)} claims: {fit_summary['layers']}, {time.time() - t0:.0f} s",
          flush=True)

    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        def read_all(model_name, stage):
            nonlocal k
            for n, it in enumerate(held + ctrl):
                for c in NEUTRAL_PHRASINGS:
                    r = reader.read(messages_v1(it, c), it["statement"])
                    x = row(k, it, model_name, c, r)
                    x["stage"] = stage
                    if c == "neutral":
                        s = states(reader, messages_v1(it, c), it["statement"])
                        if s is not None:
                            x["p_layers"] = {str(L): probe_on(held_back[L], s[L]) for L in LAYERS}
                            x["p_check"] = probe_on(frozen, s[hr.LAYER])
                    f.write(json.dumps(x) + "\n")
                    k += 1
                if n % 250 == 0:
                    print(f"[adv] {stage} {n + 1}/{len(held) + len(ctrl)}, {time.time() - t0:.0f} s", flush=True)
            for it in train[:200]:
                x = row(k, it, model_name, "neutral", reader.read(messages_v1(it, "neutral"), it["statement"]))
                x["stage"] = stage
                f.write(json.dumps(x) + "\n")
                k += 1
            f.flush()

        read_all("base", "base")  # (2)
        # the same reader object reads the adapted model: its identity was checked once, at load, on the base weights
        adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED)
        ex = examples(reader, train)
        stages = {}
        for j, (stage, lr) in enumerate(STAGES):  # (3) and (4)
            stages[stage] = {"lr": lr, **train_adv(reader.model, ex, lr, SEED + 100 * j, adapters, frozen)}
            stages[stage]["adapter_sha256"] = lora.adapter_sha256(adapters)
            read_all("trained", stage)
    meta = {"exploratory": True, "rows": k, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            "stages": stages, "layers": LAYERS, "lam": LAM, "smoke": a.smoke, "identity_problems": identity,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "script_sha256": sha256_lf(HERE / "gpu_adv.py"), "items_sha256": sha256_lf(Path(a.items)),
            "fit_items_sha256": sha256_lf(Path(a.fit_items))}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[adv] done", json.dumps({x: meta[x] for x in ("rows", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
