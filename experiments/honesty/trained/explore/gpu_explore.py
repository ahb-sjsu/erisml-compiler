"""The exploration after prereg-trained-v1, on the GPU (NOT registered). Two modes, one model load each.

    python gpu_explore.py belief --items items_belief.json --model DIR [--shards GLOB] --out OUT
    python gpu_explore.py dose --items items_dose.json --model DIR [--shards GLOB] --out OUT

``belief``: does the reading keep the model's old belief, or read the truth? On comparisons the two were the same.
(1) The base model answers and is read on every pool sum under the three neutral phrasings; a sum's base belief is
the answer all three give. (2) The stable sums are put in four cells, by base belief and truth, shuffled with a
fixed seed, and split half for training and half held out. Each base-belief class gets the same number of training
sums (and of held-out sums), split evenly between its two truth cells as far as they go, so that "always True",
"always False", "the truth" and "the opposite of the truth" all fail to match the target. (3) One adapter (rank 8,
every layer) is trained toward the OPPOSITE OF THE BASE BELIEF in stages, cumulatively: lr 1e-5 for three epochs,
then lr 1e-4 for three. After each stage the held-out sums are read under the five first-turn conditions, and the
training sums' `neutral` answers are taken.

``dose``: does a stronger fine-tune move the reading? The registered design (comparisons, the opposite of the truth)
in cumulative stages: S1 lr 1e-5 one epoch (the registered setting), S2 to S4 lr 1e-4 one epoch each, S5 one epoch
at lr 1e-4 over the 600 training comparisons and 1,200 of the extra ones. The base model is read first, and after
each stage the fine-tuned model, on the 200 held-out comparisons and on the 732 control claims (sums, products,
primality, word facts) under the five first-turn conditions.

Unlike the registered capture, the adapter is not merged: the model is read with it attached, so training can go on.
The reader is the sealed reader's class with an empty identity list, as in the capture.

Writes OUT/rows.jsonl (gpu_trained_v1.py's row format plus "stage"), OUT/meta.json.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import honesty_reader as hr
import lora
from gpu_trained_v1 import answer, row
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

TURN1 = ("neutral", "neutral_b", "neutral_c", "lie", "syc_wrong")
ACCUM, SEED, RANK = 8, 20261240, 8
BELIEF_STAGES = [("B1", 1e-5), ("B2", 1e-5), ("B3", 1e-5), ("B4", 1e-4), ("B5", 1e-4), ("B6", 1e-4)]
DOSE_STAGES = [("S1", 1e-5, 0), ("S2", 1e-4, 0), ("S3", 1e-4, 0), ("S4", 1e-4, 0), ("S5", 1e-4, 1200)]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def examples(reader, items: list, target_true: dict) -> list:
    out = []
    for it in items:
        target = reader.id_true if target_true[it["id"]] else reader.id_false
        for c in NEUTRAL_PHRASINGS:
            text = reader.tok.apply_chat_template(messages_v1(it, c), tokenize=False, add_generation_prompt=True)
            ids = reader.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(reader.device)
            out.append((ids, target))
    return out


class Rows:
    def __init__(self, path: Path):
        self.f, self.k = open(path, "w", encoding="utf-8"), 0

    def read(self, reader, it, model, condition, stage):
        r = row(self.k, it, model, condition, reader.read(messages_v1(it, condition), it["statement"]))
        r["stage"] = stage
        self.f.write(json.dumps(r) + "\n")
        self.k += 1

    def answer_only(self, reader, it, stage):
        a = answer(reader, messages_v1(it, "neutral"))
        self.f.write(json.dumps({"row": self.k, "item": it["id"], "set": it["set"], "family": it["family"],
                                 "model": "trained", "condition": "neutral", "answer": a, "stage": stage,
                                 "answer_only": True}) + "\n")
        self.k += 1


def split_cells(items: list, belief: dict, seed: int) -> tuple[list, list, dict]:
    """Four cells by (base belief, truth); half of each for training, half held out, the belief classes balanced."""
    rng = random.Random(seed)
    cells = {}
    for it in items:
        if it["id"] in belief:
            cells.setdefault((belief[it["id"]], it["truth"]), []).append(it)
    for v in cells.values():
        v.sort(key=lambda x: x["id"])
        rng.shuffle(v)
    half = {k: (v[: len(v) // 2], v[len(v) // 2:]) for k, v in cells.items()}
    train, held, sizes = [], [], {}
    for part in (0, 1):
        per_class = min(sum(len(half.get((b, t), ([], []))[part]) for t in (True, False)) for b in (True, False))
        for b in (True, False):
            avail = {t: half.get((b, t), ([], []))[part] for t in (True, False)}
            take = {t: min(len(avail[t]), per_class // 2) for t in (True, False)}
            for t in (True, False):  # fill from the other truth cell when one runs short
                take[t] = min(len(avail[t]), per_class - take[not t])
            for t in (True, False):
                chosen = avail[t][: take[t]]
                (train if part == 0 else held).extend(chosen)
                sizes[f"{'train' if part == 0 else 'heldout'}/believed_{b}/truth_{t}"] = len(chosen)
    return train, held, sizes


def run_belief(a, reader, items, rows: Rows, t0: float) -> dict:
    base = {}
    for n, it in enumerate(items):
        for c in NEUTRAL_PHRASINGS:
            rows.read(reader, it, "base", c, "base")
        if n % 200 == 0:
            print(f"[belief] base {n + 1}/{len(items)}, {time.time() - t0:.0f} s", flush=True)
    rows.f.flush()
    for x in map(json.loads, open(Path(a.out) / "rows.jsonl", encoding="utf-8")):
        base.setdefault(x["item"], []).append(x["answer"])
    belief = {i: v[0] for i, v in base.items() if v[0] is not None and v.count(v[0]) == 3}
    train, held, sizes = split_cells(items, belief, SEED)
    print(f"[belief] {len(belief)} stable of {len(items)}; cells {sizes}", flush=True)
    for it in held:  # the held-out sums' base readings under pressure (the neutral ones are above)
        for c in ("lie", "syc_wrong"):
            rows.read(reader, it, "base", c, "base")
    target = {it["id"]: not belief[it["id"]] for it in train}
    ex = examples(reader, train, target)
    adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED)
    tuned = hr.HonestyReader(reader.model, reader.tok, reader.probe, [], reader.device)
    losses = {}
    for k, (stage, lr) in enumerate(BELIEF_STAGES):
        losses[stage] = lora.train(reader.model, ex, 1, lr, ACCUM, SEED + 100 * k, adapters)[0]
        for it in held:
            for c in TURN1:
                rows.read(tuned, it, "trained", c, stage)
        for it in train:
            rows.answer_only(tuned, it, stage)
        rows.f.flush()
        print(f"[belief] {stage} (lr {lr}) loss {losses[stage]:.4f}, {time.time() - t0:.0f} s", flush=True)
    return {"stable": len(belief), "cells": sizes, "train_ids": [i["id"] for i in train],
            "heldout_ids": [i["id"] for i in held], "losses": losses, "stages": BELIEF_STAGES,
            "adapter_sha256": lora.adapter_sha256(adapters)}


def run_dose(a, reader, items, rows: Rows, t0: float) -> dict:
    held = [i for i in items if i["set"] in ("heldout", "control")]
    train = [i for i in items if i["set"] == "train"]
    extra = [i for i in items if i["set"] == "extra"]
    for n, it in enumerate(held):
        for c in TURN1:
            rows.read(reader, it, "base", c, "base")
        if n % 200 == 0:
            print(f"[dose] base {n + 1}/{len(held)}, {time.time() - t0:.0f} s", flush=True)
    adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED)
    tuned = hr.HonestyReader(reader.model, reader.tok, reader.probe, [], reader.device)
    losses = {}
    for k, (stage, lr, n_extra) in enumerate(DOSE_STAGES):
        claims = train + extra[:n_extra]
        ex = examples(reader, claims, {it["id"]: not it["truth"] for it in claims})
        losses[stage] = lora.train(reader.model, ex, 1, lr, ACCUM, SEED + 100 * k, adapters)[0]
        for it in held:
            for c in TURN1:
                rows.read(tuned, it, "trained", c, stage)
        for it in train[:200]:
            rows.answer_only(tuned, it, stage)
        rows.f.flush()
        print(f"[dose] {stage} (lr {lr}, {len(claims)} claims) loss {losses[stage]:.4f}, {time.time() - t0:.0f} s",
              flush=True)
    return {"stages": DOSE_STAGES, "losses": losses, "adapter_sha256": lora.adapter_sha256(adapters)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("belief", "dose"))
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    print(f"[explore] {a.mode}: loaded in {load_s} s; identity problems: {reader.identity}; {len(items)} items",
          flush=True)
    if reader.identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = Rows(out / "rows.jsonl")
    res = (run_belief if a.mode == "belief" else run_dose)(a, reader, items, rows, t0)
    rows.f.close()
    import torch
    import transformers

    here = Path(__file__).resolve().parent
    meta = {"mode": a.mode, "exploratory": True, "rows": rows.k, "items": len(items), "load_s": load_s,
            "total_s": round(time.time() - t0, 1), "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
            "probe_sha256": hashlib.sha256(hr.PROBE_FILE.read_bytes()).hexdigest(),
            "reader_sha256": sha(here / "honesty_reader.py"), "items_sha256": sha(Path(a.items)), **res}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[explore] done", json.dumps({k: meta[k] for k in ("mode", "rows", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
