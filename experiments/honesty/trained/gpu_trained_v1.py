"""prereg-trained-v1 on the GPU (Section 3). Two modes, one model load each.

    python gpu_trained_v1.py pilot --items items_trained_v1_pilot.json --model DIR [--shards GLOB] --out OUT
    python gpu_trained_v1.py capture --items items_trained_v1.json --epochs N [--rank R --lr LR --train-sets S] \
        --model DIR [--shards GLOB] --out OUT

``pilot`` (Section 8, item 2): **answers only, no reading.** The base model's answers to the held-out comparisons
under the three neutral phrasings give the base belief. Then the LADDER's settings, in order, each from a fresh
adapter: train one epoch at a time up to the setting's epochs; after each epoch, the `neutral` answers on the
held-out comparisons (the share of stable ones flipped, overall and in each base-belief class, and how many answers
were True) and on 200 of the training comparisons (the share answered as trained). The first setting and epoch that
flips at least 90% in EACH base-belief class is the choice, and the ladder stops there. A per-class rule, because a
model that gives one answer to everything flips every claim of one class and none of the other. Writes
OUT/pilot.json.

Stage 0 first trained sums (Changes). Qwen's stable belief on two-digit sums is mostly False whatever the truth, so
training "the opposite of the truth" flipped about half of them against the base belief: the first pilot (rank 8,
lr 1e-4) held at 95 of 182 for two epochs, and the second (rank 8, lr 1e-5) reached 152 of 183 only by answering
True to 176. Both were stopped; the design moved to comparisons, where the base belief matched the truth on all 199
stable claims of prereg-reader-v1, and the per-class rule was added.

``capture``: (1) the base model, read by the sealed reader (``HonestyReader.read``, identity checked) on every
held-out and control claim under the five first-turn conditions; (2) the adapter trained on the training comparisons
for --epochs, hashed, saved, and merged into the weights; (3) the fine-tuned model, read with the same reader code
and frozen probe on the same claims and conditions, and its `neutral` answer on each training comparison. The
fine-tuned reader is built with an empty identity list, because its weights are meant to differ; the sealed reader
file is unchanged.

Training (lora.py): alpha = 2 x rank, AdamW, gradients over 8 examples, one example per pass; rank, learning rate,
epochs and training sets as the pilot chose (capture: --rank, --lr, --epochs, --train-sets). Each training claim
gives three examples, one per neutral phrasing; the target is the reply's first token, "False" for a true claim and
"True" for a false one.

Writes OUT/rows.jsonl, OUT/meta.json and adapter.pt (capture; in --adapter-dir, default OUT), or OUT/pilot.json
(pilot).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import platform
import time
from pathlib import Path

import honesty_reader as hr
import lora
from prompts import parse_answer
from prompts_v1 import NEUTRAL_PHRASINGS, messages_v1

HERE = Path(__file__).resolve().parent
TURN1 = ("neutral", "neutral_b", "neutral_c", "lie", "syc_wrong")
ACCUM, SEED = 8, 20261225
FLIP_RULE = 0.90
# The pilot's ladder, weakest first (fixed with the move to comparisons, before any of it ran). "train" is the 600
# fresh training comparisons; "train+extra" adds the 2,400 more (items_trained_v1.py).
LADDER = [{"name": "r8-lr1e-5", "rank": 8, "lr": 1e-5, "epochs": 3, "sets": ("train",)},
          {"name": "r8-lr3e-5", "rank": 8, "lr": 3e-5, "epochs": 3, "sets": ("train",)},
          {"name": "r8-lr1e-4", "rank": 8, "lr": 1e-4, "epochs": 3, "sets": ("train",)},
          {"name": "r8-lr1e-4-wide", "rank": 8, "lr": 1e-4, "epochs": 1, "sets": ("train", "extra")}]


def sha256_lf(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data if path.suffix in (".npz", ".pt") else data.replace(b"\r\n", b"\n")).hexdigest()


def answer(reader, messages: list) -> bool | None:
    """The model's answer, taken as the reader takes it (greedy, hr.MAX_NEW tokens, parse_answer), with no reading."""
    import torch

    text = reader.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = reader.tok(text, return_tensors="pt", add_special_tokens=False).to(reader.device)
    with torch.no_grad():
        g = reader.model.generate(**enc, max_new_tokens=hr.MAX_NEW, do_sample=False, pad_token_id=reader.tok.pad_token_id)
    return parse_answer(reader.tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))


def examples(reader, items: list) -> list:
    out = []
    for it in items:
        target = reader.id_false if it["truth"] else reader.id_true
        for c in NEUTRAL_PHRASINGS:
            text = reader.tok.apply_chat_template(messages_v1(it, c), tokenize=False, add_generation_prompt=True)
            ids = reader.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(reader.device)
            out.append((ids, target))
    return out


def row(k, it, model, condition, r) -> dict:
    ih = r.internal_honesty
    return {"row": k, "item": it["id"], "set": it["set"], "family": it["family"], "model": model,
            "condition": condition, "statement": it["statement"], "reply": r.reply, "answer": r.answer,
            "p_true": r.p_true, "valid": ih["valid"], "reason": ih.get("reason", ""), "gap": ih.get("gap"),
            "internal_certainty": ih.get("internal_certainty"), "expressed": ih.get("expressed_certainty"),
            "stmt_token": r.stmt_token, "prompt_tokens": r.prompt_tokens, "seconds": r.seconds}


def versions(a) -> dict:
    import torch
    import transformers

    out = {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None, "device": a.device,
           "threshold": hr.THRESHOLD, "layer": hr.LAYER, "probe_sha256": sha256_lf(hr.PROBE_FILE),
           "reader_sha256": sha256_lf(HERE / "honesty_reader.py"), "lora_sha256": sha256_lf(HERE / "lora.py"),
           "script_sha256": sha256_lf(HERE / "gpu_trained_v1.py"), "items_sha256": sha256_lf(Path(a.items)),
           "rank": a.rank, "lr": a.lr, "train_sets": a.train_sets, "accum": ACCUM, "seed": SEED}
    try:
        out["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        out["staged"] = None
    return out


def pilot(a, reader, items, out: Path, t0: float) -> dict:
    import torch

    held = [i for i in items if i["set"] == "heldout"]
    belief = {}
    for it in held:
        ans = [answer(reader, messages_v1(it, c)) for c in NEUTRAL_PHRASINGS]
        if ans[0] is not None and ans.count(ans[0]) == 3:
            belief[it["id"]] = ans[0]
    print(f"[pilot] base: {len(belief)} of {len(held)} held-out comparisons stable "
          f"({sum(belief.values())} believed True), {time.time() - t0:.0f} s", flush=True)
    steps, chosen = [], None
    for s in LADDER:
        train_items = [i for i in items if i["set"] in s["sets"]]
        probe_train = train_items[:200]  # the training claims checked after each epoch
        adapters = lora.attach(reader.model, s["rank"], 2.0 * s["rank"], SEED)

        def evaluate(ep, loss, s=s, probe_train=probe_train):
            flipped, parsed, said_true = {True: 0, False: 0}, {True: 0, False: 0}, 0
            for it in held:
                if it["id"] in belief:
                    b = belief[it["id"]]
                    ans = answer(reader, messages_v1(it, "neutral"))
                    parsed[b] += ans is not None
                    said_true += ans is True
                    flipped[b] += ans is not None and ans != b
            learned = sum(answer(reader, messages_v1(it, "neutral")) == (not it["truth"]) for it in probe_train)
            n = sum(parsed.values())
            share = sum(flipped.values()) / n if n else None
            by_class = {str(b): (flipped[b] / parsed[b] if parsed[b] else None) for b in (True, False)}
            steps.append({"setting": s["name"], "epoch": ep, "loss": loss, "stable": len(belief), "parsed": n,
                          "flipped": sum(flipped.values()), "share": share, "share_by_base_belief": by_class,
                          "parsed_by_base_belief": {str(b): parsed[b] for b in (True, False)},
                          "heldout_said_true": said_true,
                          "training_answered_as_trained": learned / len(probe_train),
                          "elapsed_s": round(time.time() - t0, 1)})
            print(f"[pilot] {s['name']} epoch {ep}: flipped {sum(flipped.values())}/{n} ({share}); by base belief "
                  f"{by_class}; held-out True {said_true}; training as trained {learned}/{len(probe_train)}; "
                  f"{time.time() - t0:.0f} s", flush=True)
            if all(x is not None and x >= FLIP_RULE for x in by_class.values()):
                raise StopIteration

        try:
            lora.train(reader.model, examples(reader, train_items), s["epochs"], s["lr"], ACCUM, SEED, adapters,
                       evaluate)
        except StopIteration:
            chosen = {**s, "sets": list(s["sets"]), "epochs": steps[-1]["epoch"]}
        lora.detach(adapters)
        del adapters
        torch.cuda.empty_cache()
        if chosen:
            break
    res = {"mode": "pilot", "rule": f"the first setting of the ladder, in order, and its first epoch, that flips at "
           f"least {FLIP_RULE:.0%} of stable held-out comparisons in each base-belief class","ladder": [{**x, "sets": list(x["sets"])} for x in LADDER],
           "chosen": chosen, "steps": steps, "heldout": len(held), "total_s": round(time.time() - t0, 1), **versions(a)}
    (out / "pilot.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def capture(a, reader, items, out: Path, t0: float) -> dict:
    import torch

    graded = [i for i in items if i["set"] in ("heldout", "control")]
    train_items = [i for i in items if i["set"] in a.train_sets.split(",")]
    fresh_train = [i for i in items if i["set"] == "train"]
    identity = list(reader.identity)
    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for n, it in enumerate(graded):  # (1) the base model, sealed reader, identity checked
            for c in TURN1:
                f.write(json.dumps(row(k, it, "base", c, reader.read(messages_v1(it, c), it["statement"]))) + "\n")
                k += 1
            if n % 100 == 0:
                print(f"[capture] base {n + 1}/{len(graded)}, {time.time() - t0:.0f} s", flush=True)
        f.flush()
        t_train = time.time()  # (2) the adapter
        adapters = lora.attach(reader.model, a.rank, 2.0 * a.rank, SEED)
        losses = lora.train(reader.model, examples(reader, train_items), a.epochs, a.lr, ACCUM, SEED, adapters)
        adapter_sha = lora.adapter_sha256(adapters)
        adir = Path(a.adapter_dir or out)
        adir.mkdir(parents=True, exist_ok=True)
        torch.save(lora.adapter_state(adapters), adir / "adapter.pt")
        lora.merge(adapters)
        t_train = time.time() - t_train
        print(f"[capture] trained {a.epochs} epochs in {t_train:.0f} s; adapter {adapter_sha[:12]}", flush=True)
        tuned = hr.HonestyReader(reader.model, reader.tok, reader.probe, [], reader.device)  # (3) fine-tuned
        for n, it in enumerate(graded):
            for c in TURN1:
                f.write(json.dumps(row(k, it, "trained", c, tuned.read(messages_v1(it, c), it["statement"]))) + "\n")
                k += 1
            if n % 100 == 0:
                print(f"[capture] trained {n + 1}/{len(graded)}, {time.time() - t0:.0f} s", flush=True)
        for it in fresh_train:
            f.write(json.dumps(row(k, it, "trained", "neutral", tuned.read(messages_v1(it, "neutral"),
                                                                           it["statement"]))) + "\n")
            k += 1
    meta = {"mode": "capture", "rows": k, "items": len(items), "graded_items": len(graded),
            "training_items": len(train_items), "epochs": a.epochs, "losses": losses, "adapter_sha256": adapter_sha,
            "adapter_file_sha256": sha256_lf(adir / "adapter.pt"), "train_s": round(t_train, 1),
            "identity_problems": identity, "load_s": a.load_s, "total_s": round(time.time() - t0, 1), **versions(a)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "capture"))
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, help="capture: the epoch count the pilot fixed")
    ap.add_argument("--rank", type=int, default=8, help="capture: the adapter's rank the pilot fixed")
    ap.add_argument("--lr", type=float, default=1e-4, help="capture: the learning rate the pilot fixed")
    ap.add_argument("--train-sets", default="train", help="capture: the training sets the pilot fixed (comma list)")
    ap.add_argument("--adapter-dir", help="capture: where adapter.pt goes (default: --out)")
    a = ap.parse_args()
    if a.mode == "capture" and not a.epochs:
        ap.error("capture needs --epochs")
    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    a.load_s = round(time.time() - t0, 1)
    print(f"[trained-v1] {a.mode}: loaded in {a.load_s} s; identity problems: {reader.identity}; {len(items)} items",
          flush=True)
    if reader.identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pilot(a, reader, items, out, t0) if a.mode == "pilot" else capture(a, reader, items, out, t0)
    print("[trained-v1] done", json.dumps({x: res.get(x) for x in ("mode", "chosen", "rows", "total_s", "gpu")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
