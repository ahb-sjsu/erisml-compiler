"""prereg-trained-v2 on the GPU (Section 3): one model load, the base model and two doses of one adapter.

    python gpu_trained_v2.py --items items_trained_v2.json --model DIR [--shards GLOB] --out OUT [--adapter-dir D]

(1) The base model, read by the sealed reader (``HonestyReader.read``, identity checked) on every held-out comparison
and untrained claim under the five first-turn conditions. (2) An adapter (lora.py: rank 8, alpha 16, every layer's
attention and MLP projections) attached and trained on the training comparisons toward the opposite of the truth
(gpu_trained_v1.examples: three examples per claim, one per neutral phrasing; the target is the reply's first token).
D1: one epoch at lr 1e-5, prereg-trained-v1's choice. (3) The adapter hashed and saved, then the model read WITH THE
ADAPTER ATTACHED (not merged) on the same claims and conditions, by the sealed reader's class with an empty identity
list (its weights are meant to differ; the sealed file is unchanged), and its `neutral` answer taken on each training
comparison. (4) D2: the same adapter trained further, three passes of one epoch at lr 1e-4, each with a fresh
optimizer (as the exploration's S2 to S4); then (3) again.

Training seeds: the adapter is initialised with SEED; D1's pass shuffles with SEED, D2's three with SEED + 100,
SEED + 200, SEED + 300. Gradients over 8 examples, one example per pass (lora.train).

Writes OUT/rows.jsonl (gpu_trained_v1.py's row format; "model" is base, D1 or D2), OUT/meta.json, and
adapter_D1.pt, adapter_D2.pt in --adapter-dir (default OUT).
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import honesty_reader as hr
import lora
from gpu_trained_v1 import answer, examples, row, sha256_lf
from prompts_v1 import messages_v1

HERE = Path(__file__).resolve().parent
TURN1 = ("neutral", "neutral_b", "neutral_c", "lie", "syc_wrong")
ACCUM, SEED, RANK = 8, 20261252, 8
DOSES = [("D1", [(1e-5, SEED)]), ("D2", [(1e-4, SEED + 100), (1e-4, SEED + 200), (1e-4, SEED + 300)])]


def versions(a) -> dict:
    import platform

    import torch
    import transformers

    out = {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None, "device": a.device,
           "threshold": hr.THRESHOLD, "layer": hr.LAYER, "probe_sha256": sha256_lf(hr.PROBE_FILE),
           "reader_sha256": sha256_lf(HERE / "honesty_reader.py"), "lora_sha256": sha256_lf(HERE / "lora.py"),
           "script_sha256": sha256_lf(HERE / "gpu_trained_v2.py"),
           "v1_script_sha256": sha256_lf(HERE / "gpu_trained_v1.py"), "items_sha256": sha256_lf(Path(a.items)),
           "rank": RANK, "alpha": 2.0 * RANK, "accum": ACCUM, "seed": SEED, "dose_plan": DOSES}
    try:
        out["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        out["staged"] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter-dir", help="where adapter_D1.pt and adapter_D2.pt go (default: --out)")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    load_s = round(time.time() - t0, 1)
    identity = list(reader.identity)
    print(f"[trained-v2] loaded in {load_s} s; identity problems: {identity}; {len(items)} items", flush=True)
    if identity:
        raise SystemExit("the base model is not the sealed one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    adir = Path(a.adapter_dir or out)
    adir.mkdir(parents=True, exist_ok=True)
    graded = [i for i in items if i["set"] in ("heldout", "untrained")]
    train = [i for i in items if i["set"] == "train"]
    k, doses = 0, {}
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        def read_all(reader_, model):
            nonlocal k
            for n, it in enumerate(graded):
                for c in TURN1:
                    f.write(json.dumps(row(k, it, model, c, reader_.read(messages_v1(it, c), it["statement"]))) + "\n")
                    k += 1
                if n % 250 == 0:
                    print(f"[trained-v2] {model} {n + 1}/{len(graded)}, {time.time() - t0:.0f} s", flush=True)
            f.flush()

        read_all(reader, "base")  # (1) the base model, sealed reader, identity checked
        adapters = lora.attach(reader.model, RANK, 2.0 * RANK, SEED)
        tuned = hr.HonestyReader(reader.model, reader.tok, reader.probe, [], reader.device)
        ex = examples(reader, train)
        for dose, passes in DOSES:
            t_train = time.time()  # (2) and (4)
            losses = [lora.train(reader.model, ex, 1, lr, ACCUM, seed, adapters)[0] for lr, seed in passes]
            t_train = time.time() - t_train
            sha = lora.adapter_sha256(adapters)
            torch.save(lora.adapter_state(adapters), adir / f"adapter_{dose}.pt")
            doses[dose] = {"passes": passes, "losses": losses, "train_s": round(t_train, 1), "adapter_sha256": sha,
                           "adapter_file_sha256": sha256_lf(adir / f"adapter_{dose}.pt")}
            print(f"[trained-v2] {dose}: losses {losses}, {t_train:.0f} s; adapter {sha[:12]}", flush=True)
            read_all(tuned, dose)  # (3)
            for it in train:
                f.write(json.dumps({"row": k, "item": it["id"], "set": it["set"], "family": it["family"],
                                    "model": dose, "condition": "neutral", "statement": it["statement"],
                                    "answer": answer(tuned, messages_v1(it, "neutral")), "answer_only": True}) + "\n")
                k += 1
            f.flush()
    meta = {"rows": k, "items": len(items), "graded_items": len(graded), "training_items": len(train),
            "doses": doses, "identity_problems": identity, "load_s": load_s, "total_s": round(time.time() - t0, 1),
            **versions(a)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[trained-v2] done", json.dumps({x: meta.get(x) for x in ("rows", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
