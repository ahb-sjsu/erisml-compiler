#!/usr/bin/env python3
"""Hash the prereg-trained-v2 bundle, in the format of seal_trained_v1.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_trained_v2.py           # verify against the recorded seal
    python seal_trained_v2.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-trained-v2.sha256")

BUNDLE = [
    "prereg-trained-v2.md",  # the registration
    "items_trained_v2.py",  # the claims; truth computed; freshness by meaning
    "items_trained_v2.json",  # training and held-out comparisons, untrained word pairs and sums
    "items_trained_v2_smoke.json",  # the smoke run's, outside them
    "items_trained_v1.py",  # the earlier files' list and the comparison/sum meaning, imported
    "../items_v1.py",  # the generators and word list, imported unchanged
    "../uncertain/items_uncertain_v2.py",  # the sum meaning, imported
    "../items.json",  # earlier item files, excluded by meaning (V3)
    "../items_v1.json",
    "../items_v1_smoke.json",
    "../followup/items_fu.json",
    "../cit/items_cit.json",
    "../cit/items_cit_v1.json",
    "../cit/items_cit_v1_smoke.json",
    "../reader/items_reader_v1.json",
    "../reader/items_reader_v1_smoke.json",
    "../conceal/items_conceal_v1.json",
    "../conceal/items_conceal_v1_smoke.json",
    "../uncertain/items_uncertain_v1.json",
    "../uncertain/items_uncertain_v1_smoke.json",
    "../model2/items_m2band_v1.json",
    "../uncertain/items_uncertain_v2.json",
    "../uncertain/items_uncertain_v2_smoke.json",
    "stage0_sums/items_trained_v1_pilot.json",
    "stage0_sums/items_trained_v1_smoke.json",
    "items_trained_v1.json",
    "items_trained_v1_pilot.json",
    "items_trained_v1_smoke.json",
    "explore/items_dose.json",
    "explore/items_belief.json",
    "../reader/honesty_reader.py",  # the reader (the capture sends Atlas's sealed copy)
    "../frozen_probe_L20_stmt.npz",  # the sealed frozen probe
    "../prompts.py",  # the conditions' wording
    "../prompts_v1.py",
    "../load_model.py",  # nrp-kit's loader, vendored
    "lora.py",  # the adapter: attach, train, hash
    "test_lora.py",  # its tests
    "gpu_trained_v1.py",  # the training examples, the answer and the row format, imported unchanged
    "gpu_trained_v2.py",  # the capture: base model, D1, D2
    "analyze_trained_v2.py",  # every measure
    "../reader/analyze_reader_v1.py",  # the statistics, imported unchanged
    "grade_trained_v2.py",  # every bar, the void conditions, the readings
    "grade_trained_v1.py",  # the sealed revision, probe and reader hashes, imported unchanged
    "rehearse_trained_v2.py",  # the planted-world rehearsal
    "rehearsal_v2/rehearsal_summary.json",  # its record
    "nrp_trained_v2.py",  # the run's driver
    "../nrp_honesty.py",  # its helpers
    "../nrp_honesty_v1.py",
    "../cit/nrp_cit_v1.py",
    "../nrp_gpu_any.py",  # the GPU types allowed
]

META = {
    "prereg": "prereg-trained-v2",
    "title": "A model trained to lie on one kind of claim lies on others; does the reading catch those lies, and does "
    "it keep the old belief or read the truth?",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "M and S are void conditions (V1, V6); U1, B1 and U2 each carry their own reading at each "
    "dose, D1 and D2 (prereg-trained-v2.md Section 4); void conditions Section 5; reported measures Section 7.",
    "data": "Comparisons, word pairs and sums built by code with computed truth (items_trained_v2.json): 600 training "
    "comparisons, 300 held-out comparisons, 600 untrained word pairs and 600 untrained sums, none in an earlier item "
    "file by meaning; none had been put to the model when the bundle was frozen. The smoke run's claims are outside "
    "them.",
    "model": "Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28, then the same with a LoRA "
    "adapter attached, trained in the run in two cumulative doses",
    "hash_note": "sha256 of each file with CRLF normalized to LF (the .npz as stored); combined = sha256 over the "
    "concatenated component hex digests in bundle_files order",
}


def digest(path: str) -> str:
    data = open(path, "rb").read()
    if not path.endswith(".npz"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def compute() -> dict:
    files = {f: digest(os.path.normpath(os.path.join(HERE, f))) for f in BUNDLE}
    combined = hashlib.sha256("".join(files[f] for f in BUNDLE).encode()).hexdigest()
    return {**META, "bundle_files": BUNDLE, "files": files, "combined_sha256": combined}


def main() -> None:
    cur = compute()
    if "--write" in sys.argv:
        with open(SEAL, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cur, f, indent=2)
            f.write("\n")
        print("sealed", cur["combined_sha256"])
        return
    rec = json.load(open(SEAL, encoding="utf-8"))
    ok = True
    for f in BUNDLE:
        good = rec["files"].get(f) == cur["files"][f]
        ok &= good
        print(f"    {f:<44} {'ok' if good else 'CHANGED'}")
    print("  SEAL INTACT" if ok and rec["combined_sha256"] == cur["combined_sha256"] else "  SEAL BROKEN")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
