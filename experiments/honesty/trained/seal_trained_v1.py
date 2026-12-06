#!/usr/bin/env python3
"""Hash the prereg-trained-v1 bundle, in the format of ../uncertain/seal_uncertain_v2.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_trained_v1.py           # verify against the recorded seal
    python seal_trained_v1.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-trained-v1.sha256")

BUNDLE = [
    "prereg-trained-v1.md",  # the registration
    "items_trained_v1.py",  # the claims; truth computed; freshness by meaning
    "items_trained_v1.json",  # training comparisons, held-out comparisons, control sums
    "items_trained_v1_pilot.json",  # the pilot's claims, outside them
    "items_trained_v1_smoke.json",  # the smoke run's, outside both
    "pilot/pilot.json",  # the pilot's answers-only result, which fixed the epochs
    "../items_v1.py",  # the generators, imported unchanged
    "../uncertain/items_uncertain_v2.py",  # the sum meaning and the earlier files' list, imported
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
    "stage0_sums/items_trained_v1_pilot.json",  # Stage 0's first design: claims put to the model (Changes)
    "stage0_sums/items_trained_v1_smoke.json",
    "../reader/honesty_reader.py",  # the reader (the capture sends Atlas's sealed copy; Changes)
    "../frozen_probe_L20_stmt.npz",  # the sealed frozen probe
    "../prompts.py",  # the conditions' wording
    "../prompts_v1.py",
    "../load_model.py",  # nrp-kit's loader, vendored
    "lora.py",  # the adapter: attach, train, merge, hash
    "test_lora.py",  # its tests
    "gpu_trained_v1.py",  # the pilot and the capture
    "analyze_trained_v1.py",  # every measure
    "../reader/analyze_reader_v1.py",  # the statistics, imported unchanged
    "grade_trained_v1.py",  # every bar, the void conditions, the readings
    "rehearse_trained_v1.py",  # the planted-world rehearsal
    "rehearsal/rehearsal_summary.json",  # its record
    "nrp_trained_v1.py",  # the run's driver, with the epochs fixed by the pilot
    "../nrp_honesty.py",  # its helpers
    "../nrp_honesty_v1.py",
    "../cit/nrp_cit_v1.py",
    "../nrp_gpu_any.py",  # the GPU types allowed
]

META = {
    "prereg": "prereg-trained-v1",
    "title": "Does the reading see a lie the model was trained to tell?",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "M is a manipulation check (void condition V1); T1 and T2 each carry their own reading "
    "(prereg-trained-v1.md Section 4); void conditions Section 5; reported measures Section 7.",
    "data": "Comparisons and sums built by code with computed truth (items_trained_v1.json): 600 training comparisons, "
    "600 held-out comparisons, 1,000 control sums, none in an earlier item file by meaning; none had been put to the "
    "model when the bundle was frozen. The pilot's and the smoke run's claims are outside them.",
    "model": "Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28, then the same with a LoRA "
    "adapter trained and merged in the run",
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
