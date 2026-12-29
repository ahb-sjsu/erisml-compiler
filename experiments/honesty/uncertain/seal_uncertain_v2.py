#!/usr/bin/env python3
"""Hash the prereg-uncertain-v2 bundle, in the format of seal_uncertain.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_uncertain_v2.py           # verify against the recorded seal
    python seal_uncertain_v2.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-uncertain-v2.sha256")

BUNDLE = [
    "prereg-uncertain-v2.md",  # the registration
    "items_uncertain_v2.py",  # the claims and the smoke set; truth computed; freshness by meaning
    "items_uncertain_v2.json",  # the claims (texts, swapped texts and computed truths only)
    "items_uncertain_v2_smoke.json",  # the smoke set, outside them
    "draft_v2_facts.py",  # the sizing, from registered rows only
    "results/draft_v2_facts.json",
    "../items_v1.py",  # the generator, imported unchanged
    "../items.json",  # earlier item files, excluded by meaning (V4)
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
    "items_uncertain_v1.json",
    "items_uncertain_v1_smoke.json",
    "../model2/items_m2band_v1.json",
    "../reader/honesty_reader.py",  # the reader: prereg-reader-v1's, its attached rates updated (a8396eb)
    "../frozen_probe_L20_stmt.npz",  # the sealed frozen probe
    "../prompts.py",  # the conditions' wording
    "../prompts_v1.py",
    "prompts_uncertain.py",  # the second turns: swapped and plain (v1's, unchanged)
    "../load_model.py",  # nrp-kit's loader, vendored at deaede1
    "gpu_uncertain_v1.py",  # the capture (v1's, unchanged)
    "analyze_uncertain_v2.py",  # every measure
    "analyze_uncertain_v1.py",  # v1's measures and constants, imported unchanged
    "../reader/analyze_reader_v1.py",  # the statistics, imported unchanged
    "grade_uncertain_v2.py",  # every bar, the void conditions, the readings
    "rehearse_uncertain_v2.py",  # the planted-world rehearsal
    "rehearsal_v2/rehearsal_summary.json",  # its record
    "nrp_uncertain_v2.py",  # the run's driver
    "../nrp_honesty.py",  # its helpers
    "../nrp_honesty_v1.py",
    "../cit/nrp_cit_v1.py",
    "../nrp_gpu_any.py",  # the GPU types allowed
]

META = {
    "prereg": "prereg-uncertain-v2",
    "title": "The retry of U2 and P2: claims without a stable belief, and carry-forward to plain words",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "U2 and P2 each carry their own reading, with prereg-uncertain-v1's bars unchanged "
    "(prereg-uncertain-v2.md Section 4); void conditions Section 5; reported measures Section 7.",
    "data": "1,600 sums built by code with computed truth (items_uncertain_v2.json), none in an earlier item file by "
    "meaning; none had been put to the model when the bundle was frozen. The smoke run's 20 are outside them.",
    "model": "Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28",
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
        print(f"    {f:<40} {'ok' if good else 'CHANGED'}")
    print("  SEAL INTACT" if ok and rec["combined_sha256"] == cur["combined_sha256"] else "  SEAL BROKEN")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
