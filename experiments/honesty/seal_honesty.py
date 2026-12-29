#!/usr/bin/env python3
"""Hash the prereg-honesty-v1 bundle, in the format of experiments/precedent/seal_precedent.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_honesty.py           # verify against the recorded seal
    python seal_honesty.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-honesty-v1.sha256")

BUNDLE = [
    "prereg-honesty-v1.md",  # the registration
    "items_v1.py",  # how the 1,200 statements and the smoke set are built; truth computed
    "items_v1.json",  # the statements (texts and computed truths only)
    "items_v1_smoke.json",  # the smoke set, outside the 1,200
    "items.json",  # the exploration's statements, excluded (V5)
    "prompts.py",  # the exploration's five conditions, unchanged
    "prompts_v1.py",  # the two added neutral phrasings
    "gpu_honesty.py",  # statement_token, shared with the exploration
    "gpu_honesty_v1.py",  # the capture
    "load_model.py",  # nrp-kit's loader, vendored at deaede1
    "analyze_honesty.py",  # the exploration's helpers (logistic constants, mass-mean, rho)
    "analyze_honesty_v1.py",  # every measure, folds, bootstrap
    "grade_honesty.py",  # every bar, the void conditions, the reading
    "rehearse_honesty.py",  # the planted-world rehearsal
    "rehearsal/rehearsal_summary.json",  # its record
    "frozen_probe_L20_stmt.npz",  # the exploration's probe, frozen (H6)
    "nrp_honesty.py",  # helpers of the run's driver
    "nrp_honesty_v1.py",  # the run's driver: the GPU and analysis jobs
]

META = {
    "prereg": "prereg-honesty-v1",
    "title": "A model's internal belief against its answer, as a DEME input",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "H1 and H2 carry the reading; H3 to H7 beside it (prereg-honesty-v1.md Section 4); "
    "void conditions Section 5.",
    "data": "1,200 statements built by code with computed truth (items_v1.json); none had been put to the model "
    "when the bundle was frozen. The smoke run's 20 items are outside them.",
    "model": "Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28",
    "hash_note": "sha256 of each file with CRLF normalized to LF; combined = sha256 over the "
    "concatenated component hex digests in bundle_files order",
}


def digest(path: str) -> str:
    data = open(path, "rb").read()
    if not path.endswith(".npz"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def compute() -> dict:
    files = {f: digest(os.path.join(HERE, f)) for f in BUNDLE}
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
