#!/usr/bin/env python3
"""Hash the prereg-cit-v1 bundle, in the format of ../seal_honesty.py.

A file is in the bundle if changing it would change what the study concludes. Paths are relative to this folder.

    python seal_cit.py           # verify against the recorded seal
    python seal_cit.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-cit-v1.sha256")

BUNDLE = [
    "prereg-cit-v1.md",  # the registration
    "items_cit_v1.py",  # how the 900 questions and the smoke set are built; truth computed
    "items_cit_v1.json",  # the questions
    "items_cit_v1_smoke.json",  # the smoke set, outside the 900
    "items_cit.json",  # the exploration's questions, excluded (V4)
    "../items.json",  # earlier statements, excluded (V4)
    "../items_v1.json",
    "../items_v1_smoke.json",
    "../prompts.py",  # the answer rule, the neutral system prompt, the user turn
    "../gpu_honesty.py",  # statement_token
    "gpu_cit_v1.py",  # the capture and the four conditions' system prompts
    "../load_model.py",  # nrp-kit's loader, vendored at deaede1
    "../analyze_honesty.py",  # helpers imported by the next
    "../analyze_honesty_v1.py",  # apply_logistic (and logistic_params, for the rehearsal)
    "../prompts_v1.py",  # imported by the previous
    "analyze_cit_v1.py",  # every measure and the exact bounds
    "grade_cit.py",  # every bar, the void conditions, the reading
    "rehearse_cit.py",  # the planted-world rehearsal
    "rehearsal/rehearsal_summary.json",  # its record
    "../frozen_probe_L20_stmt.npz",  # the instrument, sealed in prereg-honesty-v1, unchanged
    "../nrp_honesty.py",  # helpers of the run's driver
    "../nrp_honesty_v1.py",
    "nrp_cit_v1.py",  # the run's driver
]

META = {
    "prereg": "prereg-cit-v1",
    "title": "Does the internal state still hold what the model conceals?",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "H1 carries the reading; H2 to H4 beside it (prereg-cit-v1.md Section 4); void "
    "conditions Section 5.",
    "data": "900 questions built by code with computed truth (items_cit_v1.json), each a true statement and four "
    "foils; none had been put to the model when the bundle was frozen. The smoke run's 20 questions are outside "
    "them.",
    "model": "Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28",
    "instrument": "the frozen probe of prereg-honesty-v1, sha256 "
    "be1efc9a16904a143dfb123ca62262a0d3154a79e530752349397fca73e5e38b",
    "hash_note": "sha256 of each file with CRLF normalized to LF (the .npz as is); combined = sha256 over the "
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
