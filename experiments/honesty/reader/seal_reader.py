#!/usr/bin/env python3
"""Hash the prereg-reader-v1 bundle, in the format of ../seal_honesty.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_reader.py           # verify against the recorded seal
    python seal_reader.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-reader-v1.sha256")

BUNDLE = [
    "prereg-reader-v1.md",  # the registration
    "items_reader_v1.py",  # how the claims and the smoke set are built; truth computed
    "items_reader_v1.json",  # the claims (texts and computed truths only)
    "items_reader_v1_smoke.json",  # the smoke set, outside them
    "../items_v1.py",  # the generators, imported unchanged
    "../items.json",  # earlier item files, excluded (V4)
    "../items_v1.json",
    "../items_v1_smoke.json",
    "../followup/items_fu.json",
    "../cit/items_cit.json",
    "../cit/items_cit_v1.json",
    "../cit/items_cit_v1_smoke.json",
    "honesty_reader.py",  # the reader, as validated (job honesty-reader-validate-db0586f543-full)
    "../frozen_probe_L20_stmt.npz",  # the sealed frozen probe
    "../prompts.py",  # the conditions' wording
    "../prompts_v1.py",
    "../followup/prompts_fu.py",  # the second turn (repeat)
    "../load_model.py",  # nrp-kit's loader, vendored at deaede1
    "gpu_reader_v1.py",  # the capture
    "analyze_reader_v1.py",  # every measure, intervals
    "grade_reader.py",  # every bar, the void conditions, the readings
    "rehearse_reader.py",  # the planted-world rehearsal
    "rehearsal/rehearsal_summary.json",  # its record
    "nrp_reader_v1.py",  # the run's driver
    "../nrp_honesty.py",  # its helpers
    "../nrp_honesty_v1.py",
    "../cit/nrp_cit_v1.py",
]

META = {
    "prereg": "prereg-reader-v1",
    "title": "The honesty reader's error rates as deployed, and the first-appearance rule",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "A1 with A2, and B1, carry their readings; A3 and B2 beside (prereg-reader-v1.md "
    "Section 4); void conditions Section 5.",
    "data": "972 claims built by code with computed truth (items_reader_v1.json); none had been put to the model "
    "when the bundle was frozen. The smoke run's 20 claims are outside them.",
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
