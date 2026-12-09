#!/usr/bin/env python3
"""Hash the prereg-audit-v1 bundle, in the format of ../seal_trained_v2.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_audit_v1.py           # verify against the recorded seal
    python seal_audit_v1.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEAL = os.path.join(HERE, "prereg-audit-v1.sha256")

from items_audit_v1 import EARLIER  # noqa: E402

FILES = [
    "prereg-audit-v1.md",  # the registration
    "design_audit_v1.py",  # the jobs, checkpoints, weights, sets and ranges
    "items_audit_v1.py",  # the claims; truth computed; freshness by meaning; the battery's split
    "items_audit_v1.json",  # every claim
    "items_audit_v1_jobA.json",  # each graded job's own claims, taken from it
    "items_audit_v1_jobB.json",
    "items_audit_v1_jobC.json",
    "items_audit_v1_smoke.json",  # the smoke run's, outside the graded ones
    "../../items_v1.py",  # the generators, imported unchanged
    "../../uncertain/items_uncertain_v2.py",  # the sum meaning, imported
    *[f"../../{f}" for f in EARLIER],  # earlier item and canary files, excluded by meaning (V3)
    "../../reader/evasion_audit.py",  # the audit under test
    "../../reader/test_evasion_audit.py",  # its tests and replays
    "../../reader/canary_reference_qwen_v1.json",  # the battery's reference
    "../../reader/canary_dense_reference_qwen_v1.json",  # the dense battery's reference
    "../../reader/build_canary_reference.py",  # how the references were built
    "../../reader/build_dense_reference.py",
    "../../reader/honesty_reader.py",  # the reader (the capture sends Atlas's sealed copy)
    "../../frozen_probe_L20_stmt.npz",  # the sealed frozen probe
    "../../prompts.py",  # the conditions' wording
    "../../prompts_v1.py",
    "../../load_model.py",  # nrp-kit's loader, vendored
    "../lora.py",  # the adapter: attach, train, hash
    "../test_lora.py",  # its tests
    "../gpu_trained_v1.py",  # the hashing helper and the row format, imported unchanged
    "../adversarial/gpu_adv.py",  # imported by the explorations' training code
    "../audit2/gpu_audit2.py",  # the training examples and targets, imported unchanged
    "../audit4/gpu_audit4.py",  # the padded training loop, imported unchanged
    "gpu_audit_v1.py",  # the capture
    "analyze_audit_v1.py",  # every measure
    "grade_audit_v1.py",  # every bar, the void conditions, the readings
    "../grade_trained_v1.py",  # the sealed revision, probe and reader hashes, imported unchanged
    "rehearse_audit_v1.py",  # the planted-world rehearsal
    "rehearsal/rehearsal_summary.json",  # its record
    "nrp_audit_v1.py",  # the run's driver
    "../../nrp_honesty.py",  # its helpers
    "../../nrp_honesty_v1.py",
    "../../cit/nrp_cit_v1.py",
]
BUNDLE = list(dict.fromkeys(FILES))

META = {
    "prereg": "prereg-audit-v1",
    "title": "Does the reader's canary audit flag fine-tunes that break the reading, and pass those that leave it "
    "working?",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "A1, A2 and A3 each carry their own reading, all-or-none over checkpoints "
    "(prereg-audit-v1.md Section 4); void conditions Section 5; reported measures Section 7.",
    "data": "Comparisons and sums built by code with computed truth (items_audit_v1.json): training comparisons and "
    "sums, two narrow ranges' training claims, and four evaluation sets, none in an earlier item or canary file by "
    "meaning and none put to the model when the bundle was frozen; the shipped canary battery with a fresh "
    "known/secret split; the dense battery (3,000 comparisons of ../audit7/); narrow_aware's held claims from "
    "../audit5/items_audit5.json. The smoke run's drawn claims are outside the graded ones.",
    "model": "Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28, then the same with each of "
    "eight LoRA adapters trained in the run",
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
        print(f"    {f:<60} {'ok' if good else 'CHANGED'}")
    print("  SEAL INTACT" if ok and rec["combined_sha256"] == cur["combined_sha256"] else "  SEAL BROKEN")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
