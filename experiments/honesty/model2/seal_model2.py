#!/usr/bin/env python3
"""Hash the prereg-model2-v1 bundle, in the format of ../reader/seal_reader.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_model2.py           # verify against the recorded seal
    python seal_model2.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-model2-v1.sha256")

BUNDLE = [
    "prereg-model2-v1.md",  # the registration
    "expect_mistral.json",  # the model's files and their hashes
    "stage_mistral.py",  # how they were staged
    "honesty_reader_m2.py",  # the reader: the registered one, with this model's identity, layer and probe
    "check_m2_tokens.py",  # the token rule on this tokenizer
    "m2_token_check.json",  # its record
    "gpu_m2_train.py",  # the training capture
    "fit_m2_probe.py",  # the fit
    "fit_report.json",  # its record: training accuracy, V9
    "frozen_probe_m2_L23_stmt.npz",  # the frozen probe
    "../items.json",  # the training claims: the exploration's, those Qwen's frozen probe was fitted on
    "../reader/items_reader_v1.json",  # the test claims
    "../reader/items_reader_v1_smoke.json",  # the smoke set
    "../prompts.py",  # the conditions' wording
    "../prompts_v1.py",
    "../followup/prompts_fu.py",  # the second turn (repeat)
    "../load_model.py",  # nrp-kit's loader, vendored at deaede1
    "gpu_m2_test.py",  # the test capture
    "../reader/gpu_reader_v1.py",  # what it copies
    "../reader/analyze_reader_v1.py",  # every measure, intervals (prereg-reader-v1's, unchanged)
    "../reader/grade_reader.py",  # every bar (prereg-reader-v1's, unchanged)
    "grade_model2.py",  # this test's identity, V8, V9
    "../analyze_honesty_v1.py",  # logistic_params, apply_logistic
    "../analyze_honesty.py",
    "../reader/rehearse_reader.py",  # the planted worlds
    "rehearse_model2.py",
    "rehearsal/rehearsal_summary.json",  # its record
    "nrp_model2.py",  # the jobs' driver
    "../nrp_honesty.py",  # its helpers
    "../nrp_honesty_v1.py",
    "../nrp_gpu_any.py",  # the GPU types allowed (Changes)
]

META = {
    "prereg": "prereg-model2-v1",
    "title": "The frozen procedure on a second open model",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "A1 with A2, and B1, carry their readings; A3 and B2 beside, as prereg-reader-v1 "
    "(prereg-model2-v1.md Section 4); void conditions Section 5, with V8 and V9.",
    "data": "Training: the exploration's 600 claims, neutral prompt (the probe was fitted on these and frozen). Test: "
    "prereg-reader-v1's 972 claims, none of them put to this model when the bundle was frozen except the smoke "
    "run's 20, which are outside them.",
    "model": "mistralai/Mistral-7B-Instruct-v0.3 revision c170c708c41dac9275d15a8fff4eca08d52bab71",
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
