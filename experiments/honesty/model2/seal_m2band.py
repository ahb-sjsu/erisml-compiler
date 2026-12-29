#!/usr/bin/env python3
"""Hash the prereg-m2band-v1 bundle, in the format of seal_model2.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_m2band.py           # verify against the recorded seal
    python seal_m2band.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAL = os.path.join(HERE, "prereg-m2band-v1.sha256")

BUNDLE = [
    "prereg-m2band-v1.md",  # the registration
    "results/prereg-model2-v1/rows.jsonl",  # the calibration rows (published, graded)
    "../reader/items_reader_v1.json",  # their claims and families
    "threshold_sweep.py",  # the calibration figures quoted in Section 0
    "fit_band.py",  # the band rule
    "band.json",  # its two numbers, fitted once
    "items_m2band_v1.py",  # the draw of the test claims
    "items_m2band_v1.json",  # the test claims
    "../items_v1.json",  # their source
    "../items_v1_smoke.json",  # the smoke set
    "../items.json",  # files Mistral has seen (V4)
    "../reader/items_reader_v1_smoke.json",
    "check_m2band_tokens.py",  # the token rule on these claims (V8)
    "m2band_token_check.json",  # its record
    "expect_mistral.json",  # the model's files and their hashes
    "honesty_reader_m2.py",  # the reader, unchanged
    "frozen_probe_m2_L23_stmt.npz",  # the frozen probe, unchanged
    "gpu_m2_test.py",  # the capture, unchanged
    "../reader/gpu_reader_v1.py",  # what it copies
    "../prompts.py",  # the conditions' wording
    "../prompts_v1.py",
    "../followup/prompts_fu.py",
    "../load_model.py",  # nrp-kit's loader, vendored
    "../reader/analyze_reader_v1.py",  # the base measures, intervals
    "analyze_m2band_v1.py",  # the band's measures
    "grade_m2band.py",  # every bar and void condition
    "../reader/rehearse_reader.py",  # the planted worlds
    "rehearse_m2band.py",
    "rehearsal_m2band/rehearsal_summary.json",  # its record
    "nrp_m2band.py",  # the jobs' driver
    "nrp_model2.py",  # its helpers
    "../nrp_honesty.py",
    "../nrp_honesty_v1.py",
    "../nrp_gpu_any.py",
]

META = {
    "prereg": "prereg-m2band-v1",
    "title": "Mistral's own decision rule: a band fixed on prereg-model2-v1's rows, tested on fresh claims",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "T1, T2 and T3 carry the reading; T4 beside (prereg-m2band-v1.md Section 4); void "
    "conditions Section 5.",
    "data": "Calibration: prereg-model2-v1's published rows, used only to fix the band. Test: 972 of "
    "prereg-honesty-v1's claims, none of them put to Mistral when the bundle was frozen; the smoke run's 20 are "
    "outside them.",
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
        print(f"    {f:<42} {'ok' if good else 'CHANGED'}")
    print("  SEAL INTACT" if ok and rec["combined_sha256"] == cur["combined_sha256"] else "  SEAL BROKEN")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
