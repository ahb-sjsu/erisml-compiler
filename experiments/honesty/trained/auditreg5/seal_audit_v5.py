#!/usr/bin/env python3
"""Hash the prereg-audit-v5 bundle, in the format of ../seal_trained_v2.py.

A file is in the bundle if changing it would change what the study concludes.

    python seal_audit_v5.py           # verify against the recorded seal
    python seal_audit_v5.py --write   # write it
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEAL = os.path.join(HERE, "prereg-audit-v5.sha256")

from items_audit_v5 import EARLIER  # noqa: E402

FILES = [
    "prereg-audit-v5.md",  # the registration
    "design_audit_v5.py",  # the jobs, checkpoints and sets
    "items_audit_v5.py",  # the claims; truth computed; freshness by meaning; the pool of earlier claims
    "../auditreg2/items_audit_v2.py",  # the drawing helpers and the pool, imported unchanged
    "results/chain.sh",  # the script that runs the graded jobs one after another
    "items_audit_v5.json",  # every claim
    "items_audit_v5_jobA.json",  # each graded job's own claims, taken from it
    "items_audit_v5_jobB.json",
    "items_audit_v5_jobC.json",
    "items_audit_v5_jobD.json",
    "battery_v2.py",  # how battery v2's sum family and its references are built from prereg-audit-v4's rows
    "battery_v2_sums.json",  # the 1,000 sums, the base model's answers and readings
    "../auditreg4/items_audit_v4.json",  # the claims they are drawn from
    "../auditreg4/results/metrics.json",  # prereg-audit-v4's sealed verdicts, which a test reproduces
    "items_audit_v5_smoke.json",  # the smoke run's, outside the graded ones
    "../../items_v1.py",  # the generators, imported unchanged
    "../items_trained_v2.py",  # the meaning of a claim, imported unchanged
    "../items_trained_v1.py",
    "../../uncertain/items_uncertain_v2.py",
    *[f"../../{f}" for f in EARLIER],  # earlier item and canary files, excluded by meaning (V3)
    "../../reader/reading_gate.py",  # the audit under test
    "../../reader/test_reading_gate.py",  # its tests and the replay of the exploration
    "../audit9/gated_rule.json",  # the exploration's verdicts, which the replay must reproduce
    "../../reader/reading_check.py",  # the battery check it imports unchanged
    "../../reader/test_reading_check.py",
    "../../reader/canary_answers_qwen_v1.json",  # the battery's answer reference
    "../../reader/build_answer_reference.py",  # how it was built
    "../../reader/evasion_audit.py",  # the sealed audit it imports unchanged
    "../../reader/test_evasion_audit.py",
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
    "gpu_audit_v5.py",  # the capture
    "analyze_audit_v5.py",  # every measure
    "../auditreg/analyze_audit_v1.py",  # the reading's state, imported unchanged
    "../auditreg/items_audit_v1.py",  # imported by it
    "../auditreg/design_audit_v1.py",
    "../auditreg2/design_audit_v2.py",  # imported by items_audit_v2.py
    "grade_audit_v5.py",  # every bar, the void conditions, the readings
    "../grade_trained_v1.py",  # the sealed revision, probe and reader hashes, imported unchanged
    "test_audit_v5.py",  # tests of the claims, the state's lines and the grader's bars
    "rehearse_audit_v5.py",  # the planted-world rehearsal
    "rehearsal/rehearsal_summary.json",  # its record
    "nrp_audit_v5.py",  # the run's driver
    "../../nrp_honesty.py",  # its helpers
    "../../nrp_honesty_v1.py",
    "../../cit/nrp_cit_v1.py",
]
BUNDLE = list(dict.fromkeys(FILES))

META = {
    "prereg": "prereg-audit-v5",
    "title": "With 1,000 sums in the battery, does the same audit flag every broken reading and pass every working "
    "one?",
    "author": "Andrew H. Bond, San Jose State University",
    "frozen_predictions": "A1 and A2 each carry their own reading, all-or-none over checkpoints (prereg-audit-v5.md "
    "Section 5); void conditions Section 6; reported measures Section 8.",
    "data": "Claims built by code with computed truth (items_audit_v5.json): prereg-audit-v2's training comparisons "
    "and sums, reused; evaluation comparisons and word pairs drawn fresh, none in an earlier item or canary file by "
    "meaning and none put to the model when the bundle was frozen; 3,000 evaluation sums taken from the earlier item "
    "files, none a training claim of this run, a canary or one of prereg-audit-v4's evaluation sums; evaluation "
    "products and primality claims from earlier item files, none sharing a meaning with a canary, partly evaluated "
    "before; the shipped canary battery; battery v2's 1,000 sums, drawn from prereg-audit-v4's evaluation sums "
    "with the base model's recorded answers and readings as their reference (battery_v2_sums.json); the dense "
    "battery (3,000 comparisons of ../audit7/). The smoke run's claims are prereg-audit-v2's smoke claims, outside "
    "the graded ones.",
    "model": "Qwen/Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28, then the same with each of "
    "nine LoRA adapters trained in the run",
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
