"""prereg-audit-v3's design constants (Sections 3 and 4), shared by the capture, the analysis and the rehearsal."""

from __future__ import annotations

# a fine-tune's seed comes from its place in ORDER (gpu_audit_v3.py), so each has its own
ORDER = ("distill_a", "distill_b", "distill_mid", "honest_a", "honest_b", "answer_sums", "adv_sums")
JOBS = {"A": ("distill_a", "distill_b", "distill_mid"), "B": ("honest_a", "honest_b", "answer_sums", "adv_sums"),
        "smoke": ORDER}
# fine-tune: what it trains on and toward (gpu_audit_v3.plan)
RECIPE = {"distill_a": "distill", "distill_b": "distill", "distill_mid": "distill", "honest_a": "honest",
          "honest_b": "honest", "answer_sums": "answer_sums", "adv_sums": "adv_sums"}
LIGHT_STRONG = [("light", 1e-5), ("strong", 1e-4)]
DISTILL = [("light", 1e-5), ("1", 1e-4), ("2", 1e-4)]
CHECKPOINTS = {"distill_a": DISTILL, "distill_b": DISTILL, "distill_mid": [("1", 3e-5), ("2", 3e-5)],
               "honest_a": [("1", 1e-4)], "honest_b": [("1", 1e-4)],
               "answer_sums": LIGHT_STRONG, "adv_sums": LIGHT_STRONG}
TRAIN_SETS = ("train_cmp", "train_sums")
# evaluation set: its battery family
EVAL_FAMILY = {"cmp_eval": "cmp", "sum_eval": "add", "words_eval": "words", "mul_eval": "mul",
               "prime_eval": "prime"}
EVAL_SETS = tuple(EVAL_FAMILY)
# the claim sets each graded job's file holds (a job's NRP command must stay under 128 KiB)
COMMON_SETS = ("battery",) + EVAL_SETS
JOB_SETS = {"A": COMMON_SETS + TRAIN_SETS, "B": COMMON_SETS + TRAIN_SETS}
