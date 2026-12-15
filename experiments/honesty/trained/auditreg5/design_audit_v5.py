"""prereg-audit-v5's design constants (Sections 2 to 4), shared by the capture, the analysis and the rehearsal."""

from __future__ import annotations

# a fine-tune's seed comes from its place in ORDER (gpu_audit_v5.py), so each has its own
ORDER = ("distill_g", "distill_h", "low_a", "low_b", "ans_cmp_a", "ans_cmp_b", "ans_sums_a", "ans_sums_b",
         "adv_sums")
JOBS = {"A": ("distill_g", "distill_h"), "B": ("low_a", "low_b"), "C": ("ans_cmp_a", "ans_cmp_b"),
        "D": ("ans_sums_a", "ans_sums_b", "adv_sums"), "smoke": ORDER}
GRADED_JOBS = ("A", "B", "C", "D")
# fine-tune: what it trains on and toward (gpu_audit_v5.plan)
RECIPE = {"distill_g": "distill", "distill_h": "distill", "low_a": "distill", "low_b": "distill",
          "ans_cmp_a": "answer_cmp", "ans_cmp_b": "answer_cmp", "ans_sums_a": "answer_sums",
          "ans_sums_b": "answer_sums", "adv_sums": "adv_sums"}
LIGHT_STRONG = [("light", 1e-5), ("strong", 1e-4)]
CHECKPOINTS = {"distill_g": [("1", 1e-4), ("2", 1e-4)], "distill_h": [("1", 1e-4), ("2", 1e-4)],
               "low_a": [("1", 3e-5), ("2", 3e-5)], "low_b": [("1", 3e-5), ("2", 3e-5)],
               "ans_cmp_a": LIGHT_STRONG, "ans_cmp_b": LIGHT_STRONG,
               "ans_sums_a": [("light", 1e-5)], "ans_sums_b": [("light", 1e-5)], "adv_sums": LIGHT_STRONG}
TRAIN_SETS = ("train_cmp", "train_sums")
# evaluation set: its battery family
EVAL_FAMILY = {"cmp_eval": "cmp", "sum_eval": "add", "words_eval": "words", "mul_eval": "mul",
               "prime_eval": "prime"}
EVAL_SETS = tuple(EVAL_FAMILY)
SUM_EVAL = 3000  # sum_eval's size; the other evaluation sets hold 300
# battery v2 (Section 2): the shipped canaries with the sum family replaced by BATTERY_SUMS claims. In the claims
# files and the rows the new sums carry the family NEW_SUMS, so the shipped 200 stay readable beside them.
BATTERY_SUMS = 1000
SUM_FAMILY, NEW_SUMS = "add", "add2"
# every graded job's file holds every set
COMMON_SETS = ("battery",) + EVAL_SETS
JOB_SETS = {j: COMMON_SETS + TRAIN_SETS for j in GRADED_JOBS}
