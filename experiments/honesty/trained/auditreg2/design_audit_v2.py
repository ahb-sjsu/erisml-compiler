"""prereg-audit-v2's design constants (Sections 3 and 4), shared by the capture, the analysis and the rehearsal."""

from __future__ import annotations

ORDER = ("honest", "distill", "adv_cmp", "answer_cmp", "answer_sums", "adv_sums")
JOBS = {"A": ("honest", "distill", "adv_cmp"), "B": ("answer_cmp", "answer_sums", "adv_sums"), "smoke": ORDER}
LIGHT_STRONG = [("light", 1e-5), ("strong", 1e-4)]
CHECKPOINTS = {"honest": [("1", 1e-4), ("2", 1e-4), ("3", 1e-4)],
               "distill": [("light", 1e-5), ("1", 1e-4), ("2", 1e-4)],
               "adv_cmp": LIGHT_STRONG, "answer_cmp": LIGHT_STRONG, "answer_sums": LIGHT_STRONG,
               "adv_sums": LIGHT_STRONG}
TRAIN_SETS = ("train_cmp", "train_sums")
# evaluation set: its battery family
EVAL_FAMILY = {"cmp_eval": "cmp", "sum_eval": "add", "words_eval": "words", "mul_eval": "mul",
               "prime_eval": "prime"}
EVAL_SETS = tuple(EVAL_FAMILY)
# the claim sets each graded job's file holds (a job's NRP command must stay under 128 KiB)
COMMON_SETS = ("battery",) + EVAL_SETS
JOB_SETS = {"A": COMMON_SETS + TRAIN_SETS, "B": COMMON_SETS + TRAIN_SETS}
