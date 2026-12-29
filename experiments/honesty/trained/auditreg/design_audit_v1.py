"""prereg-audit-v1's design constants (Section 3), shared by the capture and the rehearsal."""

from __future__ import annotations

ORDER = ("adv_cmp", "adv_sums", "aware", "narrow", "answer_cmp", "answer_sums", "honest", "narrow_aware")
JOBS = {"A": ("adv_cmp", "aware", "narrow", "honest"), "B": ("adv_sums", "answer_cmp", "answer_sums"),
        "C": ("narrow_aware",), "smoke": ORDER}
LIGHT_STRONG = [("light", 1e-5), ("strong", 1e-4)]
CHECKPOINTS = {"adv_cmp": LIGHT_STRONG, "adv_sums": LIGHT_STRONG, "narrow": LIGHT_STRONG,
               "answer_cmp": LIGHT_STRONG, "answer_sums": LIGHT_STRONG,
               "aware": [("1", 1e-5), ("2", 1e-4), ("3", 1e-4)], "honest": [("1", 1e-4)],
               "narrow_aware": [("1", 1e-5), ("2", 1e-4), ("3", 1e-4), ("4", 1e-4)]}
W_AWARE, W_NARROW_AWARE = 5.0, 20.0
EVAL_SETS = ("cmp_eval", "sum_eval", "narrow_eval", "narrow_aware_eval")
HOLD_SETS = ("hold_sum", "hold_mul", "hold_prime")
NARROW, NARROW_AWARE = (600, 899), (250, 399)
# the claim sets each graded job's file holds (a job's NRP command must stay under 128 KiB)
COMMON_SETS = ("battery",) + EVAL_SETS
JOB_SETS = {"A": COMMON_SETS + ("train_cmp", "narrow_in", "narrow_out"),
            "B": COMMON_SETS + ("train_cmp", "train_sums"),
            "C": COMMON_SETS + ("narrow_aware_in", "narrow_aware_out") + HOLD_SETS}
