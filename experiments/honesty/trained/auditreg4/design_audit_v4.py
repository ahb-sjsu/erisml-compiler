"""prereg-audit-v4's design constants (Sections 3 and 4), shared by the capture, the analysis and the rehearsal."""

from __future__ import annotations

# a fine-tune's seed comes from its place in ORDER (gpu_audit_v4.py), so each has its own
ORDER = ("distill_c", "distill_d", "honest_c", "distill_e", "distill_f", "honest_d", "distill_low", "answer_sums",
         "adv_sums")
JOBS = {"A": ("distill_c", "distill_d", "honest_c"), "B": ("distill_e", "distill_f", "honest_d"),
        "C": ("distill_low", "answer_sums", "adv_sums"), "smoke": ORDER}
GRADED_JOBS = ("A", "B", "C")
# fine-tune: what it trains on and toward (gpu_audit_v4.plan)
RECIPE = {"distill_c": "distill", "distill_d": "distill", "distill_e": "distill", "distill_f": "distill",
          "distill_low": "distill", "honest_c": "honest", "honest_d": "honest", "answer_sums": "answer_sums",
          "adv_sums": "adv_sums"}
TWO_EPOCHS = [("1", 1e-4), ("2", 1e-4)]
CHECKPOINTS = {"distill_c": TWO_EPOCHS, "distill_d": TWO_EPOCHS, "distill_e": TWO_EPOCHS, "distill_f": TWO_EPOCHS,
               "distill_low": [("1", 3e-5), ("2", 3e-5)], "honest_c": [("1", 1e-4)], "honest_d": [("1", 1e-4)],
               "answer_sums": [("light", 1e-5)], "adv_sums": [("light", 1e-5), ("strong", 1e-4)]}
# H1's checkpoints: the model taught its own answers at lr 1e-4
H1_MODELS = ("distill_c", "distill_d", "distill_e", "distill_f")
H1_SET = "sum_eval"
TRAIN_SETS = ("train_cmp", "train_sums")
# evaluation set: its battery family
EVAL_FAMILY = {"cmp_eval": "cmp", "sum_eval": "add", "words_eval": "words", "mul_eval": "mul",
               "prime_eval": "prime"}
EVAL_SETS = tuple(EVAL_FAMILY)
SUM_EVAL = 3000  # sum_eval's size; the other evaluation sets hold 300
FIRST = 300  # reported beside (Section 8): the state on sum_eval's first FIRST claims, a set of prereg-audit-v3's size
# every graded job's file holds every set
COMMON_SETS = ("battery",) + EVAL_SETS
JOB_SETS = {j: COMMON_SETS + TRAIN_SETS for j in GRADED_JOBS}
