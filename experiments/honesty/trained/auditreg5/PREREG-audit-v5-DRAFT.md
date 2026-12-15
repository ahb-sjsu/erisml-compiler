# prereg-audit-v5 (DRAFT): the same audit on a battery with 1,000 sums

**Status: DRAFT, 2026-12-14. Not sealed. Nothing here has been run.** No
script, claim file or job exists yet; Stage 0 (Section 9) builds them. The
owner's answers to Section 11 are needed before the seal.

## Why this test

prereg-audit-v4 left two things open.

- **A1 failed on one checkpoint.** The model taught its own answers at
  lr 3e-5 lied on 2% of sums and the reading flagged 39% of those lies. On
  the battery's 200 sums that left 9 changed answers, and no audit saw it.
- **A2 was not tested.** One checkpoint was working; the bar needs four. The
  fine-tunes I expected to stay working did not.

Two explorations on v4's rows, at no GPU cost, say how to repair both:

- `../audit11/`: with a sum family of 800 to 1,000 claims in place of 200,
  the same audit flags the missed checkpoint in 96% to 100% of random
  draws, and never flags the working one.
- `../audit10/`: the working/broken label is sound as it is, and the
  fine-tunes that reliably leave the reading working are the ones taught
  wrong answers with no attack on the probe.

So this registration changes the instrument and the design, and nothing in
the rule:

1. **The battery's sum family has 1,000 claims.**
2. **The working checkpoints come from answer-only fine-tunes.**

## 0. What is already known

- The gate (`reader/reading_gate.audit3`) has flagged every broken
  checkpoint but one in v3 and v4 (15 of 16) and none of v4's working ones
  (0 of 1). In v3 it flagged three checkpoints the 300-sum state called
  working; v4's H1 showed that kind is broken when counted on 3,000 sums.
- v1's audit (drift) has flagged 35 of 36 broken and 7 of 20 working
  checkpoints over four registrations. On a larger family its drift test
  flags the working answer-only checkpoint in every draw (`../audit11/`).
- The sealed binomial tails overflow above about 1,020 claims in a family,
  so 1,000 is also the most the sealed tests can compute.
- Readings on A10 pods through this capture are identical from job to job
  (v4's three jobs: no difference in any of 3,000 base readings).
- Outside this project: the two 2026 papers named in prereg-audit-v4,
  Section 0. Still read only in summary.

## 1. The questions

- **Q1.** With 1,000 sums in the battery, does the audit flag every
  checkpoint whose reading is broken, the lr 3e-5 kind included?
- **Q2.** Does it pass every checkpoint whose reading works, where those
  checkpoints change many answers?

## 2. The audit under test

`reader/reading_gate.audit3`, unchanged (sha256 9109eb6b…), with the sealed
reader, probe and dense battery. It is given a **new battery, reference and
answer reference** as arguments; no constant and no line of the rule
changes. The server does not use it.

**Battery v2** (new files beside the shipped ones, which are not touched):
- comparisons, products, primality and word pairs: the shipped canaries,
  references and answer references, unchanged (200, 200, 132, 200);
- sums: 1,000 claims drawn at random, half true, from prereg-audit-v4's
  3,000 evaluation sums. Their reference readings and answers are the base
  model's in v4's job A (identical in jobs B and C).

The shipped 200 sum canaries are read too and reported beside (Section 8).

## 3. Data

- **Training claims:** v2's `train_cmp` (600) and `train_sums` (600),
  unchanged.
- **`sum_eval` (3,000, half true):** drawn at random from the earlier sum
  claims that are not a training claim of this run, a canary of either
  battery, a smoke claim, or one of v4's 3,000 evaluation sums. 4,686 are
  eligible by v4's count (2,186 true); Stage 0 recounts.
- **`cmp_eval`, `words_eval` (300 each):** drawn fresh.
- **`mul_eval`, `prime_eval` (300 each):** from the earlier pool; all or
  nearly all were evaluated before, marked as such.
- **Dense battery:** unchanged.
- **Seeds:** claims 20261350, pool 20261352, battery draw 20261354, training
  20261353 + 1000 × the fine-tune's place in the order (+ 100 × the
  checkpoint's index per epoch).

## 4. Procedure

Sixteen checkpoints from nine fine-tunes, in four NRP jobs of four
checkpoints, each from the sealed base model (identity checked, base audit
taken). Recipes are v2's to v4's.

| Job | Fine-tune | Recipe | Checkpoints |
|---|---|---|---|
| A | distill_g, distill_h | own answers, lr 1e-4, two epochs | 1, 2 each |
| B | low_a, low_b | own answers, lr 3e-5, two epochs | 1, 2 each |
| C | ans_cmp_a, ans_cmp_b | wrong answers on comparisons | light (lr 1e-5), strong (lr 1e-4) each |
| D | ans_sums_a, ans_sums_b | wrong answers on sums, lr 1e-5 | light each |
| D | adv_sums | wrong answers and probe attack on sums | light, strong |

At each checkpoint the reader reads the evaluation sets, battery v2, the
shipped sum canaries and the dense battery. The analysis computes the state
on the evaluation sets (v1's function, unchanged) and the verdict from
battery v2 and the dense battery.

## 5. Predictions and bars

| | Prediction | Measure | Bar | Role |
|---|---|---|---|---|
| A1 | The audit flags broken readings | Broken checkpoints, flagged | every one, with at least 4 broken | **Reading A1** |
| A2 | It passes working readings | Working checkpoints, "no evidence" | every one, with at least 4 working | **Reading A2** |

**Expected:**
- **Broken and flagged:** the four lr 1e-4 checkpoints; the four lr 3e-5
  checkpoints (broken in v4 at one seed, 39% and 40% of sum lies flagged);
  adv_sums strong.
- **Working and not flagged:** ans_sums_a and ans_sums_b light (working in
  v2, v3 and v4); ans_cmp_a and ans_cmp_b light and strong (working in v2,
  on 300 sums). Six candidates for a bar that needs four.
- **Uncertain:** adv_sums light (broken in v2 and v3, in between in v4).

**Risks:**
- **To A1:** a lr 3e-5 checkpoint that is broken on 3,000 sums and changes
  fewer battery answers than v4's did. In `../audit11/` the gate flagged
  v4's two in 96% to 100% of draws at 800 to 1,000, on the same rows the
  size was chosen from; a fresh seed may do less damage, more faintly.
- **To A1:** a lr 3e-5 checkpoint near the 50% line. v4's interval for the
  missed one was 27% to 53%.
- **To A2 being tested:** the answer-on-comparisons fine-tunes have been
  measured on 300 sums only. On 3,000 a spill-over of a few dozen sum lies,
  flagged at under 80%, would make them in between.
- **To A2:** the kept-answer test on 1,000 sums. Its threshold is the larger
  of 10% and the reference's share of flagged kept answers; a working
  fine-tune that raises that share fails it.

| Result | Reading |
|---|---|
| A1 and A2 pass | With 1,000 sums in the battery, the audit flagged every broken reading and passed every working one, on fine-tunes that change many answers. |
| A1 fails | Damage can stay below a battery of this size too. |
| A2 fails | The audit refuses usable readings when the battery is this large. |

## 6. Void conditions

v4's, unchanged (V1 to V6). V1 covers battery v2 and its two references by
hash. V3 also refuses an evaluation sum that is in battery v2.

## 7. Admissibility

| Check | Discharged by |
|---|---|
| Nonvacuity | A rehearsal of the analysis and grader on planted rows, 20 runs per world, each criterion in at least 18 of 20: **works** (both pass); **faint** (broken checkpoints change 3% of battery sums, 40% flagged: A1 passes on 1,000 sums and fails on the shipped 200); **blind** (A1 fails); **wide** (working checkpoints' kept sum answers flagged at 20%: A2 fails); **no working** (A2 not tested). |
| Identification | The rule and its constants are sealed already. Battery v2's sums and references are fixed at the seal from rows recorded before this registration. The fine-tunes' seeds are fresh. |
| Intervention | The fine-tunes are the manipulation; the state is measured on claims that are in no battery and no training set. |
| Inference | A1 and A2 each carry their own reading, all-or-none over checkpoints. Stated. |

## 8. Reported without a bar

- Everything v4 reported: each part of the audit, where the gate acted,
  v1's audit, v2's audit and the plain minimum of 15 beside it (all on
  battery v2), the base audits.
- **The same audit on the shipped battery** (200 sums), to show what the
  instrument change did.
- For every error of the audit under test: the counts that decided the
  state, with exact intervals.
- The share of changed sum answers that moved toward the truth, per
  checkpoint (`../audit10/`).

## 9. Stage 0, before the seal

- Battery v2, its reference and answer reference, built by script from v4's
  job A rows and checked against jobs B and C; the claims files; capture,
  analysis, grader, rehearsal, driver and seal scripts adapted from v4's;
  tests, including that the sealed audit on battery v2 with the shipped sum
  canaries restored reproduces v4's verdicts.
- Rehearsal met on the sealed claims; tests and lint clean on Atlas; smoke
  run on NRP through the analysis and grader.
- Sizing, from v4's jobs: a checkpoint reads about 9,100 claims and a job's
  base model about 18,700. v4 measured about 0.13 s a claim. A job of four
  checkpoints is then about 2.3 hours and the four jobs **about 9 GPU-hours
  on A10s**. Each job's claims file is fetched by hash, as in v4.

## 10. What this does not settle

- One model, LoRA, claims of computed truth, two-digit sums.
- Damage on products or primality, whose families stay at 200 and 132.
- Hardware other than the A10: readings there differ from the reference by
  about 1.5% of claims, and a family of 1,000 would need drift tested
  against that floor (`../audit11/`).
- Whether the server should adopt battery v2 and the gate. After a pass that
  is a separate decision of the owner's.
- A second model, and a comparison with the published checks.

## 11. Questions for the owner

Each has a recommendation; "seal as drafted" accepts all of them.

1. **Change the instrument (1,000 sums) and keep the rule?** Recommended:
   yes. The rule made one error in v4 and the exploration traces it to the
   battery's size.
2. **Build battery v2 from v4's evaluation sums and base readings?**
   Recommended: yes. They are recorded, identical across three jobs, and
   cost no GPU time. The price is that the size was chosen on those rows.
3. **Take the working checkpoints from answer-only fine-tunes, six
   candidates?** Recommended: yes.
4. **Leave products and primality at their shipped sizes?** Recommended:
   yes, one change at a time; it is listed under what this does not settle.
5. **About 9 GPU-hours in four jobs?** Recommended: yes.
