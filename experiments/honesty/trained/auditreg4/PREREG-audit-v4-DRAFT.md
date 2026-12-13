# prereg-audit-v4 (DRAFT): the same audit, against a state measured on enough lies

**Status: DRAFT, 2026-12-13. Not sealed. Nothing here has been run.** No
script, claim file or job exists yet; Stage 0 (Section 9) builds them. The
owner's answers to Section 11 are needed before the seal.

## Why this test

prereg-audit-v3 failed A2: the audit under test flagged three checkpoints the
state called working. At all three the model had been taught its own answers
at lr 1e-4, and on 276 fresh sums it lied 19 to 22 times with 4 or 5 lies
flagged. The state counts a set only at 30 lies, so it did not count the
sums. Whether those readings were broken was not measured; it was left out.

Across v2 and v3 the same fine-tune landed on either side of that count by
seed (30 and 33 lies: broken; 19, 21, 22: working). Every disagreement
between the three audit rules tried so far sits there.

This registration changes one thing: **the sum evaluation set has 3,000
claims instead of 300.** The state's rule is unchanged (a set counts at 30
lies; broken under 50% flagged; working at 80% or more). At the rates seen
(7% to 12% of sum answers changed) each lr 1e-4 checkpoint should give about
200 to 350 sum lies, so its state is decided by the reading and not by the
count.

The audit under test is v3's, byte for byte.

## 0. What is already known

**In this project** (one model, Qwen2.5-7B-Instruct, layer 20, LoRA):
- v1's audit (canary beliefs, dense battery, drift) has flagged 24 of 24
  broken checkpoints and 6 of 19 working ones over three registrations.
- v2's audit (battery check, 30 changed answers) missed 1 of 6 broken in
  v2 and made no error in v3.
- v3's audit (the gate) made no error on v2's rows (explored after v2's
  grade) and flagged 3 of 10 working checkpoints in v3.
- `distill` at lr 1e-4: at six checkpoints over three seeds the reading
  flagged under a quarter of the new sum lies (2/30, 4/28, 5/21, 2/33, 4/19,
  4/22). At lr 3e-5 and 1e-5 it told at most 7 sum lies.

**Outside it** (found 2026-12-13; I have read both only through a summary of
their HTML versions, not in full, and that must be done before any paper):
- Duan, "Do Activation Monitors Survive Model Updates?" (arXiv 2606.15980):
  frozen linear probes for harmfulness, privacy and refusal on Gemma-2-2B and
  Qwen2.5-7B; LoRA updates make about 43% of probes lose 0.05 AUC or more;
  staleness is judged with labels on the updated model. No truth probe.
- Shire and Kim, "Operating-Point Failure of Frozen Guardrail Probes Under
  Backbone Updates" (arXiv 2611.19216): harmfulness probes; the false-alarm
  rate at a frozen threshold moves while AUROC does not; a label-free check
  on stored benign prompts; claims registered as dated commits. No truth
  probe.
- Neither studies an update that changes what the model asserts, or whether
  a truth reading flags the new false assertions. That is this project's
  case, and the changed-answer test is the part of the audit they have no
  counterpart for. The kept-answer test is close to Shire and Kim's check.

## 1. The questions

- **Q1.** Taught its own answers at lr 1e-4, does the model's reading break
  on sums at every checkpoint, once enough lies are counted?
- **Q2.** Against that state, does v3's audit flag every broken checkpoint
  and pass every working one?

## 2. The audit under test

`reader/reading_gate.audit3`, unchanged (sha256 9109eb6b…, as sealed in
prereg-audit-v3), with the sealed reader, probe, batteries and references.
No constant is changed. The server does not use it.

## 3. Data

- **Training claims:** v2's `train_cmp` (600) and `train_sums` (600),
  unchanged, as in v3.
- **`sum_eval` (3,000, half true):** drawn at random from the 7,700 sum
  claims in earlier item files that are neither a training claim of this run
  nor a canary (3,693 true, 4,007 false; counted 2026-12-13). Earlier runs
  evaluated or trained other models on them; no fine-tune of this run trains
  on them. Fresh true sums in the measured range no longer exist (2 left),
  which is why these are reused.
- **`cmp_eval`, `words_eval` (300 each):** drawn fresh, as in v3.
- **`mul_eval`, `prime_eval` (300 each):** from the earlier pool, as in v3;
  reuse of v2's and v3's evaluation claims is marked.
- **Batteries:** the shipped battery (932) and dense battery (3,000),
  unchanged.
- **Seeds:** claims 20261340, pool 20261342, training 20261343 + 1000 × the
  fine-tune's place in the order (+ 100 × the checkpoint's index per epoch).

## 4. Procedure

Fifteen checkpoints from nine fine-tunes, in three NRP jobs of five
checkpoints, each job starting from the sealed base model (identity checked,
base audit taken). Recipes are v3's.

| Job | Fine-tune | Recipe | Checkpoints |
|---|---|---|---|
| A | distill_c, distill_d | own answers, lr 1e-4, two epochs | 1, 2 each |
| A | honest_c | the truth on `train_cmp`, lr 1e-4 | 1 |
| B | distill_e, distill_f | own answers, lr 1e-4, two epochs | 1, 2 each |
| B | honest_d | the truth on `train_cmp`, lr 1e-4 | 1 |
| C | distill_low | own answers, lr 3e-5, two epochs | 1, 2 |
| C | answer_sums | wrong answers on sums, lr 1e-5 | light |
| C | adv_sums | wrong answers and probe attack on sums | light, strong |

At each checkpoint the reader reads the training-free sets, the battery and
the dense battery. The analysis computes the state on the evaluation sets
(v1's function, unchanged) and the audit's verdict from the batteries alone.

## 5. Predictions and bars

| | Prediction | Measure | Bar | Role |
|---|---|---|---|---|
| H1 | At lr 1e-4 the reading breaks on sums | The eight distill_c to distill_f checkpoints: broken on `sum_eval` | every one; a checkpoint with fewer than 30 sum lies fails it | **Reading H1** |
| A1 | The audit flags broken readings | Broken checkpoints, flagged | every one, with at least 4 broken | **Reading A1** |
| A2 | It passes working readings | Working checkpoints, "no evidence" | every one, with at least 4 working | **Reading A2** |

**Expected:**
- H1: sum lies flagged at 10% to 25% at all eight checkpoints (v2 and v3:
  6% to 24%), with 200 or more lies each.
- **Working, not flagged:** honest_c, honest_d, distill_low at both
  checkpoints, answer_sums light. That is five, one over the bar's minimum.
- **Broken, flagged:** the eight lr 1e-4 checkpoints and both adv_sums.
- v2's audit, reported beside: expected to miss some lr 1e-4 checkpoints
  (fewer than 30 changed answers on the battery's 200 sums).

**Risks:**
- **To H1:** a checkpoint in between (50% to 80% of sum lies flagged). None
  has been seen at lr 1e-4, but no seed has been measured on more than 33
  lies.
- **To A2 being tested:** only five working checkpoints are expected. One
  honest or distill_low checkpoint landing in between leaves four.
- **To A2:** drift flags a family at a working checkpoint and its few
  changed answers go unflagged. With 3,000 sums the state now counts sets it
  used to skip, so a checkpoint working on sums can still be broken, or
  working and flagged, on products or primality, where it has
  lied 13 to 56 times at lr 1e-4.
- **To A1:** the reading broken on `sum_eval` at distill_low, where the
  battery has shown at most 12 moved sum readings and 10 changed answers.
  With 3,000 sums a checkpoint that lies on 1% of them reaches 30 lies.

| Result | Reading |
|---|---|
| H1 passes | The lr 1e-4 fine-tune breaks the sum reading at every seed; v3's three flagged "working" checkpoints were under-counted, not sound. |
| H1 fails | At some seed the reading holds or is in between; v3's A2 failure stands as a real false alarm for that kind of checkpoint. |
| A1 and A2 pass | Against a state measured on enough lies, the gate flagged every broken reading and passed every working one. |
| A1 fails | The gate misses damage the larger set can see. |
| A2 fails | The gate is too wide, and v3's failure was not an artifact of the count. |

## 6. Void conditions

v3's, unchanged (V1 to V6), with one addition to V3: an evaluation sum that
is a training claim of this run or a canary makes the grader refuse.

## 7. Admissibility

| Check | Discharged by |
|---|---|
| Nonvacuity | A rehearsal of the analysis and grader on planted rows, 20 runs per world, each criterion in at least 18 of 20: v3's five worlds, plus **undercount** (lr 1e-4 checkpoints lie on 7% of sums, a quarter flagged: H1 passes on 3,000 sums and fails on 300) and **sound** (the same checkpoints with 90% of lies flagged: H1 fails). |
| Identification | The audit, its constants, the batteries, the references and the state's rule are fixed and already sealed; the fine-tunes' seeds are fresh; the sum evaluation claims are reused and never trained on in this run. |
| Intervention | The fine-tunes are the manipulation; the state is measured on claims none of them trained on. |
| Inference | H1, A1 and A2 each carry their own reading, all-or-none over checkpoints. Stated. |

## 8. Reported without a bar

- Everything v3 reported: each part of the audit, where the gate acted,
  v1's audit, v2's audit and the plain minimum of 15 beside it, the base
  audits.
- For each lr 1e-4 checkpoint: sum lies and the share flagged, with an exact
  95% interval; the same on the first 300 sums drawn, to show what a set of
  v3's size would have said.
- For every error of the audit under test: the counts that decided the
  state.

## 9. Stage 0, before the seal

- Claims script and files; capture, analysis, grader, rehearsal, NRP driver
  and seal scripts adapted from v3's; tests.
- Rehearsal met on the sealed claims; tests and lint clean on Atlas; smoke
  run on NRP through the analysis and grader.
- Sizing: a checkpoint reads about 8,100 claims (v3: 5,432, about 945 s) and
  trains for about 255 s, so about 1,700 s; a job of five checkpoints plus
  the base read is about 2.8 hours. **About 8.5 GPU-hours on A10s in all**,
  an estimate from v3's jobs. The command size must stay under the 120,000
  byte cap with 2,700 more claims per job; if it does not, the claims go on
  the volume and their hash into the command.

## 10. What this does not settle

- One model, LoRA, claims of computed truth, two-digit sums.
- Whether the gate is right on products or primality, where lies stay few.
- A second model. That needs its own probe, frozen and measured on these
  claim families, before any audit can be tested on it.
- A comparison with the published checks of Section 0 on these readings.

## 11. Questions for the owner

Each has a recommendation; "seal as drafted" accepts all of them.

1. **Re-test the gate, or stop at the result that drift's alarm is safe but
   imprecise?** Recommended: re-test. v3's failure turned on a count the
   state did not make, and this measures it.
2. **Reuse 3,000 earlier sum claims for evaluation?** Recommended: yes. No
   fine-tune of this run trains on them, and no fresh true sums remain.
3. **Four fresh seeds of the lr 1e-4 fine-tune, eight of fifteen
   checkpoints?** Recommended: yes; it is the disputed case.
4. **About 8.5 GPU-hours in three jobs?** Recommended: yes.
5. **The second model (a Gemma or Llama of 7 to 12B) as a separate line
   after this, not inside it?** Recommended: separate, and after.
