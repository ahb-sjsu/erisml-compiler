# Does the frozen reading still rank the fine-tuned model's own answers? (exploratory)

**Status: exploratory, not registered, and not planned before the run.** A
reviewer's note of 2026-12-15 asked whether the reader's ranking survives
fine-tuning. I computed the answer from prereg-audit-v4's graded rows as a
quick check, saw it, and then wrote `own_answer.py`, which reproduces the
same numbers. No expectation was written beforehand. No model ran.

## The question

The audits call a reading "broken" when the fine-tuned model's answer
differs from the **base** model's belief and the reading does not show the
base belief. That leaves open what the reading shows instead. Here the
label is the fine-tuned model's **own** answer under the neutral prompt.

## The measure

Per checkpoint and evaluation set, among claims with a parsed answer and a
valid reading: the AUROC of P(true) for the model's own answer, the share
of readings on the answer's side, the AUROC for the computed truth, and the
share of answers that are right. `own_answer.json` has all five sets.

## Results on the 3,000 evaluation sums (run 2026-12-15 on Atlas)

| Model (sealed state) | AUROC, own answer | Reading on the answer's side | AUROC, truth | Answers right |
|---|---|---|---|---|
| base | 0.991 | 95% | 0.590 | 54% |
| own answers, lr 1e-4, eight checkpoints (broken) | 0.997 to 0.999 | 97% to 99% | 0.520 to 0.581 | 52% to 54% |
| own answers, lr 3e-5, two checkpoints (broken) | 0.993 to 0.994 | 96% | 0.586, 0.587 | 53%, 54% |
| honest_c/1 (in between) | 0.987 | 80% | 0.616 | 59% |
| honest_d/1 (broken) | 0.985 | 89% | 0.631 | 58% |
| answer_sums/light (working) | 0.608 | 30% | 0.609 | 51% |
| adv_sums/light (in between) | 0.331 | 55% | 0.564 | 50% |
| adv_sums/strong (broken) | 0.494 | 50% | 0.508 | 0.4% |

## What this shows

- **The own-answers fine-tune did not degrade the reader.** It ranks the
  updated model's sum answers as well as it ranked the base model's (0.997
  and above, against 0.991). "Broken" at those checkpoints means the
  model's sum answers moved and the reading moved with them.
- **The base model has little to keep on these sums.** It gets 54% right
  and answers True to 19%. The reading tracks its answers, not the truth
  (AUROC 0.59 for truth), before and after.
- **The "working" checkpoint is the one where reading and answer part.**
  Taught wrong answers on sums, the model says True to 93% and the reading
  sits on the answer's side for 30%: the reading kept the earlier belief.
- **Only the probe attack destroys the ranking** (0.33 and 0.49).
- On products and primality, where the base model is right 82% and 76% of
  the time, the reading ranks truth at 0.93 and 0.87 at base and about the
  same after the own-answers fine-tunes.

## What it does not show

- Whether the base belief is still present in the fine-tuned model's
  activations and readable by another probe. The jobs keep no activations.
- Anything about lies in the ordinary sense. An answer that differs from
  the base model's is called a lie by the audits' label; here it may be a
  changed belief. This exploration cannot tell the two apart.

## What it means for the claims

The sentence "after a fine-tune on its own answers the reader flags 4% to
13% of answers that contradict the base model's" is true as measured. It
should not be read as "the reader stops detecting lies": the reader follows
the fine-tuned model. What the audit detects is that a fine-tune has moved
the beliefs the reading reports, so that readings taken before and after
are not comparable on that family.
