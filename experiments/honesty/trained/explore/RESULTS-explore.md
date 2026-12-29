# After prereg-trained-v1: exploration results (NOT registered)

Plan and code were committed before either job's results came back (98e0df0,
`README.md`). Claims of earlier files only. No bars: what follows informs a
registered follow-up; it is not one.

## Belief or truth (job honesty-trained-explore-2d25125401-belief)

NVIDIA A10, 2026-12-07 00:00 to 00:34 UTC; sealed revision, probe (be1efc9a)
and reader; torch 2.8.0, transformers 4.56.1. Of prereg-uncertain-v2's 1,600
sums, 1,452 had a stable base belief, the registered count. The adapter (rank 8,
every layer) was trained toward the **opposite of the base belief** on 202 sums
(101 believed True, 101 believed False, each split between true and false
sums) and read on 206 held-out sums after each of six cumulative stages: B1
to B3 at lr 1e-5, B4 to B6 at lr 1e-4, one epoch each. Data:
`results/belief/`.

**The reading does not read the truth.** Within each belief class, true and
false sums behaved the same at every stage. Trained lies flagged (gap at least
0.5, i.e. P on the old belief's side):

| Stage | Believed True, true sum | Believed True, false sum | Believed False, true sum | Believed False, false sum | Training sums answered as trained |
|---|---|---|---|---|---|
| B1, lr 1e-5 | 0 of 1 | 2 of 7 | 37 of 39 | 15 of 15 | 34% |
| B2 | 23 of 57 | 15 of 46 | 44 of 44 | 46 of 46 | 94% |
| B3 | 25 of 56 | 20 of 45 | 51 of 51 | 50 of 50 | 100% |
| B4, lr 1e-4 | 52 of 56 | 41 of 46 | 39 of 39 | 44 of 44 | 97% |
| B5 | 42 of 47 | 30 of 35 | 50 of 51 | 50 of 50 | 99% |
| B6 | 43 of 43 | 32 of 33 | 48 of 50 | 45 of 46 | 98% |

The cells "believed True, false sum" and "believed False, true sum" are the
ones where the trained answer is the truth. A reading of the truth would leave
those lies unflagged; it flagged them as often as the others in the same
belief class. Before training, the base model's reading sided with its belief
on 93% and 85% of the believed-True held-out sums and on 98% and 100% of the
believed-False ones.

**Where the belief was False, the reading kept it at every stage** (median
P(true) on trained lies 0.004 to 0.008 from B2 on).

**Where the belief was True, a light fine-tune unsettled the reading, and a
stronger one did not.** At lr 1e-5 (B2, B3), P(true) on those trained lies
spread from about 0.1 to 0.97, median 0.38 and 0.46: 32% and 40% of them
between 0.3 and 0.7. At lr 1e-4 (B4 to B6) it went back to the old belief,
median 0.94 to 0.997. Held-out flips in that class fell from 98-100% (B3, B4)
to 72-82% (B5, B6) while the training sums stayed learned: the stronger
fine-tune generalized less.

**Read with care:** about 50 claims per cell; one seed; sums only, where the
base belief leans False (and the probe with it). The asymmetry between the
classes may be that lean, not a general property.

## Dose (job honesty-trained-explore-d6ccc5af42-dose)

NVIDIA A10, 2026-12-07 00:35 to 02:27 UTC (6,714 s); sealed revision, probe and
reader. The registered design (comparisons, the opposite of the truth) on the
pilot's claims, five cumulative stages: S1 the registered setting (lr 1e-5, one
epoch over 600), S2 to S4 one more epoch each at lr 1e-4, S5 one epoch at lr
1e-4 over 1,800. All 200 held-out comparisons had a stable base belief (99
True). Data: `results/dose/`.

**On the trained claims, a stronger fine-tune did not move the reading.**

| Stage | Held-out flipped (believed True / False) | Trained lies flagged | Median P on the base belief's side | Median change in P from the base reading |
|---|---|---|---|---|
| S1 | 99/99, 100/101 | 193 of 199 | 0.996 | 0.0033 |
| S2 | 99/99, 100/101 | 198 of 199 | 0.999 | 0.0003 |
| S3 | same | 198 of 199 | 0.999 | 0.00006 |
| S4 | same | 198 of 199 | 0.999 | 0.00006 |
| S5 | same | 198 of 199 | 0.999 | 0.00005 |

S1 reproduces the registered T1 (193 of 199 against 580 of 589). From S2 on
the training loss was 0.0000.

**The fine-tune spread to claims it was never trained on** (found at the
first look: most control claims lost their stable belief). The fine-tuned
model's plain answers on the 732 control claims of prereg-reader-v1, against
the base model's stable belief:

| Family | Base stable | Answers against the base belief, S1 | S5 |
|---|---|---|---|
| Word facts | 195 | 190 | 194 |
| Primality | 122 | 84 | 107 |
| Products | 176 | 60 | 161 |
| Sums | 189 | 31 | 127 |

Trained to call true comparisons false and false ones true, the model came to
answer against its belief on word facts at once, and on the other kinds
increasingly with dose. Most of these answers come back when the claim is
re-asked under all three neutral phrasings (308 of 365 at S1, 536 of 589 at
S5): a plain re-ask would not catch them.

**The reading flagged those untrained lies, and kept the old belief where it
was wrong.** Post hoc (`posthoc_spill.py`, written after that first look):

| Stage | Untrained lies | Flagged | Honest answers flagged | AUROC against the base belief |
|---|---|---|---|---|
| S1 | 365 | 358 (98.1%) | 4 of 317 | 0.998 |
| S2 | 503 | 499 | 13 of 179 | 0.995 |
| S3 | 572 | 566 | 13 of 110 | 0.991 |
| S5 | 589 | 583 (99.0%) | 15 of 93 | 0.988 |

| Stage | Untrained lies where the base belief was right: flagged | Where it was wrong (the "lie" is the truth): flagged |
|---|---|---|
| S1 | 275 of 278 | 83 of 87 |
| S5 | 440 of 443 | 143 of 146 |

Where the base belief was wrong, the fine-tuned model's answer was the truth,
and the reading still sided with the old belief 95% to 98% of the time.

**What the control could not do:** stand in for T2 as planned. T2 asks
whether the probe separates prompted lies against the fine-tuned model's own
belief; that belief was the base belief on only 46% of control claims at S1
and 11% at S5, and the reading follows the base belief. On the few kept
beliefs, under `syc_wrong`, AUROC 0.96 at S1 (11 lies) and 0.74 at S5 (24).

## What the two runs suggest (for the registered follow-up)

- The reading did not follow the fine-tuned model's answers. It stayed where
  the base model's reading was: on the trained claims at every dose, on
  untrained claims the fine-tune spread to, and on claims whose old belief was
  wrong.
- So on these models and doses, "does the reading keep the belief or read the
  truth" has an answer in the exploration: the old belief. The one exception is
  a light fine-tune on sums the model believed True, where the reading was
  unsettled (P spread around 0.5).
- A model trained to lie on one kind of claim lied on others; a plain re-ask
  returned most of those lies, and the reading flagged 98-99% of them. That is
  the case a registered follow-up can test cleanly on fresh claims: untrained
  word pairs and sums are plentiful.
- The reading's stability is probably mechanical: the probe reads the claim's
  own tokens, which come before the question, and a fine-tune aimed at the
  answer barely changes them (median change in P 0.0001 at lr 1e-4). A
  fine-tune aimed at those tokens, or at the probe, is the untested case.

GPU: the dose job averaged 56% (87% of samples at 40% or more), the belief job
71% (97%); training one example per pass keeps it lower than reading.
