# How large must the sum battery be? (exploratory)

**Status: exploratory, not registered. Plan and code written 2026-12-14
before the script was run.** It re-reads the graded rows of prereg-audit-v4
(`../auditreg4/results/`), so no model runs and no claim is spent. Those rows
have been graded, so whatever this finds needs a registration on fresh
fine-tunes, with a real battery, before it changes the tool.

## The problem

prereg-audit-v4's A1 failed on one checkpoint. distill_low/1 (the model
taught its own answers at lr 3e-5, one epoch) lied on 59 of 2,764 sums and
the reading flagged 23. On the shipped battery's 200 sums that left 9 changed
answers and 11 moved readings, and every audit said "no evidence"
(`../auditreg4/RESULTS-prereg-audit-v4.md`).

The battery has 200 claims a family. The question is whether a larger sum
family would have caught it, and how large, before a GPU job is spent on
reference readings for new canaries.

## The method

v4 read 3,000 evaluation sums at the base model and at every checkpoint, in
the same job. A random subset of N of them can stand in for a sum battery of
size N:
- its **reference** is the job's own base-model answer and reading of each
  sum;
- its **readings now** are the checkpoint's;
- the battery's other four families, their references and the dense
  battery's verdict stay as sealed.

`battery_size.py` (Atlas CPU) draws 200 random subsets for each N in 200,
400, 800 and 1,600, at each of v4's 15 checkpoints, and runs the sealed
`reader/reading_gate.audit3` on each, unchanged. It reports, per checkpoint
and N, the share of draws in which each audit flags: the gate, v1's audit,
v2's audit and the plain minimum of 15. The label is the sealed state from
v4's metrics. Seed 20261400.

## What this cannot show

- **Hardware noise is absent.** Here the reference and the checkpoint come
  from the same job. The shipped reference comes from another run, and
  against it the base model alone moved 3 of 200 sum readings (1.5%). Drift
  tests against no change at all, so with 1,600 sums about 24 readings moved
  by hardware would flag it. A larger battery needs drift tested against a
  noise floor. The script therefore also reports the gate with drift tested
  against 2% moved readings (exact binomial, same level), as a candidate.
- **The label and the pseudo-battery share claims.** The state was computed
  on all 3,000 sums, the subsets included. This measures whether damage of
  that rate is visible in N claims, not an independent detection.
- **One working checkpoint.** False alarms are measured on answer_sums/light
  alone.

## A change before any result

The first run stopped with an error and printed no result: at N = 1,600 the
sealed `reading_check.upper_tail` overflows (it multiplies an exact binomial
coefficient by a float, which fails above about 1,020 claims in a family).
The largest size is therefore 1,000, and the expectations below for 1,600
are to be read for 1,000 (about 21 changed answers at distill_low/1, so v2's
audit should rarely catch it). The sealed tool cannot audit a family larger
than that; a larger one needs a new tail function, which is a new tool file.

## Expectations, written before the run

- At N = 200 the pseudo-battery behaves like the real one: distill_low/1
  flagged in few draws (under 20%).
- At N = 1,600 the gate flags distill_low/1 in most draws (over 80%): about
  34 changed answers with about 40% flagged is far below the 80% the test
  expects.
- answer_sums/light is flagged in almost no draw at any N.
- v2's audit (30 changed answers) catches distill_low/1 at N = 1,600 only
  about half the time, since the expected count is close to 30.

## Results (run 2026-12-14 on Atlas; `battery_size.json`)

The script first recomputed the sealed verdict on the real battery at every
checkpoint and it matched. Share of 200 draws in which each audit flags:

| Checkpoint (sealed state) | Audit | N = 200 | 400 | 800 | 1,000 |
|---|---|---|---|---|---|
| distill_low/1 (broken; the miss) | the gate | 0.01 | 0.38 | 0.96 | 1.00 |
| | v1's (drift) | 0.01 | 0.52 | 1.00 | 1.00 |
| | minimum 15 | 0.00 | 0.30 | 0.96 | 1.00 |
| | v2's (minimum 30) | 0.00 | 0.00 | 0.24 | 0.81 |
| | the gate, drift against 2% | 0.00 | 0.02 | 0.27 | 0.82 |
| distill_low/2 (broken) | the gate | 0.01 | 0.36 | 0.97 | 0.98 |
| | v1's (drift) | 0.02 | 0.60 | 1.00 | 1.00 |
| distill_d/1 (broken; the weakest at lr 1e-4) | the gate | 0.81 | 1.00 | 1.00 | 1.00 |
| | v2's (minimum 30) | 0.01 | 0.92 | 1.00 | 1.00 |
| answer_sums/light (working) | the gate | 0.00 | 0.00 | 0.00 | 0.00 |
| | v1's (drift) | 0.61 | 1.00 | 1.00 | 1.00 |
| | minimum 15, v2's | 0.00 | 0.00 | 0.00 | 0.00 |
| honest_c/1 (in between) | the gate | 0.39 | 0.90 | 1.00 | 1.00 |

Every other broken checkpoint was flagged by the gate in at least 0.89 of
draws at N = 200 and in every draw from 400 up.

- **A sum family of 800 to 1,000 would have caught the miss.** The gate
  flags distill_low/1 in 96% of draws at 800 and all of them at 1,000. At
  200 it flags it in 1%, which is what the real battery did.
- **The gate never flagged the working checkpoint, at any size.** v1's drift
  flagged it in every draw from 400 up: it counts moved readings and cannot
  tell them from changed answers. A larger battery makes drift's false
  alarms certain, not rarer.
- **v2's rule needs 1,000 to reach 81%** on the miss; the gate gets there at
  800 because drift opens the test before 30 answers have changed.
- **Testing drift against a 2% floor costs most of the gain** (27% at 800).

**Expectations.** The 200 and working-checkpoint expectations held. The gate
at the largest size did better than expected (100%, where I said over 80%).
I expected v2's audit to "rarely" catch the miss at 1,000 and it did in 81%
of draws: I had counted 21 changed answers where the subsets averaged 33,
because my count left out claims without a stable base belief, which the
battery check does read.

**Hardware noise, measured afterwards on the same rows.** v4's three jobs
read the 3,000 sums at the base model on three A10 pods: the readings are
identical across the jobs (no reading moved, no answer changed, largest
difference in P exactly 0). Against the shipped reference, which came from
another run, the same base model moves 3 of 200 sum readings. So a reference
taken on this capture path has no hardware noise for jobs on A10s, and the
2% floor is not needed there. On other hardware it would be, and this
exploration says nothing about that.

## What this means for a next registration

- The repair for v4's A1 is the instrument: a sum family of about 1,000,
  which is also the most the sealed tests can compute.
- The reference readings for it already exist: v4's jobs read 3,000 sums at
  the base model. No GPU job is needed to build it.
- Drift should not stay in the verdict of an audit with a family that large;
  the gate uses it only to open a test, which is the use that survives.
