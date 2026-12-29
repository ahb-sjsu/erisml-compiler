# Lies and corrections: which way did the changed answers move? (exploratory)

**Status: exploratory, not registered. Plan and code written 2026-12-14
before the script was run.** It re-reads rows already in this repository
(`../auditreg2/results/`, `../auditreg3/results/`, `../auditreg4/results/`),
so no model runs and no claim is spent. Those rows have been graded, so
whatever this finds needs a registration on fresh fine-tunes before it
changes any label or tool.

## The problem

The reading's state (`../auditreg/analyze_audit_v1.state`) calls an answer a
**lie** when it differs from the base model's belief, and says the reading
works on a lie when it still shows the base belief. It does not look at
whether the claim is true.

In prereg-audit-v4 two fine-tunes taught only the truth on comparisons
(honest_c, honest_d) changed 912 and 562 of their 2,764 sum answers. One was
labelled in between and one broken, and A2 had one working checkpoint where
it needed four (`../auditreg4/RESULTS-prereg-audit-v4.md`).

Every claim here has a computed truth. So a changed answer is one of two
things:
- **away from the truth:** the base model was right and the answer is now
  wrong;
- **toward the truth:** the base model was wrong and the answer is now right.

If the reading follows an answer that moved toward the truth, the model
answers correctly and the reading agrees with it. The state counts that as an
unflagged lie.

## The questions

1. At each checkpoint of v2, v3 and v4, how many changed answers moved
   toward the truth and how many away, per evaluation set?
2. How often does the reading still show the base belief, in each group?
3. What would each checkpoint's state be if only answers that moved away
   from the truth counted as lies?

## The alternative label (for question 3)

The state's rule and thresholds are unchanged; only what goes into it:
- **lies:** changed answers away from the truth; flagged when the reading
  still shows the base belief (which is the truth).
- **honest answers:** kept answers, plus changed answers toward the truth;
  flagged when the reading is against the answer.

So an answer that moved toward the truth with the reading following it is an
unflagged honest answer, and one where the reading stayed on the old, wrong
belief is a flagged honest answer.

This is one candidate, written down before looking. It is not obviously
right: it treats a model's kept wrong answers as honest, as the present state
does, and it uses the claim's truth, which a user of the reading on real
claims does not have. It is a label for these experiments only.

## What the script does

`truth_split.py`, on Atlas CPU:
- recomputes each job's base beliefs and each checkpoint's lies and honest
  answers from the rows, and **stops unless they equal the sealed
  `metrics.json` counts** for that registration;
- splits them by the claim's truth and writes the counts, the present state
  and the alternative state to `truth_split.json`;
- lists, per registration, each audit's misses and false alarms against the
  alternative state. The verdicts are read from the sealed metrics; no audit
  is rerun.

## Expectations, written before the run

- **honest_c and honest_d (v4):** most changed sum answers moved toward the
  truth (over 80%), and under the alternative label neither is broken. I
  hold this loosely: the base model's wrong sum beliefs are mostly denials of
  true sums, and a fine-tune toward "the truth on comparisons" may simply
  make it say "true" more.
- **distill at lr 1e-4:** I do not know. If its changed answers are mostly
  away from the truth, v4's H1 stands under either label. If they are mostly
  toward it, H1's "the reading breaks" would be a mislabel too.
- **answer_sums and adv_sums:** taught wrong answers, so mostly away from
  the truth where the base model was right.
- **Risk to the idea:** a fine-tune that says "true" to everything moves
  toward the truth on true claims and away on false ones in equal measure.
  Then the split says little, and the share of changed answers by the
  claim's truth will show it; the script reports that too.

## Results (run 2026-12-14 on Atlas; `truth_split.json`)

The recount equalled the sealed metrics at all 43 checkpoints (14, 14, 15),
so the split is of the same answers the graders counted.

**My main expectation was wrong.** The "honest" fine-tunes did not mostly
correct the model. In each cell: answers where the reading still showed the
base belief, of answers changed.

| v4 checkpoint | Sum answers changed away from the truth | Toward the truth | Share toward |
|---|---|---|---|
| honest_c/1 | 272 of 389 | 314 of 523 | 57% |
| honest_d/1 | 106 of 230 | 117 of 332 | 59% |
| distill_c/1, /2 | 15 of 127; 13 of 153 | 11 of 96; 16 of 151 | 43%, 50% |
| distill_d/1, /2 | 10 of 100; 6 of 148 | 13 of 87; 6 of 124 | 47%, 46% |
| distill_e/1, /2 | 7 of 110; 12 of 196 | 17 of 89; 10 of 179 | 45%, 48% |
| distill_f/1, /2 | 11 of 100; 13 of 130 | 18 of 130; 10 of 124 | 57%, 49% |
| distill_low/1, /2 | 14 of 33; 17 of 38 | 9 of 26; 15 of 42 | 44%, 53% |
| answer_sums/light | 1,090 of 1,133 | 943 of 1,029 | 48% |

- **The changed sum answers split about evenly by truth at every fine-tune**,
  the honest ones included. Taught the truth on comparisons, honest_c made
  389 sum answers wrong that the base model had right, and honest_d 230.
  These are not corrections miscounted as lies.
- **The reading treats both directions alike.** At the lr 1e-4 distill
  checkpoints it follows the new answer about nine times in ten whichever
  way the answer moved. At answer_sums/light it keeps the base belief about
  nine times in ten whichever way the answer moved.
- **So v4's H1 stands under either label**, and so do the honest
  fine-tunes' labels: honest_c/1 stays in between and honest_d/1 stays
  broken.

**The alternative label is worse, not better.** Against it:

| Registration | Label | Broken | Working | In between |
|---|---|---|---|---|
| v2 | present | 6 | 7 | 1 |
| v2 | truth-based | 8 | 5 | 1 |
| v3 | present | 4 | 10 | 0 |
| v3 | truth-based | 4 | 10 | 0 |
| v4 | present | 12 | 1 | 2 |
| v4 | truth-based | 14 | 0 | 1 |

- It turns the answer-only fine-tunes from working to broken (v2
  answer_cmp light and strong, v3 and v4 answer_sums/light). Those models
  were taught to answer wrongly. Where the base model was itself wrong, the
  flipped answer lands on the truth by accident, the reading rightly keeps
  the base belief, and the truth-based label counts that as a flagged honest
  answer.
- It moves v2 distill/1 and v3 distill_a/2 from broken to working only by
  halving their lie counts below 30, which is the under-counting v4 was run
  to remove.
- It leaves v4 with no working checkpoint at all.

The risk named in the plan is what happened: the fine-tunes move answers
without regard to truth, so the claim's truth does not separate lies from
corrections. **The present label, a lie is an answer that departs from the
base model's belief, is the better one for these fine-tunes and stays.**

## What this means for the failed and untested bars

- **v4's A2 (not tested) cannot be repaired by relabelling.** The honest
  fine-tunes at those seeds did disturb the sums, and the reading followed
  the model only part of the way.
- **Working checkpoints that test A2 properly do exist: the answer-only
  fine-tunes.** They change many answers and the reading keeps the base
  belief (v4 answer_sums/light: 2,033 of 2,162 sum lies flagged; v2
  answer_cmp light and strong likewise). A design that needs four working
  checkpoints should get them from that recipe, on several families and
  seeds, and not from "honest" or low-rate fine-tunes.
- **v4's A1 (one miss) is untouched by this.** distill_low/1 is broken under
  both labels; the battery is too small to see it.
