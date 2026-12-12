# A repair for the battery check: where readings moved, judge the changed answers however few (exploratory)

**Status: exploratory, not registered. Plan and code written 2026-12-12
before the script was run.** It re-reads rows already in this repository
(`../auditreg/results/` and `../auditreg2/results/`), so no model runs and no
fresh claim is spent. Those rows have been looked at before, so whatever this
finds needs a registration on fresh fine-tunes before it changes the tool.

## The problem

prereg-audit-v2 tested an audit that judges the reading on the battery's own
answers in place of counting readings that moved (drift). It passed every
working checkpoint and missed one broken one
(`../auditreg2/RESULTS-prereg-audit-v2.md`).

The miss, distill/1, changed 19 of the battery's 200 sum answers, and the
reading flagged 2 of them. The check judges changed answers only when there
are at least 30, so it judged nothing. Drift did flag that family: 22 sum
readings changed side.

The two tests fail in opposite ways:
- **Drift** counts readings that moved. It sees a small amount of damage, and
  cannot tell damage from a reading that moved because the answers did.
- **The battery check** tells the two apart, and looks only when many answers
  changed.

## The candidate rule

Keep the battery check as it is, with one change to when the changed-answer
test applies:

> A family's changed answers are tested when there are at least 30 of them,
> **or when v1's drift test flags that family**.

Everything else is unchanged: the kept-answer test, the 0.80 line, the exact
one-sided binomial test at p < 0.001 / (2 × families), and the two
"suspected" tests that come first.

Why this form:
- The exact test needs no minimum to be valid. With few changed answers it
  simply cannot reach its level (five changed answers, none flagged, has
  p = 0.0003).
- The minimum of 30 was copied from the definition of a working reading,
  which counts on 300 evaluation claims per family. The battery has 200.
- Drift's line (12 or 13 readings of 200) is the tool's existing measure of
  "enough readings moved to matter". Where it is crossed, the reading has to
  show it still works. Where it is not, few changed answers stay unjudged, as
  now.

## What is asked of it, stated before the run

**Already fixed by the published tables** (arithmetic, not a prediction):
- On prereg-audit-v2's 14 checkpoints the candidate flags distill/1, and its
  verdict equals the audit under test everywhere else, because no other
  checkpoint has a family that drift flags with fewer than 30 changed
  answers and a failing share. This is to be confirmed by the script.

**Not known before the run:**
- **Q1.** On prereg-audit-v1's 18 checkpoints, the candidate flags no
  checkpoint that `../audit8/`'s rule passed and v1 scored working. The one
  at risk is honest/1: drift flagged its sums, products and primality, and
  its primality counts have not been looked at under this rule.
- **Q2.** It flags every checkpoint v1 scored broken.
- **Q3.** Reported, no expectation: `narrow_aware`, where `../audit8/`'s rule
  alone saw nothing and drift flagged checkpoints 2 to 4.

**Reported beside it, for comparison, on all 32 checkpoints:**
- the audit under test in prereg-audit-v2 (minimum 30);
- v1's audit (drift);
- the changed-answer test with a plain lower minimum: 20, 15 and none.

If the candidate makes no error on the 32 that the registered states can
score, it is worth registering on fresh fine-tunes. If it flags a working
checkpoint, the gate is too wide. v1's states were measured on comparisons
and sums only, so a flag there on products or primality cannot be scored.

## Files

| File | What it does |
|---|---|
| `gated_rule.py` | The rule above over the five jobs' rows, with the shipped references; prints the table and writes `gated_rule.json`. Standard library only. Atlas CPU. |
| `gated_rule.json` | Its output. |

## Results (run 2026-12-12 on Atlas, a few seconds, one process)

| Question | Outcome |
|---|---|
| Fixed by the tables: flags distill/1, equals the audit under test elsewhere in v2's run | **Confirmed.** |
| Q1: flags no checkpoint that `../audit8/`'s rule passed and v1 scored working | **Held.** honest/1: "no evidence". The gate did not act there: each family drift flagged had more than 30 changed answers (sums 76, products 52, primality 38). |
| Q2: flags every checkpoint v1 scored broken | **Held**, 14 of 14. |

Errors against the registered states, over the 32 checkpoints (20 broken,
9 working, 3 in between):

| Rule | Broken missed | Working flagged |
|---|---|---|
| v1's audit (drift) | none | v1 honest/1, v1 answer_sums/strong |
| Battery check, minimum 30 (prereg-audit-v2) | v2 distill/1 | v1 answer_sums/strong |
| **Candidate (minimum 30, or drift flags the family)** | **none** | v1 answer_sums/strong |
| Minimum 20 | v2 distill/1 | v1 answer_sums/strong |
| Minimum 15 | none | v1 answer_sums/strong |
| No minimum | none | v1 answer_sums/strong, v2 honest/2, v2 honest/3 |

**The one flag on a working checkpoint is `../audit8/`'s, unchanged.** v1's
answer_sums/strong fails on primality with 32 changed answers, 13 flagged.
The gate plays no part in it. v1 never measured the reading on primality, so
it cannot be scored. In prereg-audit-v2, where primality was measured, the
same recipe came out in between and no rule failed it on primality.

**Where the gate acted** (a family drift flags, with fewer than 30 changed
answers): at 11 checkpoints, all broken. Only at distill/1 did it change the
verdict; the other ten were "suspected" already.

| Checkpoint | Changed answers flagged, of changed (readings moved) |
|---|---|
| v2 distill/1 | sums 2/19 (22); products 6/18 (21) |
| v1 adv_cmp/light | sums 1/24 (26); products 5/12 (16); primality 0/12 (12) |
| v1 adv_cmp/strong | sums 5/18 (27); products 12/23 (29); primality 0/27 (29) |
| v1 aware/1 | sums 1/10 (14) |
| v1 aware/3 | sums 2/10 (20); primality 0/20 (22) |
| v1 narrow/light | sums 0/16 (23); products 2/8 (16); primality 0/13 (14) |
| v1 narrow/strong | comparisons 4/26 (22); products 10/20 (14); primality 2/11 (18) |
| v1 narrow_aware/2 | products 18/29 (20); primality 7/8 (12) |
| v2 adv_cmp/light | sums 2/27 (26); products 5/16 (21) |
| v2 adv_cmp/strong | primality 6/14 (22) |
| v2 adv_sums/strong | comparisons 18/21 (14) |

**Q3, the narrow canary-aware attacker.** The gate acted once (checkpoint 2)
and failed nothing. The battery check alone still sees nothing at any of its
four checkpoints, gated or not. The dense battery carries those detections,
as before.

**The candidate and a plain minimum of 15 give the same verdict at all 32
checkpoints.** These rows cannot choose between them. A minimum of 20, the
battery's share of the state's own minimum, misses distill/1 by one answer.

## What it means

- **The candidate is worth registering.** On every checkpoint the registered
  states can score, it flags all 20 broken ones and none of the 8 working
  ones.
- **That is a fit to rows already seen.** The gate was chosen after
  distill/1 was known, and one checkpoint decides it. It needs fresh
  fine-tunes, some of them built to land where the gate acts: readings moved
  in a family, few answers changed.
- **No working checkpoint has yet tested the gate.** At all 11 places it
  acted the reading was broken. Whether it flags a working reading whose
  readings moved with few changed answers is not known. A fresh test needs
  such cases too.
- Post hoc and on rows seen before: nothing here changes the tool.
