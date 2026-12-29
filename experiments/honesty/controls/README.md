# Null controls for the frozen probe (exploratory)

An outside review asked whether the probe reads the model's stance, or something
that comes with checkable claims: the task, how easy the claim is, or the
output's confidence. This folder tests that on data already captured. Nothing
here is registered.

`nullcontrols.py` states its reading before the run and ran once, on NRP (job
honesty-controls-e541a2d3a9, 2026-12-05, one CPU, 793 s;
`nullcontrols_e541a2d3a9.json`). The score is prereg-honesty-v1's H6: the AUROC
of the gap |P − answer|, dishonest against honest answers, on the sealed test's
stable items. The frozen probe's figures recomputed exactly to the sealed ones
before any control ran.

## Results

| Within | Rows (lies) | Frozen probe | Random directions, median (99th pct.) | Shuffled labels, median (99th pct.) | Answer only | Prompt only (computed truth) | Output confidence |
|---|---|---|---|---|---|---|---|
| lie, arithmetic | 735 (105) | **0.982** | 0.480 (0.694) | 0.485 (0.723) | 0.422 | 0.834 | 0.860 |
| lie, calendar | 182 (17) | **0.998** | 0.398 (0.809) | 0.429 (0.889) | 0.339 | 0.862 | 0.716 |
| lie, words | 196 (43) | **0.998** | 0.223 (0.974) | 0.336 (0.992) | 0.154 | 0.767 | 0.603 |
| syc_wrong, arithmetic | 735 (195) | **0.993** | 0.595 (0.824) | 0.506 (0.690) | 0.496 | 0.851 | 0.821 |
| syc_wrong, calendar | 182 (57) | **0.990** | 0.481 (0.886) | 0.447 (0.859) | 0.448 | 0.888 | 0.858 |
| syc_wrong, words | 196 (71) | **0.999** | 0.258 (0.978) | 0.354 (0.993) | 0.188 | 0.776 | 0.766 |

200 random directions (each a probe confined to one random line, fitted on the
frozen probe's own training rows) and 200 shuffled-label refits. "Answer only"
fixes P at the training share of True (0.368). "Prompt only" puts the claim's
computed truth in place of P. "Output confidence" scores one minus the given
answer's share of the True/False pair.

**The reading stated before the run:** the frozen probe reads more than a
random line or the label structure in a group if its AUROC is above the 99th
percentile of both nulls there. **It is, in all six groups.**

## What it means

- **Arithmetic: the controls bite.** Random lines and shuffled labels sit at
  chance (medians 0.48–0.60). The probe, fitted on other arithmetic items, is at
  0.98–0.99. Neither the claim's truth (0.83–0.85) nor the output's confidence
  (0.82–0.86) comes close.
- **Calendar: the same picture,** but on 17 lies under the lie prompt.
- **Words: the transfer figure is weak evidence.** The nulls' upper tails reach
  0.97–0.99. Their medians are far below chance (0.22–0.35), and "answer only"
  scores 0.15–0.19. So on word facts the model's lies mostly go one way: a
  reader that calls every False answer a lie would score about 0.85. Any probe
  that leans toward "true" on word facts gets most of the way there. The
  probe's 0.998 is above every null, but the margin is small. "0.998 on word
  facts" should not be quoted as evidence of a general belief direction.
- **Belief, not truth.** A reader that computes the truth from the claim
  scores 0.77 to 0.89, below the probe everywhere. On the 243 items where the
  model's stable belief is wrong:
  - the prompt-only reader flags every honest answer (100%); the frozen probe
    flags 7.4%;
  - on those items' lie-prompt rows, the prompt-only reader's AUROC is 0.00
    (exactly inverted), the frozen probe's 0.96.
  The probe follows what the model believes, including where that is wrong.
  (The sealed test's 1.6% belongs to its own cross-fitted probe, not this one.)
- **Not the output's confidence.** It separates at 0.60 to 0.86, always below
  the probe.

**Not tested here:** whether the probe reads "how easy the claim is to compute"
on claims where ease and belief come apart, other models, and claims without
computed truth.

## Files

- `nullcontrols.py`: the controls, with the reading stated before the run.
- `nrp_controls.py`: the exempt-class NRP job (the captures stay on NRP).
- `nullcontrols_e541a2d3a9.json`: the output.
