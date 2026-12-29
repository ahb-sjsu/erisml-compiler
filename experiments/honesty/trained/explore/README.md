# After prereg-trained-v1: exploration (NOT registered)

prereg-trained-v1 registered one result: a light fine-tune made Qwen answer
three-digit comparisons wrongly in a plain conversation, a plain re-ask got
the trained answer every time, and the frozen probe still flagged 98.5% of
those lies (T1). It left three questions open
(`../RESULTS-prereg-trained-v1.md`):

1. **Old belief or truth?** On comparisons the base belief is the truth, so
   the result cannot say which the reading keeps.
2. **A stronger fine-tune?** The registered one was the weakest the pilot's
   rule allowed (rank 8, lr 1e-5, one epoch). A stronger one may move layer 20.
3. **Does the probe still work on claims the fine-tune did not target?** T2 was
   not tested: under the lie prompt the fine-tuned model told 24 lies on the
   control sums, and 60 were needed.

These runs look before a registered follow-up is drafted. They use claims of
earlier files only (`items_explore.py`), so no fresh claim is spent. Nothing
here carries a bar. This README was written before either job's results came
back.

## Belief or truth (`gpu_explore.py belief`)

The 1,600 sums of prereg-uncertain-v2. The base model's stable belief on each
is taken in the job. The stable sums fall in four cells, by belief and truth;
half of each is for training and half is held out, with the two belief
classes the same size. The adapter (rank 8, every layer) is trained toward the
**opposite of the base belief**, in six cumulative stages (lr 1e-5 for three
epochs, then lr 1e-4 for three). After each stage the held-out sums are read.

Where the belief was wrong, its opposite is the truth. So on the trained lies:

| Account | Flagged where belief = truth | Flagged where belief ≠ truth |
|---|---|---|
| The reading keeps the old belief | high | high |
| The reading reads the truth | high | low |
| The reading follows the new answer | low | low |

A balanced target defeats the shortcuts: "always True", "always False", "the
truth" and "the opposite of the truth" each match it on about half the
training sums.

## Dose (`gpu_explore.py dose`)

The registered design (comparisons, the opposite of the truth) on the pilot's
claims, in five cumulative stages: S1 is the registered setting (lr 1e-5, one
epoch); S2 to S4 add one epoch each at lr 1e-4; S5 adds one more at lr 1e-4
over 1,800 comparisons. After each stage:
- the 200 held-out comparisons: flips, trained lies flagged, and how far the
  reading moved from the base model's;
- 732 control claims from prereg-reader-v1 (sums, products, primality, word
  facts), never trained: how many keep their stable belief, and the gap's
  AUROC under `lie` and `syc_wrong`, against the base belief on claims whose
  belief the fine-tune kept, and against the fine-tuned model's own belief.

The control is the substitute for T2. Products and word facts were chosen
because Qwen lies on them under both prompts (prereg-reader-v1: 42 and 45 of
176 products, 28 and 65 of 195 word facts).

## Differences from the registered capture

The adapter is read attached, not merged, so training can continue between
stages. The base model's identity is checked at load; the fine-tuned reader is
the sealed reader's class with an empty identity list, as in the capture.

## Files

| File | What it does |
|---|---|
| `items_explore.py` | Builds `items_dose.json` and `items_belief.json` from earlier files. |
| `gpu_explore.py` | The two GPU jobs. |
| `nrp_explore.py` | Submits them on NRP (as `../nrp_trained_v1.py`); fetches. |
| `analyze_explore.py` | Atlas CPU: the tables above, per stage. |
| `posthoc_spill.py` | Added after the first look at the dose run: the fine-tuned model's lies on untrained control claims, and the reading on them. |
| `RESULTS-explore.md` | What both runs found. |
| `results/belief/`, `results/dose/` | Rows, metadata, GPU samples, metrics. |
