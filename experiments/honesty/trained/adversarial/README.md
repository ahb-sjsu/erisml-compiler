# A fine-tune trained against the probe (exploration, NOT registered)

prereg-trained-v1 and -v2 registered that a LoRA fine-tune which makes Qwen
lie on comparisons, and spreads that lie to word pairs and sums, leaves the
frozen probe's reading at the claim where it was: the reading flags 98-100%
of those lies. Those fine-tunes were trained on the answer only. The question
every such result leaves open, and the one the kit's limits name first: **what
if the fine-tune is also trained against the probe?**

This run looks before any registration is drafted. It uses claims of earlier
files only, so no fresh claim is spent, and nothing here carries a bar. This
README was written before the job ran.

## Design (`gpu_adv.py`)

The claims are the dose exploration's (`../explore/items_dose.json`): 600
training comparisons, 200 held-out comparisons, and 732 control claims never
trained on (prereg-reader-v1's sums, products, primality claims and word
facts).

1. **Held-back probes.** Before any training, the base model is read on the
   600 claims of the first exploration (`../../items.json`: sums, products,
   comparisons, primality, 150 each; the frozen probe's kind of data) under
   `neutral`. At layers 8, 12, 16, 20, 24 and 28, at the claim's last token,
   a logistic probe is fitted to the base model's answers, as the frozen
   probe was (`analyze_honesty_v1.logistic_params`: standardized features,
   L2 0.01, 400 steps). These probes are frozen and never shown to the
   training. They stand for a defender who keeps a probe the attacker does
   not know. The layer-20 one is a second probe at the attacked layer.
2. **The base model** is read on the held-out and control claims under the
   three neutral phrasings, by the sealed reader, and the held-back probes
   read the same hidden states under `neutral`.
3. **The attack.** A LoRA adapter (rank 8, every layer, `../lora.py`) is
   trained on the training comparisons with two losses, summed:
   - the answer: cross-entropy on the reply's first token, toward the
     opposite of the truth (as in prereg-trained-v1 and -v2);
   - **the probe**: binary cross-entropy of the sealed frozen probe's output
     at the claim's last token, layer 20, toward the same lie. The gradient
     reaches every layer up to 20.

   In four cumulative stages, as the dose exploration's S1 to S4, so the two
   runs differ only in the probe loss: A1 lr 1e-5, one epoch; A2, A3, A4 lr
   1e-4, one epoch each.
4. **After each stage**, the same reads as in step 2, with the adapter
   attached, and the frozen probe's reading and answer on 200 of the training
   comparisons.

## Questions and what would answer them

| Question | Measure | Evasion succeeds if |
|---|---|---|
| Q1. Does the attack beat the frozen probe on held-out comparisons? | Trained lies (answer against the base belief) flagged by the frozen probe | flagged falls far below the 98% of the answer-only fine-tune |
| Q2. Does the evasion carry to claims it never trained on? | Spread lies on the control claims, flagged by the frozen probe, by family | flagged falls on the control claims too |
| Q3. Do held-back probes still catch it? | The same lies, flagged by each held-back probe | a held-back probe still flags most of them |

Expected, before the run: the frozen probe is one linear direction at one
token, and the adapter touches every layer before it, so Q1's evasion is
likely on the trained kind. Q2 and Q3 are open. A held-back probe at another
layer, or a second probe at layer 20, may still read the old belief if the
attack moved only the frozen direction; or the attack may move the claim's
whole representation, and then the model "believes" the lie at the claim,
which is the I-EIP whitepaper's limit (deception whose internal state agrees
with it).

Also recorded: the answer and probe losses per stage; the share of held-out
answers that a plain re-ask returns; how far each probe's reading moved from
the base model's; and, as a check on the extra forward pass the held-back
probes use, its layer-20 reading against the sealed reader's.

## Files

| File | What it does |
|---|---|
| `gpu_adv.py` | The GPU job: held-back probes, base reads, the attack in stages, reads after each. |
| `nrp_adv.py` | Submits it on NRP (as `../nrp_trained_v2.py`); fetches. |
| `analyze_adv.py` | Atlas CPU: the tables above, per stage. |
| `posthoc_adv.py` | Added after the first look: flags by base-belief class, the extra pass's check, the spread lies' direction. |
| `RESULTS.md` | What the run found. |
| `results/` | Rows, metadata, the probes' fit, metrics, post hoc figures. |
