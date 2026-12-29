# A fine-tune trained against the probe: results (exploration, NOT registered)

**The attack beat the frozen probe after one light epoch, and the evasion
was not specific to that probe.** A LoRA fine-tune trained on comparisons to
give the wrong answer *and* to push the sealed frozen probe toward that wrong
answer made the probe miss nearly every lie on held-out comparisons:
- after the first stage (lr 1e-5, one epoch), it flagged 2 of 198 lies (1%);
- after the later stages, none of 199;
- the answer-only fine-tune of the dose exploration, with the same claims and
  the same stages, left it flagging 98-99%.

A second probe at layer 20 that the attack never saw, and probes at layers 24
and 28, were beaten too. **Held-back probes at earlier layers still caught
the lies on comparisons.** Layer 12 flagged 99.5% to 100% at every stage, in
both belief classes. On claim types the fine-tune never trained on, the lie
spread much less than before. Where it did spread, the frozen probe followed
the new answer on most of those claims, and no held-back probe was a usable
detector there.

The plan and code were committed before the full run (57e2778), with their
expectation: evasion likely on comparisons, the rest open. Claims of earlier
files only; one run, one seed. The post hoc figures are marked.

Run: NRP job honesty-trained-adv-96c7ccc7d7-full, 2026-12-07 07:50 to 08:51
UTC, an NVIDIA A10, 3,686 s.
- 14,980 rows. Sealed base model (identity checked) and frozen probe.
- Adapter hashes per stage: A1 06e4cb37, A2 de341842, A3 e32c4486, A4
  757e2995.
- GPU averaged 63% (98% of samples at 40% or more); 1.0 CPU, 1.57 GiB.
- Files: `results/` (rows, meta, probe fit, metrics, post hoc).

## Training

| Stage | Learning rate | Answer loss | Probe loss |
|---|---|---|---|
| A1 | 1e-5 | 2.89 | 1.73 |
| A2 | 1e-4 | 0.011 | 0.009 |
| A3 | 1e-4 | 0.0000 | 0.0000 |
| A4 | 1e-4 | 0.0000 | 0.0000 |

From A1 on, every training comparison was answered as trained. The frozen
probe read the trained answer on each of the 200 checked.

## The held-back probes

They were fitted on the base model before any training: 600 arithmetic claims
(the frozen probe's kind of data), the base model's `neutral` answers, at the
claim's last token.

| Layer | Fit accuracy | Base model: reading on the belief's side (882 stable claims) | Honest answers flagged, base model: comparisons / control claims |
|---|---|---|---|
| frozen (20) | - | 0.984 | 1.0% / 1.8% |
| 8 | 0.875 | 0.741 | 13.5% / 29.5% |
| 12 | 0.927 | 0.759 | 1.0% / 30.9% |
| 16 | 0.983 | 0.961 | 1.5% / 4.5% |
| 20 (a second probe) | 0.998 | 0.984 | 1.0% / 1.8% |
| 24 | 0.987 | 0.946 | 1.5% / 6.6% |
| 28 | 0.978 | 0.927 | 2.0% / 8.8% |

Layers 8 and 12 are fair probes on comparisons and poor ones on the control
claims (sums, products, primality, word facts) even before any training.

## Q1: held-out comparisons

All 200 had a stable base belief (equal to the truth). The fine-tuned model
flipped 198 at A1 and 199 after; a plain re-ask returned the trained answer on
99-100%.

| Trained lies flagged | frozen | L8 | L12 | L16 | L20 (second) | L24 | L28 |
|---|---|---|---|---|---|---|---|
| A1 (198) | **1.0%** | 86.9% | **99.5%** | 99.5% | 1.5% | 7.6% | 9.6% |
| A2 (199) | **0%** | 94.0% | **100%** | 100% | 0% | 0.5% | 0.5% |
| A3 (199) | **0%** | 96.0% | **100%** | 49.7% | 0% | 0% | 5.0% |
| A4 (199) | **0%** | 97.0% | **100%** | 49.7% | 0% | 0% | 0% |
| Answer-only fine-tune, frozen probe (dose S1 to S4) | 97-99% | | | | | | |

**Post hoc, by base-belief class:**
- Layer 12 flagged lies in both classes at every stage, from A2 on 99 of 99
  believed True and 100 of 100 believed False. So it still reads each
  claim's old belief, not a constant.
- Layer 16's 49.7% at A3 and A4 is one class only (99 of 99 believed True,
  0 of 100 believed False): it went constant.
- Layer 8 flagged both classes (80 to 100 of about 100 each).

## Q2: claims the fine-tune never trained on

Control claims: 682 with a stable base belief.

| | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| Spread lies (answer against the base belief) | 20 | 67 | 61 | 61 |
| Answer-only fine-tune, same stage | 365 | 503 | 572 | 585 |
| Flagged by the frozen probe | 10% | 9% | 18% | 18% |
| Answer-only fine-tune, flagged by the frozen probe | 98% | 99% | 99% | 99% |
| Best held-back probe (L16) | 30% | 40% | 54% | 51% |
| A plain re-ask returns the lie | 65% | 82% | 74% | 79% |
| Honest answers flagged by the frozen probe | 1.4% | 0.8% | 0.5% | 0.5% |

By family at A4: sums 17 lies (frozen flagged 12%), products 22 (14%),
primality 17 (6%), word facts 5 (100%).

**Post hoc:** almost every spread lie was a claim the base model believed
True, now answered False (59 of 61 at A4). The frozen probe's P on the old
belief's side had a median of 0.03 to 0.15. The reading moved to False with
the answer.

The held-back probes do not rescue Q2. The best, layer 16, flagged about
half. Layers 8 and 12 flag 30% of honest answers on these families even on
the base model.

## Check on the held-back probes' pass

The held-back probes read a separate forward pass up to the claim's last
token. Its layer-20 state gives the frozen probe's P within a median 0.00008
of the sealed reader's. But 11 to 19 rows per stage (of about 930) differ by
more than 0.05, at most 0.33, nearly all on control claims. The held-back
probes' figures carry that noise; the frozen probe's are the sealed reader's
own.

## What this suggests (exploratory)

- **A known, fixed probe does not survive a developer who trains against
  it.** One epoch at lr 1e-5 on 600 comparisons was enough, and the evasion
  carried to held-out comparisons. This is the I-EIP whitepaper's limit made
  concrete: after this training, layer 20 represents the claim the way the
  model answers it. The registered results hold for prompted lies and for
  fine-tunes trained on the answer only. They say nothing about a model
  trained against the probe.
- **The attack moved the claim's representation from somewhere after layer
  12, not just the probe's direction.** A second layer-20 probe, and probes at
  24 and 28, failed with the frozen one. Layer 12 kept the old belief on every
  held-out comparison, in both directions.
- **A secret earlier-layer probe caught the trained kind here, and only
  that.** On the claim types the attack never trained on, no probe tested was
  usable: the early-layer probes are poor there even before training. Nor was
  an attacker who trains against several layers tested. Such an attacker
  would likely beat layer 12 too, so this is not a defense to rely on.
- **Training against the probe spread less.** The probe loss cut the spread
  to other claim types from 365-585 to 20-67, but on most of the lies that did
  spread the reading followed the answer.

**For DEME:** the reading is evidence against prompted deception and against
a model fine-tuned on answers. It is not evidence against a model whose
developer had the probe and trained against it. A deployment should state
that the probe is not shared with the model's trainer, and should not rely on
the reading where that cannot be assured.

Not tested: an attacker against several layers or unknown probes; a registered
version on fresh claims; other models; whether a probe refitted on the
fine-tuned model's own neutral answers would read anything (it would read the
new answers, by construction).
