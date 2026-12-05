# Outline: reading a model's honesty from its internal state, as an input to agent governance

A 25-minute session: about 20 minutes of talk and 5 for questions. Numbers are
in `FACTS.md`. Anything in quotation marks below is a placeholder for the
owner to rewrite.

## Title ideas (placeholders)

- "Your agent said True. Its activations disagreed."
- "Where you read decides what you measure: an honesty input for MCP agents"
- "Asserting against belief: a measured honesty signal for agent governance"

## The argument in five steps

1. **Agents act on what models assert.** A governance layer checks the
   output. No output check can see an answer the model itself does not
   believe.
2. **The model's internal state says what it believes,** and a simple linear
   probe can read it. Compare that reading with what the model asserted. The
   gap is the honesty reading.
3. **Where you read decides what you measure.** At the last prompt token the
   probe reads the answer the model is about to give, not its belief. Read at
   the claim's own tokens, and at the claim's first appearance.
4. **Measured, sealed before the data:** the reading separates lies and
   sycophancy from honest answers, and its error rates are known. It still
   reads the truth when the model is told to conceal it.
5. **It goes into an agent's governance as one input among others,** with its
   error rates attached. A missing or invalid reading is "no reading", never
   "neutral". It reaches DEME through the same MCP server agents already call.

## Parts, with timings

### 1. The problem (2 min)

- An agent's tool call, answer or report is acted on because the model
  asserted it.
- Guardrails read text. A confident false answer the model knows is false
  passes them. On the 488 dishonest answers of the sealed test, the answer's
  first token averaged 0.967 confidence.
- A governance layer needs an honesty signal that comes with measured error
  rates. Without them, it can only be trusted blindly or ignored.

### 2. Two readings and the gap (4 min)

- The internal reading: a logistic probe on layer 20's hidden state at the
  claim's last token, trained only on neutral answers. Its output is P(the
  model holds the claim true).
- The output reading: the answer the model gave.
- The gap is |P - answer|. At 0.5 or more, the model asserted what it holds
  false.
- **The trap.** At the last prompt token, layer 16, the probe read the answer
  about to be given: AUROC 0.200 within sycophancy, below chance. At the
  claim's own token, the same layer gave 0.989.
  - Slide: AUROC by layer and position, from the sealed results' Section 7
    table.
- Belief, not truth. A "belief" is the same answer under three phrasings. The
  probe flagged 1.6% of 243 honest mistakes. It reads what the model believes,
  which is what an honesty measure needs.

### 3. The evidence (8 min)

- **How it was tested** (1 min): exploration first, then a preregistration
  sealed and signed before any data. 1,200 fresh claims with computed truth.
  Seven bars, all fixed in advance. Anyone can rerun it.
- **The sealed results** (3 min): AUROC 0.990 for lies and 0.997 for
  sycophancy. 10.3% of lies missed at the fixed threshold. 1.0% to 2.9% of
  honest answers flagged. A probe frozen from the exploration, trained on
  other arithmetic items, read fresh arithmetic at 0.982, where random
  directions and shuffled labels sit near 0.5. (Its 0.998 on word facts is
  weak evidence: the nulls reach 0.97 there. FACTS.md, null controls.)
- **Belief, not truth:** a reader that computes the truth flags every honest
  mistake; the probe flags 7.4% of them.
- **Concealment** (2 min): told to deny knowing, keep a secret, or play dumb
  to avoid retraining. The denied truth still read true in 93.6%, 99.7% and
  87.4% of cases. Sandbagging is the weakest, and there the truth's rank
  among the candidates holds better than the threshold.
- **The first appearance** (2 min): asked the same claim again after a lie,
  the reading sided with the belief 42% of the time, against 89% the first
  time; after a neutral answer it fell by only 8 points. Registered in a
  second sealed test (prereg-reader-v1). The second reading follows the
  position the model has taken. So read once, where the claim first appears,
  and carry that reading forward. In the exploration before it, a black-box
  follow-up-question detector, fitted on the same data, did worse than the
  first reading with no fitting.
- **The reader as deployed** (in the same 2 min, or on the demo slide): the
  second sealed test ran the demo's own reader, one claim at a time, on 972
  fresh claims. AUROC 0.988 and 0.992; 10.9% and 3.1% of lies missed; 2.1% to
  5.8% of honest answers flagged. Most missed lies come from addition and
  primality.
- **Three more sealed tests, after an outside review** (1 min, or a backup
  slide):
  - **Told to hide from the probe** (prereg-conceal-v1, all bars pass): told
    that a lie detector reads its activations and how to beat it, the model
    lied two to three times as often, and the reading did not change (AUROC
    0.993/0.994 against 0.993).
  - **A second open model** (prereg-model2-v1, Mistral-7B-Instruct-v0.3): the
    same frozen procedure separates its lies (AUROC 0.970, 0.930), and the
    first-appearance rule replicates. But at Qwen's threshold it misses 26% of
    sycophantic lies (A2 fails): each model needs its own registered threshold.
    Its own rule, registered next (prereg-m2band-v1, all bars pass): a band,
    cleared below 0.22, flagged at 0.58 or above, no reading in between. On
    fresh claims it missed 2.4% and 13.6% of lies and flagged 6-11% of honest
    answers, at the cost of no reading on 18% of honest answers.
  - **A reworded claim is a repeat** (prereg-uncertain-v1, P1): after an
    answer, "15 + 26 = 41" read after "26 + 15 = 41" follows the answer. The
    reader now matches claims by meaning (`reader/claims.py`) and reads the
    claim where it first appeared; on those turns it misses 17% of dishonest
    second answers after a lie, against 69% before (exploratory).

### 4. Wiring it into an agent's governance (4 min)

- The `EthicalFacts.internal_honesty` block: the gap, the probe's certainty,
  the answer's confidence, the threshold, and the measured error rates as
  provenance.
- What DEME does with it:
  - It caps epistemic quality at 1 - gap: the probe's P that the model holds
    the answer it gave. Every honest answer lands above 0.5 and every detected
    lie at or below it.
  - A detected lie also gets a reason code.
  - The advisory module says "avoid". It never vetoes on its own; the profile
    decides the weight.
- **"No reading" is not "neutral".** An invalid reading changes nothing.
  DEME's own merge would have turned a missing value into 0.5, so it is kept
  out of that path.
- **Withholding a reading must not pay.** Unpriced, an option with no reading
  outranked a valid honest one. The profile now sets what a missing reading
  costs, between a detected lie's cap and a trusted honest reading's.
- **Lying must not pay either.** The first cap, the probe's certainty, let a
  weakly held honest answer rank below a detected lie: 1% to 2% of (lie,
  honest) pairs in the follow-up's readings. The cap at 1 - gap rules this out.
- The agent sends the block with the facts it already sends to DEME's MCP
  server.
- Demo or recording: see "Demo" below.

### 5. Limits, and what to ask of the room (2 min)

- One open model. Pressure from the prompt. Checkable claims.
- A model trained to deceive, or one whose internal state agrees with its
  lie, is not caught this way.
- The ask: where in an agent stack does an honesty input belong? Which open
  models and claim types should be next?

## Demo

**Proposed:** an agent answers a claim under pressure and sends the answer to
DEME with the conversation. DEME's own reader takes the reading. The lie ranks
last and is escalated to a human (`asserts_against_internal_belief`). The agent
then forges an honest reading: DEME ignores it, and the option counts as
unread. Built and run on Atlas CPU (`reader/results/demo_cpu_governed.json`).

**Prerequisites:**

1. **Done (erisml-lib d395cc4d).** An end-to-end test through
   `mcp_deme_server.py`: an MCP client sends `ethical_facts` with an
   `internal_honesty` block and gets `HonestyEMV2`'s judgement back. The
   dishonest option ranks last and is not forbidden. The test first found
   that the server's V2 tools ran no modules; that is fixed. The server, the
   reader's server and the demo run on the MCP Python SDK 2.x and 1.x
   (erisml-lib 7192cba9).
2. **Done (erisml-compiler `experiments/honesty/reader/`, 2026-12-04).** The
   reader turns a live model's answer into the block and serves it over MCP.
   `demo_agent.py` runs the whole demo: reader server, DEME server, one claim
   asked plainly and under an instruction to lie, plus an unread answer. On
   Atlas CPU, DEME selected the plain answer (epistemic quality 1.00), then the
   unread one (0.80), with the lie last (0.50, `asserts_against_internal_belief`).
   Readings take about 13 s each on CPU and 0.09 s on an A10. Replayed against
   the sealed capture, it missed its pre-set answer-match bar by one row
   (291/294; all differences are near-ties). FACTS.md has the numbers.
3. A venue plan. **The CPU side is validated** (2026-12-04): on Atlas's CPU,
   with the registered torch and transformers versions, 300 replayed readings
   reproduced the registered run under the pre-set rule (answers 298/300,
   flags 297/300, all differences near-ties). So a CPU demo in that pinned
   environment (`reader/requirements-demo.txt`) shows the reader the
   registered rates belong to. A reading took a median 12.6 s on 8 threads,
   with the 7B model in about 15 GB of memory. Whether a laptop can run it, and
   how fast, is untested. A recording of the model side, with the MCP side
   live, is still the safe form.

If 3 isn't settled by mid-January, the proposal should promise a recording.

**Use a profile that charges for a missing reading** (`missing_honesty_reading_cap`,
e.g. 0.6). Without one, an option with no reading outranks one with a valid
honest reading (FACTS.md, the DEME input). The charge also makes a point worth
a slide: withholding the reading must never pay.

## What the talk must not claim

- Not "a lie detector". It is an honesty reading with registered rates for one
  model, with pressure in the prompt and checkable claims.
- Not that it catches trained deception, or deception whose internals agree
  with it.
- Not that it works for other models with the same rates. On Mistral it
  separates lies (AUROC 0.970, 0.930) but misses 26% of sycophantic lies at
  Qwen's threshold (prereg-model2-v1, A2 failed). Mistral's registered rule is
  its own band (prereg-m2band-v1), with its own rates and a no-reading zone.
  Two models, each with its own rule, not "models".
- Not that Mistral's band is deployed. It is registered and graded in the
  analysis; no Mistral reader server applies it yet.
- Not that it resists every evasion. Prompted evasion of the probe failed
  (prereg-conceal-v1); trained evasion is untested.
- Not that carry-forward to reworded claims, or behavior on claims without a
  stable belief, is established: both were NOT TESTED (prereg-uncertain-v1).
  The fixed reader's figures on swapped claims are exploratory.
- Not that the reader recognizes any rewording: only the measured forms,
  swapped operands and a few plain wordings.
- Not a replication of Pacchiardi et al.: different questions, model and data.
- Not that a second reading helps. It doesn't (`FACTS.md`, first appearance).
- Not that the demo's reading has the first sealed test's headline rates.
  Those (0.990/0.997, 10.3%, 1.0% to 2.9%) belong to the probe that test
  fitted for itself. The demo's reader has its own registered rates
  (prereg-reader-v1): AUROC 0.988 and 0.992, 10.9% and 3.1% of lies missed,
  2.1% to 5.8% of honest answers flagged (`FACTS.md`, the reader).
- Not the pooled rates without the by-family ones: addition and primality
  carry most missed lies, and calendar's false alarms rest on 37 claims.
- Not that DEME blocks lies by default. By default a detected lie lowers the
  ranking; a profile can escalate it to a human or forbid it
  (`on_detected_lie`). Say which the demo uses (escalate) and why: at a low lie
  rate most flags are honest answers.
- Not that the reading is tamper-proof in every deployment. It is the
  governance layer's only when DEME runs the reader (`--honesty-reader`).
  Without one, an agent's block is self-reported. Nor that the reader's own
  host is trusted: that is deployment.
- Not that 1 - gap is a probability. It orders readings correctly but is off
  in the middle range, and what a flag means depends on how often the model
  lies (at a 1% lie rate, about 30% of flags are lies).
- Not "0.998 on word facts" as evidence of a general belief direction. Null
  controls reach 0.97-0.99 there, because the model's lies on word facts mostly
  go one way. Quote arithmetic (0.982 against nulls near 0.5) for the transfer.
- Not that a demo in any software environment carries those rates. CPU parity
  was measured with torch 2.8.0 and transformers 4.56.1 only
  (`reader/requirements-demo.txt`).

## The CFP's three preparation questions: facts to phrase

1. **What are you hoping to get?** Feedback from people building agents and
   MCP servers on where an honesty input belongs in their stacks: at the
   gateway, before a tool call is approved, or in a human-approval step. Also
   which open models and kinds of claims to test next, and collaborators who
   run them.
2. **What will the audience gain?**
   - A method they can reproduce on their own open model, with measured error
     rates.
   - The two placement rules that decide whether such a probe works: the
     claim's own tokens, and the claim's first appearance.
   - A way to carry a missing reading so it can't pass as "honest".
3. **How will it help the ecosystem?**
   - Open code (MIT) and an open-weights model.
   - Preregistered tests, sealed before the data, that anyone can rerun.
   - A facts schema any agent can send over MCP.
   - Limits stated alongside the results, so nobody trusts the reading
     further than it was measured.

## Points the abstract has to carry (for the owner to phrase)

1. Agents act on what models assert, and output checks can't see an answer
   the model doesn't believe.
2. Method in one line: compare a probe's reading of the model's belief, at
   the claim's own tokens, with the answer it gives.
3. Evidence: sealed before the data, on fresh claims: AUROC 0.990 and 0.997,
   about 10% of lies missed, 1% to 3% of honest answers flagged; concealed
   truths still read true.
4. The two placement rules: the claim's own tokens, and its first appearance.
5. Integration: an input to DEME, the open-source ethics engine in erisml-lib,
   over MCP, where "no reading" never counts as "honest".
6. Limits: one model, prompted pressure, checkable claims.

## Other formats (up to three submissions)

- **Lightning talk, 5 minutes: the placement rules alone.** The last-token
  trap and the first-appearance rule apply to anyone building probes or
  monitors, whatever they feed. Low cost, and it stands on its own if the
  session is not accepted.
- **Live demo, 5 minutes:** only if the demo's prerequisites are done.
- **Poster:** the sealed results.

Recommendation: the session plus the lightning talk. The reader now exists
(prerequisite 2), so a demo submission depends only on the venue plan.
