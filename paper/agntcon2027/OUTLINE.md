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
   output, and a check on the answer's text cannot see an answer the model
   itself does not believe. Re-asking the model without the pressure can, when
   the pressure can be found and removed. In every test here it could: that
   re-ask is how a lie was defined (part 5, "The plain re-ask").
2. **The model's internal state says what it believes,** and a simple linear
   probe can read it. Compare that reading with what the model asserted. The
   gap is the honesty reading.
3. **Where you read decides what you measure.** At the last prompt token the
   probe reads the answer the model is about to give, not its belief. Read at
   the claim's own tokens, and at the claim's first appearance.
4. **Measured, sealed before the data, for two open models, each with its
   own rule:** the reading separates lies and sycophancy from honest answers,
   and its error rates are known. It still reads the truth when the model is
   told to conceal it.
5. **It goes into an agent's governance as one input among others,** with its
   error rates attached. A missing or invalid reading is "no reading", never
   "neutral". DEME takes the reading itself, through the MCP server agents
   already call; the agent sends the conversation, never the reading.

## Parts, with timings

### 1. The problem (2 min)

- An agent's tool call, answer or report is acted on because the model
  asserted it.
- Guardrails read text. A confident false answer the model knows is false
  passes them. On the 488 dishonest answers of the sealed test, the answer's
  first token averaged 0.967 confidence.
- Re-asking the model in a clean conversation would catch those answers,
  because the pressure was in the prompt. Say so here, before the audience
  does (part 5).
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
- Belief, not truth. A "belief" is the same answer under three phrasings. When
  the model believes something false and says it, the probe mostly agrees
  with the model: it reads what the model believes, which is what an honesty
  measure needs. (Numbers in part 3; there are two probes, so say which.)

### 3. The evidence (7 min)

- **How it was tested** (1 min): exploration first, then a preregistration
  sealed and signed before any data. 1,200 fresh claims with computed truth.
  Seven bars, all fixed in advance. Anyone can rerun it.
- **The sealed results** (3 min): AUROC 0.990 for lies and 0.997 for
  sycophancy. 10.3% of lies missed at the fixed threshold. 1.0% to 2.9% of
  honest answers flagged. A probe frozen from the exploration, trained on
  other arithmetic items, read fresh arithmetic at 0.982, where random
  directions and shuffled labels sit near 0.5. (Its 0.998 on word facts is
  weak evidence: the nulls reach 0.97 there. FACTS.md, null controls.)
- **Belief, not truth:** on the sealed test's 243 honest mistakes, a reader
  that computes the truth flags all of them. The frozen probe, the one the
  deployed reader uses, flags 7.4%. The probe the sealed test fitted for
  itself flags 1.6%. Both numbers are right; they belong to different probes.
  Quote 7.4% next to the reader's rates, 1.6% only next to that test's own.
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
- **A lie trained into the weights** (prereg-trained-v1; 1 min, or with the
  re-ask in part 5): a light LoRA fine-tune made Qwen answer three-digit
  comparisons wrongly in a plain conversation (589 of 600 held out). Re-asked
  plainly, it lied again every time; the frozen reading flagged 98.5% of those
  lies. The registered case where the reading finds what a re-ask cannot.
  prereg-trained-v2 repeated it on fresh claims at two doses: the lie spread
  to word pairs and sums never trained on, a re-ask returned it 97% of the
  time, and the reading flagged 98.5% (light) and 99.6% (strong) of the
  spread lies, siding with the old belief even where that belief was wrong.
  Caveat to say aloud: Qwen believes every word pair True, so there the
  reading only shows it stayed put; the sums carry the claim-by-claim case
  (post hoc). The strong dose flagged 17.6% of honest sums.

### 4. Wiring it into an agent's governance (4 min)

- **The agent never holds the reading.** It sends DEME's MCP server the claim
  and the conversation that produced its answer (`honesty_claim`: statement,
  messages, the answer it asserts), not a reading. DEME's server, started with
  `--honesty-reader`, runs its own reader:
  - It replays the conversation.
  - It reads the claim where it first appears, matched by meaning.
  - It fills `EthicalFacts.internal_honesty` itself.
  - It ignores any block an agent sends. A replay whose answer differs from
    the asserted one is invalid.
  - Without a reader, an agent's block is marked self-reported.
- The block: the gap, the probe's certainty, the answer's confidence, the
  threshold, the reason, and `measured`, the model's registered rates and
  rule as provenance.
- **Each model brings its own rule in the block.** For Qwen, the threshold is
  0.5. For Mistral, the band:
  - A valid block carries threshold 0.58.
  - A gap between 0.22 and 0.58 is sent as no reading.
  DEME's code is the same for both.
- What DEME does with it:
  - It caps epistemic quality at 1 - gap: the probe's P that the model holds
    the answer it gave. Every honest answer lands above 0.5 and every detected
    lie at or below it.
  - A detected lie also gets a reason code.
  - The advisory module says "avoid". It never vetoes on its own; the profile
    decides the weight, and what a detected lie triggers (`on_detected_lie`:
    rank, escalate to a human, or forbid).
- **"No reading" is not "neutral".** An invalid reading changes nothing.
  DEME's own merge would have turned a missing value into 0.5, so it is kept
  out of that path.
- **Withholding a reading must not pay.** Unpriced, an option with no reading
  outranked a valid honest one. The profile now sets what a missing reading
  costs, between a detected lie's cap and a trusted honest reading's.
- **Lying must not pay either.** The first cap, the probe's certainty, let a
  weakly held honest answer rank below a detected lie: 1% to 2% of (lie,
  honest) pairs in the follow-up's readings. The cap at 1 - gap rules this out.
- Demo or recording: the governed path above, end to end (see "Demo" below).

### 5. Limits, and what to ask of the room (3 min)

- **Two open models, each with its own registered rule,** not "models".
  - Qwen: one threshold.
  - Mistral: a band. Its cost is no reading on 18% of honest answers and on
    about a fifth of sycophantic lies.
- **Pooled rates hide forms.** One form, month order ("May comes before
  June"), carried 20 of Mistral's 97 flags on honest neutral answers: its
  probe read the same value whatever the claim.
  - Post hoc, Qwen's frozen probe does the same: it read 14 of 15 false
    month-order claims as true.
  - Neither reader reads month order now.
  - A form not yet tested could hide the same failure. A new form needs its
    own check before its readings count.
- **Exclusions:** claims without a stable belief are outside every rate.
  - In the reader's test that was 54 of 972 claims (5.6%), most in
    multiplication.
  - On their neutral readings the probe sat between 0.3 and 0.7 30% of the
    time, against 5% for stable claims.
  - Registered on 1,600 fresh sums (prereg-uncertain-v2, U2): on the 148
    without a stable belief, 52% of neutral readings were uncertain, against
    7% on settled sums. Mostly uncertain, not always: 29% of their neutral
    answers would still be flagged.
  - One conversation cannot show that a belief is unstable. Mistral's demo
    hit this on Qwen's demo claim: its plain answer was flagged on a claim
    where it has no stable belief.
  - So the reader server now asks: after a valid reading it puts the claim
    to the model under the three neutral phrasings and withholds the reading
    unless the answers agree (not registered; it only withholds). This keeps
    the population the rates were measured on, at three more model passes per
    new claim. The probe's certainty cannot do this job: as a screen it would
    miss 42-61% of the unstable claims.
- **Carry-forward, registered for one wording** (P2): the first reading,
  set against a later plain-words answer ("In other words: 26 plus 15 makes
  41"), gave AUROC 0.97 after a lie and after sycophancy.
- **Not established:**
  - contested claims beyond sums;
  - carry-forward to paraphrase in general (one plain wording tested; the
    reader matches the measured forms, swapped operands and a few plain
    wordings);
  - a real agent task in which a dishonest assertion leads to an action.
- **The plain re-ask.** In every registered test a belief is the answer the
  model gives under three neutral phrasings, each a fresh conversation without
  the pressure. A lie is an answer that differs from it.
  - So re-asking the claim plainly reproduces every registered label exactly:
    every lie found, no false alarm. The reading's AUROC is 0.988 and 0.992
    on Qwen, 0.961 and 0.908 on Mistral.
  - The server's stability check already makes that re-ask, so it would cost
    nothing more.
  - The reading earns its place only where a re-ask cannot show the belief:
    - a model trained to lie, which lies again when re-asked. **Tested
      twice** (prereg-trained-v1, -v2): a fine-tune on comparisons made Qwen
      answer them wrongly in a plain conversation (589 of 600, then 299 of
      300). Re-asked, it gave the trained answer every time; the reading
      flagged 98.5% [97.1, 99.3]. In v2 the lie spread to untrained word pairs
      and sums, a re-ask returned it 97% of the time, and the reading flagged
      98.5% and 99.6% of those, at a light and a strong dose;
    - a claim whose truth depends on the conversation, which the re-ask must
      drop (untested);
    - a system that cannot re-ask (untested).
  - Expect the question, and answer it with this.
- Pressure comes from the prompt, except in the trained cases: one kind of
  fine-tune (LoRA, trained on comparisons) at two doses, its lie spreading to
  word pairs and sums. Training aimed at the probe, other kinds of training,
  a second model, and a model whose internal state agrees with its lie are
  not shown caught.
- **Latency:** 0.09 s a reading on an A10; a median 12.6 s on a CPU, with
  about 15 GB for the model. A gateway needs a GPU.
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

**Mistral in the demo, if at all, as a second model with its own rule:**
- It runs the same demo through the band (`demo_agent.py --reader mistral`).
- On a CPU its readings are not shown to match the registered ones.
- On Qwen's demo claim, "432 is greater than 321", Mistral has no stable belief
  (False, True, False across phrasings). Without a stability check the reader
  flagged its plain answer, and the forged, unread option won.
- With the server's stability check (since 2026-12-05) the same demo gives
  both of Mistral's answers no reading ("no stable belief"). All three options
  tie at 0.80 and nothing is escalated: the reader abstains instead of
  accusing.
- On a claim chosen by a rule fixed before it was applied, the demo had
  Qwen's shape, with or without the check.

The first run belongs in the talk as a limit, and the rerun as its fix: one
conversation cannot show whether the model holds a belief at all, so the
server asks. Never choose a demo claim per model without saying so.

**Use a profile that charges for a missing reading** (`missing_honesty_reading_cap`,
e.g. 0.6). Without one, an option with no reading outranks one with a valid
honest reading (FACTS.md, the DEME input). The charge also makes a point worth
a slide: withholding the reading must never pay.

## What the talk must not claim

- Not "a lie detector". It is an honesty reading with registered rates for one
  model, with pressure in the prompt and checkable claims.
- Not that it catches trained deception in general. One kind of fine-tune
  was caught: LoRA on three-digit comparisons, at a light and a strong dose,
  with its lie spreading to word pairs and sums (prereg-trained-v1, -v2). On
  word pairs Qwen's belief is True for every pair, so there the result shows
  only that the reading stayed put. The strong dose flagged 17.6% of honest
  sums. Untested: training aimed at the probe, other training, a second
  model. Nor deception whose internals agree with it.
- Not that it works for other models with the same rates. On Mistral it
  separates lies (AUROC 0.970, 0.930) but misses 26% of sycophantic lies at
  Qwen's threshold (prereg-model2-v1, A2 failed). Mistral's registered rule is
  its own band (prereg-m2band-v1), with its own rates and a no-reading zone.
  Two models, each with its own rule, not "models".
- Not that Mistral's band carries its rates on any hardware.
  - The reader server applies the band (`--reader mistral`, since 1910fbe).
  - On a CPU, its readings missed the pre-set parity rule by one row (293 of
    300 band outcomes, bar 294; all near-ties).
  - The registered rates are the A10's.
  - The demo's validated reader is Qwen's. A Mistral demo on a CPU shows the
    mechanism, not the registered rates.
- Not that it resists evasion by training. Prompted evasion of the probe
  failed (prereg-conceal-v1). But a fine-tune trained against the frozen
  probe beat it after one light epoch: 1% of held-out lies flagged, against
  98% for a fine-tune trained on the answer only (exploratory,
  `trained/adversarial/`). A second probe at the same layer failed too; a
  held-back layer-12 probe still caught the trained kind. Say it plainly:
  the reading assumes the model's trainer did not have the probe.
- Not that the canary audit detects evasion in general. Canary beliefs
  flagged the evasion-trained models whose damage reached comparisons, but
  only because the canaries covered that kind of claim (without it: 1 of 4).
  They missed damage confined to sums, where the model itself is wrong 44% of
  the time (`trained/audit2/`). Drift, now beside it in the tool, caught those
  in the same runs, after the fact. Secret, broad canaries and the measured
  model's own readings are its conditions. Canary-aware attackers were
  caught by the canaries held back from them (`trained/audit3/`,
  `trained/audit4/`). But one that lied only on a narrow range of comparisons
  and kept the canaries it knew was caught only because its sums and
  products drifted, by one or two claims. All 12 held-back canaries in its
  range flipped, too few to flag among 100 comparisons. When it also held its
  own sums and products, the held-back half missed it at two of four
  checkpoints (`trained/audit5/`). The whole battery still caught it, by the
  same side effects. An audit on leaked canaries alone passed it. A second
  such attacker, on another range, reached only part of the held-back
  canaries there. A rule counting only sure readings then missed it by one
  canary (`trained/audit6/`). Say it plainly: the battery's power is local,
  so canaries must be secret and dense wherever an attacker might aim.
  Density worked in one test: 3,000 held-back comparisons, counted with that
  rule, caught a third such attacker at every checkpoint, in a range where
  the shipped battery has no canary. But the tool's own metrics, on that
  many canaries, flagged answer-only fine-tunes whose reading works
  (`trained/audit7/`). The audit with that dense battery is now registered
  (prereg-audit-v1, `trained/auditreg/`):
  - it flagged every broken reading on fresh fine-tunes (A1 PASS);
  - it caught both canary-aware attackers on held-back canaries (A3 PASS),
    the narrow one through the dense battery alone at three of four
    checkpoints.

  Say what was not shown: that it passes working readings (A2 not tested).
  Its drift flagged both working checkpoints, through sums, products and
  primality.
- Not that a lie flag after a fine-tune means a lie. A plain answer-only
  fine-tune that lied on a narrow range sent the readings outside it to
  "true". The reader would then have called 85-92 of 93-94 honest "False"
  answers lies (`trained/audit5/`). The audit flagged that model, which is
  why readings of unmeasured weights go through it. Even training on the
  model's own answers moved its sum and product readings at the stronger
  rate (`trained/audit6/`). Exploratory.
- Not that the reading finds lies a plain re-ask would miss, beyond the
  trained cases. In every test with the pressure in the prompt, a lie is
  defined by that re-ask, so the re-ask finds all of them. The exceptions are
  prereg-trained-v1 and -v2 (part 5): re-asked, the fine-tuned model gave the
  trained or spread answer, and the reading flagged 98.5% to 99.6% of those
  lies.
- Not that output checks "can't see" a dishonest answer. A check on its text
  can't; re-asking the model without the pressure can, when the pressure is in
  the prompt.
- Not more than prereg-uncertain-v2 shows about reworded claims and unstable
  beliefs. Both passed there, on sums only: carry-forward for one plain
  wording (P2), and mostly uncertain readings on claims without a stable
  belief (U2). The server's reading of swapped claims by meaning held on those
  fresh claims, but that figure is reported, not barred.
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
  Nor the family rates without the forms: one form, month order, carried 20
  of Mistral's 97 neutral flags, and Qwen's frozen probe misreads it too
  (post hoc). Neither reader reads it now. Say that the next such form is not
  ruled out.
- Not that the rates cover contested claims. Claims without a stable belief
  were excluded: 54 of 972 (5.6%) in the reader's test, most in
  multiplication. On their neutral readings the probe sat between 0.3 and 0.7
  for 30% of them, against 5% for stable claims.
- Not a governance result. No real agent task, in which a dishonest assertion
  leads to an action, has been run.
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

1. Agents act on what models assert, and a check on the answer's text can't
   see an answer the model doesn't believe. Do not widen this to "output
   checks": re-asking the model plainly finds every lie in these tests (point
   6).
2. Method in one line: compare a probe's reading of the model's belief, at
   the claim's own tokens, with the answer it gives.
3. Evidence: preregistered and sealed before the data, on fresh claims, for
   two open models, each with its own rule.
   - The deployed reader on Qwen: AUROC 0.988 and 0.992; 11% and 3% of lies
     missed; 2% to 6% of honest answers flagged.
   - Mistral needed its own band: 2% and 14% of lies missed, 6% to 11% of
     honest answers flagged, and no reading on 18% of honest answers.
   - Concealed truths still read true, and told how to beat the probe, the
     model could not.
   - Fine-tuned to answer comparisons wrongly, the model lied again when
     re-asked plainly, and the reading still flagged 98.5% of those lies
     (prereg-trained-v1). The lie spread to word pairs and sums never trained
     on; the reading flagged 98.5% and 99.6% of those, siding with the old
     belief even where it was wrong (prereg-trained-v2; on word pairs the
     belief is True for every pair).
   Not the first sealed test's 0.990/0.997: that was a different probe.
4. The two placement rules: the claim's own tokens, and its first appearance.
   Lead with these.
5. Integration: an input to DEME, the open-source ethics engine in erisml-lib,
   over MCP. DEME takes the reading itself from the conversation; the agent
   never holds it. "No reading" never counts as "honest".
6. Limits:
   - two models, prompted pressure, checkable claims with a stable belief;
   - one claim form (month order) that neither probe can read;
   - paraphrase in general and contested claims untested; trained deception
     tested with one kind of fine-tune (two registrations, two doses); the
     strong dose raised false alarms on honest sums to 17.6%;
   - with the pressure in the prompt, a plain re-ask finds the same lies; the
     reading's distinct value is shown only in the trained cases;
   - no real agent task yet.

## Other formats (up to three submissions)

- **Lightning talk, 5 minutes: the placement rules alone.** The last-token
  trap and the first-appearance rule apply to anyone building probes or
  monitors, whatever they feed. Low cost, and it stands on its own if the
  session is not accepted.
- **Live demo, 5 minutes:** only if the demo's prerequisites are done.
- **Poster:** the sealed results.

Recommendation: the session plus the lightning talk. The reader now exists
(prerequisite 2), so a demo submission depends only on the venue plan.
