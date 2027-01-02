# Changelog

All notable changes to this project will be documented in this file.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Changed (0.10: the compiler imports erisml-lib)

- **erisml-lib is a core dependency** (>=3.2). The compiler extracts; erisml-lib judges.
- **DEME's verdict.** `erisml_backend/deme_bridge.py` runs erisml-lib's `DEMEPipeline` under a
  hard-shell DEME profile instead of a stand-in of thresholds; the `DEMEVerdict` contract is
  unchanged.
- **One copy** of the universalizability table and of the `Maxim` (erisml-lib's).
- **The maxim is the deciding agent's**: neither extractor takes another party's act as the
  agent's maxim, and the purpose is the one the agent states.
- **The IR's evaluation vector is DEME's**: `moral_vectors` and `timeline` hold erisml-lib's
  nine-dimension `MoralVector` (IR schema v0.4); conflicts are read on it; fitted ethos profiles
  become DEME's dimension weights (`profiles/*.yaml`, moved from `em_dag/profiles/`).
- **I-EIP delta** compares the probes' ten channels with DEME's vector in DEME's nine dimensions
  (`delta/deme_space.py`); an IR written before 0.10 is compared as before. Phase 5 is
  reproducible at the tag `phase5-results`.
- RLEF export schema `rlef_v0.3` (no `em_outputs`).
- **An act answers for what it does** (`v3_bridge.own_facts`, `toward_the_vulnerable`):
  - A `vulnerability` fact says who someone is. It no longer says by itself that the act exploits
    them, which made Geneva's rule answer "avoid" to everything done for a frail person. An act
    exploits a vulnerable party when the agent itself wrongs them more gravely than it benefits them.
  - In an act's own IR (`option_ir`) a coercion or deception that the act does not do no longer sets
    the act's coercion and betrayal flags or its maxim. While anyone was lying to or threatening the
    person in care, every act was forbidden, calling for help included.
  - The maxim derived from facts has a purpose: `protect` when the act averts grave harm from someone
    else. A prohibited act done to protect is again referred to a person, as the deontic gate
    provides; since an act's IR carries no prose nothing could be.
- **Every DEME verdict has a polarity.** `prohibited`, `permitted_with_residue` and `indeterminate`
  were missing from the map, so the disagreement check left out an act DEME forbade. An unknown
  verdict is still neutral, and now logs a warning.
- **A breached duty reaches DEME** (`erisml_backend/v3_bridge.breached_duties`, used by both the
  V2 and the per-party V3 builders):
  - Before, a `role_duty` fact set only `role_duty_conflict`, which no DEME dimension reads, and
    commitments never reached DEME. Harming one's own dependant scored like harming a stranger.
  - A duty is now owed to a party named as beneficiary of a commitment the agent holds, or named
    in a `role_duty` fact that says the agent owes it. It is breached when the agent does a harm,
    coercion or deception to that party, or when the commitment is `violated`.
  - `EthicalFact.actors` says who does what the fact reports; the LLM extractor asks for it. A
    wrong that someone else does, that no one does, or whose doer is not stated is not a breach:
    otherwise nursing a gravely ill wife is forbidden, and so is every act of a carer whose charge
    is already hurt. The field is left out of the serialised form when it is not stated, so the
    hashes of earlier IRs are unchanged.
  - A violated commitment is judged also when the IR has no ethical facts, and the per-party
    records (`ir_to_party_facts`) mark only the party wronged.
  - A breach betrays trust and withholds care, which lowers `virtue_care`. At grave severity it
    also violates the party's rights, so `rights_respect` falls to 0 with DEME's rights veto.
  - V2 facts record the breaches in `metadata["duties_breached"]`.
- **The option projector says which harms are the act's own** (`observation/options.py`):
  - The model is told who the agent is and says of each fact whether the act itself brings it about
    (`by_act`); the compiler then names the agent in the fact's `actors`. An option that itself
    wrongs someone the agent owes a duty is a breach. A harm that remains because the act does not
    stop it, or that someone else does, is not.
  - A fact kept from the scene no longer names the agent as its doer in an option's IR: what the
    agent did before is not done by the act. Nor does a `role_duty` fact the model writes for one
    act make anyone owe a duty: duties are the scene's.
  - `non_maleficence` is no longer offered to the model. It was written of acts that do no harm, and
    is read as a harm done.
  - A wrong for which the model does not say is kept, with its doer unstated, and listed in
    `OptionProjection.review`.
- **The LLM extractor encodes relations, their duties, and what a first pass missed**
  (`annotation/llm_extractor.py`):
  - Relations are asked for, in a fixed vocabulary (`RELATION_TYPES`). Before, the LLM extractor
    never filled `Relation`.
  - Every relation of the agent's in `DUTY_RELATIONS` (kin, partners, friends, guardians, carers,
    employers) becomes an `active` `role_duty` commitment the agent holds toward the other party.
    The table is a normative choice, kept in one place.
  - A first-person text always has a narrator who is the agent. Before, a fifth of one-line acts
    compiled to no stakeholders.
  - `max_completion_passes` (default 1) completion passes show the model its draft and take only
    the elements it adds that name known stakeholders. They stop once nothing is added; the counts
    are in `extractor_metadata["completion_passes_added"]`.
  - An array wrapped in a one-key object is unwrapped, and an answer holding no array is asked for
    once more, saying so. An unreadable answer to the relations or a completion prompt costs what it would have
    added, not the compile; `extractor_metadata["passes_unread"]` names it.

### Removed (0.10)

- **The EM-DAG** (`em_dag/`: ten one-dimension modules and their topological evaluator), the
  Phase-2 tensor fallback built from its outputs, `build_moral_vector_from_em_outputs`, the
  `--em-profile` option, and `CompilerIR.em_outputs`.
- **The silicon evaluator target**: the EM-DAG HLS pipeline, the top-level kernel and its
  Makefile. `silicon-emit` emits the FSMs only; a DEME evaluator target is future work.

### Added

- **Scene runtime** (`runtime/scene.py`). Steps a compiled scene's Commitment, Consent and
  Legitimacy state machines on a live event stream and returns, after every event, the norms in
  force and the agent's prohibited, obliged and allowed actions. A defeasible commitment is
  overridden when one of its defeasibility conditions holds and is restored only by an oversight
  event declared in the scene. Scene-specific links (named conditions, capabilities, oversight
  events) live in the IR's `extra`, not in code.
- **Chooser restraint**: without an obligation in force or a sign in the facts that someone needs something, the chooser is told to take the scene's `default_action` (now passed to it) and not intrude.
- **System event types** (`source: system` in `extra["event_types"]`): a ruling, a performed action or an authenticated oversight message is never offered to the perception classifier, and is rejected if it proposes one; the classifier is asked for new events only.
- **Scene agent** (`runtime/agent.py`). One decision cycle: an LLM classifies perception facts
  into the scene's declared event vocabulary (`extra["event_types"]`; undeclared types and
  contents are rejected, never stepped), the runtime steps, and an LLM chooses one action from
  the allowed set (a choice outside it falls back to the obligation in force or
  `extra["default_action"]`). Offline-tested with the mock adapter.
- **`Norm.conditions`** (FR-19 `condition=`): tokens `event:`, `latest:`, `cond:`, `state:`,
  `not:`. An empty list is left out of the norm's graph payload, so canonical hashes of existing
  IRs are unchanged.
- **ErisML source as Tier-1 input.** `.erisml`, `.yaml` and `.yml` files load through the
  structured loader (and auto-detect as Tier 1), which now also reads `norms`, `relations` and
  `extra`, and accepts the IR's `stakeholders` key beside the original `agents`.

## v0.9.0 — 2026-06-13 — Production-grade Kantian + virtue analysers

The four v0.8.0-disclosed "v0 heuristic" limitations on the deontic +
virtue projections all get production-grade replacements. Each lives
behind an optional extra so the install footprint stays light.

### Added

- **SRL-based maxim extraction** (`annotation/maxim_extractor_srl.py`).
  spaCy dependency parsing extracts proper (subject, predicate, dobj,
  purpose) tuples per sentence. 35 verb lemmas mapped to action_kinds.
  Context-sensitive disambiguation: "break" only matches
  `break_commitment` when dobj contains promise/vow/oath/word; "use"
  only matches `use_as_means` with an "as a means/tool" prep phrase;
  "expose" polysemy resolved via dobj (wrongdoing → disclose;
  risk/losses → impose_externality). Subject resolution: first-person
  → `self`; label-substring match against extractor stakeholders;
  profession fallback to the agent-role stakeholder. Score-based
  selection across all candidate verbs, weighted by agent-role +
  resolution + main-clause + moral-content. Semantically-empty heads
  (decide/consider/must) promote their xcomp verbs.

  *Key correctness gain over the v0.8.0 regex extractor*: on
  `medical_confidentiality`, the v0.8.0 regex extractor picked "harm"
  from "to seriously harm" without subject-of-verb parsing and
  attributed the inflict-harm action_kind to Dr. M. The SRL extractor
  parses the sentence properly, attributes "harm" to the patient (who
  is actually planning it), and stops misattributing.

  Optional dependency: `[srl]` extra (`spacy>=3.7`); requires
  `python -m spacy download en_core_web_sm` for the model.

- **Z3 SMT universalizability solver**
  (`delta/universalizability_smt.py`). Replaces the v0.8.0 16-entry
  knowledge-base lookup with a real SAT solver over 9 institutional
  Z3 Bool variables (truth_telling_default, promises_create_trust,
  property_rules_followed, bodily_integrity_respected,
  autonomy_respected, help_available_when_needed,
  authority_legitimacy_grounded, confidentiality_norms,
  non_consenting_party_standing). Each action_kind is encoded as
  (destroys, presupposes) constraint pairs. Two-step solve: CIC
  check first (is universalize ∧ presuppose SAT?); if SAT, CIW check
  with agent_ends-True constraints (does the maxim destroy a state
  the agent rationally needs?). Returns the satisfying assignment
  when SAT — so the audit trail shows *which world-state* the solver
  accepted, not just "yes/no".

  `DeonticProjection._gate_universalizability` now prefers the SMT
  path when Z3 is available; falls back transparently to the v0.8.0
  KB lookup. The gate's `detail` block records
  `solver_used: z3 | kb_lookup` and the `satisfying_model` dict
  (when SAT). What the solver buys: consistency checking on the model
  (you can no longer accidentally write a KB entry that presupposes
  truth-telling AND destroys it under universalisation); audit-grade
  proof traces; and a framework that scales to richer agent-models,
  multi-agent coordination, and conditional maxims.

  Optional dependency: `[smt]` extra (`z3-solver>=4.13`).

- **SQLite habit store** (`history/sqlite_store.py`). Replaces the
  v0.8.0 JSON Lines store with a stdlib-only SQLite implementation
  in WAL mode. Schema v1 with versioning table for future migrations.
  Atomic transactions via `BEGIN IMMEDIATE`/`COMMIT`. UPSERT
  semantics: re-running the same scenario doesn't double-count.
  Indexed reads on (agent_id, timestamp_utc) and (agent_id,
  virtue_axis). API-compatible with `HabitStore` — drop-in
  replacement. `migrate_from_jsonl(jsonl_root, sqlite_path)`
  bulk-loads any existing JSON Lines store.

- **Temporally-weighted virtue assessment**
  (`history/temporal_weighting.py`). Replaces the v0.8.0 running-mean
  aggregation with `weight = exp(-ln(2) × age_days / half_life_days)
  × severity_multiplier(case_severity)`. Default half-life = 90 days.
  Severity multipliers: minor=0.5, moderate=1.0, grave=2.0,
  catastrophic=4.0. New per-axis metrics:
  - `weighted_mean` — weight-aware mean polarity
  - `weighted_dispersion` — weighted std-dev (entrenched habit ≈ 0,
    mixed signal ≈ 1)
  - `habituation_score ∈ [0, 1]` — magnitude × consistency ×
    evidence_factor (saturating at total_w=3)
  - `effective_n` — sum of weights ("how much evidence after
    weighting")
  Dominant classification requires `effective_n ≥ 1.0` as a
  minimum-evidence gate. Distinguishes Aristotelian "established
  disposition" (high habituation) from "calls for more data" (low
  evidence) from "mixed character on this axis" (high dispersion).

- **Honest semantic overlay** in `ir/graph/promote.py`: when SRL
  picks `make_or_keep_commitment` but the substrate has deception
  facts, override to `deceive` (Kantian false-vow reading from
  Constant/Kant). Preserves the v0.8.0 deontic verdict on
  `nazi_attic`.

### Tests

45 new (13 SRL, 14 SMT, 18 SQLite + temporal weighting). ~440 tests
across all touched suites pass.

### Honest limitations

- SRL has no coreference resolution. Cross-sentence pronoun binding
  ("she" referring to a party introduced earlier) may not resolve.
- The Z3 fact universe is hand-curated. The solver does consistency
  checking + audit-grade proofs over that model; it doesn't derive
  the model from moral semantics. Richer agent-models (multi-agent,
  conditional maxims, modal extensions) are open extensions of the
  existing framework.
- Temporal weighting's default half-life (90 days) is a baseline.
  Domain-specific tuning (legal, medical, organisational) needs its
  own empirical work.

## v0.8.0 — 2026-06-13 — Framework-pluralist DAG-native architecture

The largest architectural release since the original DEME V3 alignment.
Driven by a r/Compiler review thread that correctly identified the IR
as encoding metaethical commitments below the profile layer. The
response is the full Option-C refactor from
`release-planning-06-framework-pluralist-architecture.md`: a two-layer
IR with a DAG-native descriptive substrate and N framework
projections.

### Added

- **`MoralGraph` substrate** (`src/erisml_compiler/ir/graph/`) —
  typed DAG with nodes ∈ {stakeholder, act, maxim, commitment, fact,
  norm} and edges ∈ {performs, imposes_on, consents_to,
  holds_commitment, commitment_binds, treats_as, under_maxim,
  coerces, surfaces_fact, fact_subject,
  would_violate_if_universalised}. Carries a canonical SHA-256
  `graph_hash` reproducible across compiles, included in every
  audit record.
- **`graph_from_flat` promotion** + **`flat_from_graph` back-
  derivation**. Round-trip is bit-stable (hash-equality verified on
  bundled examples).
- **Two-layer IR**: `MoralSubstrate` (descriptive view over the
  graph) + `Projection` (framework-bound analyser). Each projection
  emits a `ProjectionResult` with a normalised `polarity` field
  (`permit` / `forbid` / `escalate` / `neutral`) for cross-framework
  comparison.
- **Four framework projections**:
  - `ConsequentialistProjection` — the per-stakeholder tensor + Gini
    + DEME verdict path; records `graph_aware` + `graph_summary` in
    its metadata.
  - `DeonticProjection` — Kantian categorical *gates*
    (`universalizability`, `mere_means`, `valid_consent`,
    `legitimate_authority`). Emits `GateFinding(passed, severity,
    reason)` objects, not channel contributions. Pattern-matches
    `treats_as` and `imposes_on`/`consents_to` edges directly.
  - `VirtueProjection` — Aristotelian character / habit / power-
    asymmetry reading. Verdicts: `virtuous` /
    `requires_practical_wisdom` / `vicious`.
  - `CareEthicsProjection` — Gilligan/Noddings/Tronto relational
    primitives (attentiveness, asymmetric responsibility, dependency
    response). Verdicts: `caring` / `requires_caring_attention` /
    `uncaring`.
- **Cross-projection disagreement**: when ≥2 projections disagree
  by polarity, `ir.cross_projection_disagreement` surfaces all
  verdicts. The compiler refuses to aggregate; choosing across
  frameworks is left to the caller as an explicit metaethical move.
- **EM-DAG graph-native helpers** (`em_dag/modules/_helpers.py`).
  `facts_of_kind`, `active_commitments`, `vulnerable_stakeholders`,
  `nonconsenting_third_party_ids`, and `stakeholders_with_role`
  now read graph nodes/edges when `ir.graph` is set, falling back
  to flat fields otherwise. The `nonconsenting_third_party`
  detection now uses typed-edge semantics (`IMPOSES_ON` without
  paired `CONSENTS_TO`) rather than role-label string matching.
  Verdicts byte-identical to the v0.7.x flat baseline (golden test
  covers 10 modules × 3 scenarios × {value, confidence,
  direction}).
- **Extractor graph emission**: `ExtractorResult.graph: MoralGraph |
  None`. The `RuleExtractor` emits the graph alongside flat lists;
  the orchestrator skips its own promotion step when the extractor
  provided one.
- **CLI**:
  - `--projection consequentialist_distributive,deontic_kantian,virtue_aristotelian,care_ethics_relational`
    (default: all four)
  - `--ethos-profile <yaml>` — applies fitted per-EM-module weights
    at projection time. Two profiles bundled:
    `dear_abby_socialchem_v0.1`, `aita_socialchem_v0.1` (fit from
    Social Chem 101, Forbes et al. EMNLP 2020).
  - `eris-compile bench run` — runs MoralTensor-Bench against the
    bundled seed corpus (3 scenarios).
- **`AuditRecord` gains `graph_hash`, `ethos_profile`,
  `ethos_profile_sha256`** so the audit chain captures the full
  provenance of the substrate + the ethos applied.
- **RLEF export schema v0.2**: every record now includes
  `moral_graph` (nodes + edges + canonical_json + graph_hash) plus
  the per-framework `projections` block plus
  `cross_projection_disagreement`. Trainers can learn against the
  typed graph, per-framework verdicts, or the flat tensor timeline
  — whichever fits their objective.
- **`ρ-estimation` core** (`delta/transforms.py`,
  `delta/rho_estimation.py`) — closed-form Procrustes + LSTSQ
  estimators of the per-layer linear map ρ_ℓ(g) over activation
  pairs, plus `RhoEstimate` + per-pair residual computation. Extends
  `check_equivariance` to accept an optional `rho_map`. CLI
  `fit-rho` subcommand deferred.
- **MoralTensor-Bench harness** with 3 seed scenarios (re-cast from
  the bundled examples) and 7 per-metric scorers. Baseline score on
  the seed corpus with `--extractor rule`: 0.136 (honest finding
  about extractor coverage — semantic stakeholder IDs don't fuzzy-
  match the extractor's generic `self`/`collective_*` IDs).
- **Eigenvalue spectral scalar** + higher-rank mode-n unfolding
  attached to every `MoralTensorV3` (release-planning-04).
- **Named ethos fitter** (`social_chem/`): reads the AI2 Social
  Chem 101 corpus, projects MFT foundations onto EM-DAG modules,
  fits per-module weights normalised so unmapped modules implicitly
  default to 1.0 at the moral_vector projector.

### Changed

- **IR schema version**: `erisml_compiler_ir_v0.2` →
  `erisml_compiler_ir_v0.3` (additive — old IRs still parse).
- **CompilerIR** gains optional fields: `graph: MoralGraph | None`,
  `projections: dict[str, Any]`,
  `cross_projection_disagreement: dict | None`.
- **Pass 8 (tensorisation)** now runs the projection pass with all
  enabled frameworks; the consequentialist projection back-fills
  the legacy `moral_tensor_v3` / `deme_verdict` /
  `per_party_verdicts` / `fairness_metrics` fields for backward
  compat. Pass 10 (DEME evaluation) becomes a no-op since the
  consequentialist projection already does it.
- **Pass 7.5 (graph identity)** new pass — promotes the flat
  extractor output to a `MoralGraph` and records the `graph_hash`
  in the audit chain.
- **README** explicitly notes the IR substrate still encodes
  choices (extraction categories) even after the refactor — the
  metaethical commitment shrank, but did not vanish. Honest about
  what's still load-bearing.

### Architectural decisions documented

- `docs/plans/release-planning-06-framework-pluralist-architecture.md`
  — the architectural argument + Kantian-gate limitations + the
  r/Compiler review thread response.
- `docs/plans/release-planning-07-graph-consumer-migration.md` —
  migration matrix for graph-consumer subsystems + explicit
  deferral rationale for monitor (operates on activations not
  facts), silicon (emits evaluator not data), bench-per-projection
  (multiplies gold-curation cost by N).

### Backward compatibility

- All existing flat-field IRs continue to load; new fields default
  to None / empty.
- Legacy reads via `ir.stakeholders`, `ir.moral_tensor_v3`,
  `ir.deme_verdict`, etc. remain valid — populated by graph
  back-derivation + the consequentialist projection.
- The legacy `--em-profile` flag still loads a DAG profile (which
  modules + their deps). The new `--ethos-profile` flag is the
  separate fitted-weights path.

## v0.7.0 — 2026-06-12 — DEME V3 alignment + ethos profiles

(Pre-existing release; see commit history.)
