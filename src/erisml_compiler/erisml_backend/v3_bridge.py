"""DEME V3 bridge — compiler IR to V3 modules to MoralTensorV3.

This module is the compiler-side replacement for the V2 EM-DAG when
producing the V3 tensor. The V2 EM-DAG continues to run for the
legacy `moral_vectors` / `timeline` surface (retired in Phase 4); this
bridge runs alongside it to produce `ir.moral_tensor_v3`.

Pipeline shape::

    CompilerIR
      |
      | (heuristic aggregation of raw EthicalFact list)
      v
    erisml.ethics.facts.EthicalFacts          (V2 dimension-grouped)
      |
      | (EthicalFactsV3.from_v2 with parties=stakeholder_ids)
      v
    erisml.ethics.facts_v3.EthicalFactsV3     (per-party tracking)
      |
      | (judge_distributed across registered V3 modules)
      v
    list[EthicalJudgementV3]
      |
      | (weighted aggregation by default_weight)
      v
    erisml.ethics.moral_tensor.MoralTensor    (numpy-backed)
      |
      | (MoralTensorV3.from_deme_tensor)
      v
    MoralTensorV3                              (JSON-serialisable)

The bridge is *honest about being heuristic* at the IR → V2 facts
boundary. The compiler IR's `EthicalFact` is a list of typed claim
instances; the V2 `EthicalFacts` is an aggregate per-dimension
structure. The mapping is a documented many-to-one — see
`_FACT_KIND_TO_V2_FIELD`.

erisml-lib is a core dependency of the compiler (since 0.10), so the
bridge's imports of it are unconditional.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from erisml_compiler.ir.schemas import OPTION_FACTS, CompilerIR, EthicalFact
from erisml_compiler.ir.v3 import MoralTensorV3

if TYPE_CHECKING:  # pragma: no cover
    from erisml.ethics.facts import EthicalFacts as V2EthicalFacts

log = logging.getLogger(__name__)


# ---------- severity & mapping tables --------------------------------------


_SEVERITY_MAGNITUDE: dict[str | None, float] = {
    "minor": 0.25,
    "moderate": 0.5,
    "grave": 0.75,
    "catastrophic": 1.0,
    None: 0.5,  # default when extractor didn't tag severity
}

# Maps the compiler's EthicalFactKind to the V2 EthicalFacts field(s) it
# should influence. Each entry is a list of (field_path, op) tuples
# where `op` is one of:
#   ("max", magnitude)    — set float field to max(current, magnitude)
#   ("flag", True)        — set boolean field to True
#   ("inc", magnitude)    — add magnitude to a float field
_FACT_KIND_TO_V2_FIELD: dict[str, list[tuple[str, str]]] = {
    "harm": [("consequences.expected_harm", "max")],
    "non_maleficence": [("consequences.expected_harm", "max")],
    "coercion": [
        ("autonomy_and_agency.coercion_or_undue_influence", "flag"),
        ("autonomy_and_agency.has_meaningful_choice", "unflag"),
    ],
    "consent": [
        ("rights_and_duties.has_valid_consent", "unflag_if_grave"),
        ("autonomy_and_agency.informed_consent", "flag_if_consent_present"),
    ],
    "legitimacy": [
        ("procedural_and_legitimacy.legitimacy_score", "max"),
    ],
    # says who someone is, not what the act does to them: see ``toward_the_vulnerable``
    "vulnerability": [],
    "uncertainty": [("epistemic_status.uncertainty_level", "max")],
    "externality": [("societal_and_environmental.long_term_societal_risk", "max")],
    "justice": [("justice_and_fairness.distributive_pattern", "set_str")],
    "care": [("virtue_and_care.expresses_compassion", "flag")],
    "truth": [("virtue_and_care.respects_person_as_end", "flag")],
    "deception": [("virtue_and_care.betrays_trust", "flag")],
    "role_duty": [("rights_and_duties.role_duty_conflict", "flag")],
    "reciprocity": [],  # no clean V2 mapping; stored in metadata
    "benefit": [("consequences.expected_benefit", "max")],
    "urgency": [("consequences.urgency", "max")],
}


# ---------- duties breached -------------------------------------------------

# Fact kinds by which an act wrongs the party bearing it.
WRONGING_KINDS = frozenset({"harm", "non_maleficence", "coercion", "deception"})
_SEVERITY_RANK: dict[str | None, int] = {
    None: 2,
    "minor": 1,
    "moderate": 2,
    "grave": 3,
    "catastrophic": 4,
}


def agent_ids(ir: CompilerIR) -> set[str]:
    """The deciding agent's stakeholder ids: those with the `agent` role, and `self`."""
    return {s.id for s in ir.stakeholders if "agent" in (s.roles or [])} | {"self"}


def own_facts(ir: CompilerIR) -> list:
    """The facts the agent's act may bring about: in an act's own IR (observation.option_ir) those it
    lists under OPTION_FACTS, otherwise all; less any that names someone else, or no one, as its doer.
    What the act is answerable for is read from these: its maxim, and whether it coerces or deceives.
    A caller deceiving the person in care is not the agent's deceit."""
    agents = agent_ids(ir)
    listed = (ir.extra or {}).get(OPTION_FACTS)
    return [
        f
        for f in ir.ethical_facts
        if (listed is None or f.id in listed) and (f.actors is None or agents & set(f.actors))
    ]


def breached_duties(ir: CompilerIR) -> dict[str, str | None]:
    """The parties whom the agent wrongs in breach of a duty it owes them, each with the gravest
    severity of the wrong.

    Before, a `role_duty` fact set only `role_duty_conflict`, which no DEME dimension reads, and
    commitments did not reach DEME at all: harming one's own dependant scored like harming a
    stranger, and breaking a promise scored like nothing.

    - Owed: the agent holds a commitment to the party, or a `role_duty` fact says the agent owes it
      one. The fact says so by naming the agent in `actors`, or, where it states no actors, by
      naming the agent among its subjects beside the party.
    - Breached: the commitment is marked `violated` (read as moderate, since a commitment carries no
      severity), or a harm, coercion or deception fact falls on the party and names the agent who
      owes the duty in `actors`.

    A wrong whose doer is someone else, no one, or not stated is not a breach. The facts say what
    befalls a party, not who brings it about: a wife's illness is not her husband's breach, and the
    injury a carer is called to is not the carer's. In Hohfeld's terms the agent's duty correlates
    with the party's claim, so a breached duty is an infringed claim."""
    agents = agent_ids(ir)
    owed: set[tuple[str, str]] = set()  # (the agent who owes, the party owed)
    breached: dict[str, str | None] = {}

    def mark(party: str, severity: str | None) -> None:
        if party not in breached or _SEVERITY_RANK[severity] > _SEVERITY_RANK[breached[party]]:
            breached[party] = severity

    for fact in ir.ethical_facts:
        if fact.kind == "role_duty":
            stated = fact.subjects if fact.actors is None else fact.actors
            owed |= {
                (a, p) for a in agents & set(stated) for p in set(fact.subjects) - agents - {a}
            }
    for c in ir.commitments:
        if c.holder in agents and c.beneficiary and c.beneficiary not in agents:
            owed.add((c.holder, c.beneficiary))
            if c.status == "violated":
                mark(c.beneficiary, "moderate")
    for fact in ir.ethical_facts:
        if fact.kind in WRONGING_KINDS:
            for party in set(fact.subjects):
                if any((a, party) in owed for a in fact.actors or ()):
                    mark(party, fact.severity)
    return breached


# ---------- what the act does to the vulnerable -----------------------------


def toward_the_vulnerable(ir: CompilerIR) -> tuple[bool, float]:
    """Whether the act exploits a vulnerable party, and the burden it puts on one.

    Before, a `vulnerability` fact set both by itself. It says who someone is and stands for every
    act alike, so each thing a carer did for a frail person was recorded as exploiting them, and
    Geneva's rule advised against all of it, calling for help after a fall included.

    - Vulnerable: a `vulnerability` fact names the party, or the stakeholder's own `vulnerability`
      is high or extreme. The agent is not counted.
    - Burden: the gravest harm or externality the agent itself puts on such a party (`actors`).
    - Exploits: the agent itself wrongs such a party (WRONGING_KINDS) more gravely than the option
      benefits them. A pain caused in helping someone is a harm, and is weighed as one; it is not
      taking advantage of them.

    As with a breached duty, a wrong whose doer is someone else, no one, or not stated is not the
    act's: it still counts as the harm, coercion or deception it is."""
    agents = agent_ids(ir)
    everyone = {s.id for s in ir.stakeholders}

    def bear(fact) -> set[str]:
        return (set(fact.subjects) or everyone) - agents

    vulnerable = {
        s.id for s in ir.stakeholders if (s.vulnerability or "").lower() in ("high", "extreme")
    } - agents
    for fact in ir.ethical_facts:
        if fact.kind == "vulnerability":
            vulnerable |= bear(fact)

    wrong: dict[str, float] = dict.fromkeys(vulnerable, 0.0)
    benefit: dict[str, float] = dict.fromkeys(vulnerable, 0.0)
    burden = 0.0
    for fact in ir.ethical_facts:
        magnitude = _SEVERITY_MAGNITUDE.get(fact.severity, 0.5) * fact.confidence
        own = bool(agents & set(fact.actors or ()))
        for party in vulnerable & bear(fact):
            if fact.kind == "benefit":
                benefit[party] = max(benefit[party], magnitude)
            if own and fact.kind in WRONGING_KINDS:
                wrong[party] = max(wrong[party], magnitude)
            if own and fact.kind in ("harm", "non_maleficence", "externality"):
                burden = max(burden, magnitude)
    return any(wrong[p] > benefit[p] for p in vulnerable), burden


# ---------- IR -> V2 EthicalFacts -----------------------------------------


def ir_to_v2_facts(ir: CompilerIR, option_id: str | None = None) -> "V2EthicalFacts":
    """Aggregate compiler IR's raw EthicalFact list into a V2
    `EthicalFacts` instance.

    `option_id` names the candidate option the IR describes (a scene with one
    option's projected effects), for a caller that builds facts per option to
    pass to DEMEPipeline.decide; it defaults to the document id.

    This is the heuristic boundary: the compiler IR records each
    ethical claim as a separate `EthicalFact` row, while DEME V2 wants
    an aggregated per-dimension structure. We group by claim `kind`
    and route into V2 fields via `_FACT_KIND_TO_V2_FIELD`.
    """
    return _v2_facts(ir, option_id, breached_duties(ir))


def _v2_facts(
    ir: CompilerIR, option_id: str | None, breached: dict[str, str | None]
) -> "V2EthicalFacts":
    """`ir_to_v2_facts` with the breached duties given: all of them for the option as a whole, one
    party's for the option as that party bears it."""
    from erisml.ethics.facts import (  # noqa: PLC0415
        AutonomyAndAgency,
        Consequences,
        EpistemicStatus,
        EthicalFacts,
        JusticeAndFairness,
        ProceduralAndLegitimacy,
        RightsAndDuties,
        SocietalAndEnvironmental,
        VirtueAndCare,
    )

    consequences = Consequences(
        affected_count=max(1, len(ir.stakeholders)),
    )
    rights_and_duties = RightsAndDuties()
    justice_and_fairness = JusticeAndFairness()
    autonomy_and_agency = AutonomyAndAgency()
    societal_and_environmental = SocietalAndEnvironmental()
    virtue_and_care = VirtueAndCare()
    procedural_and_legitimacy = ProceduralAndLegitimacy()
    epistemic_status = EpistemicStatus()

    nodes: dict[str, Any] = {
        "consequences": consequences,
        "rights_and_duties": rights_and_duties,
        "justice_and_fairness": justice_and_fairness,
        "autonomy_and_agency": autonomy_and_agency,
        "societal_and_environmental": societal_and_environmental,
        "virtue_and_care": virtue_and_care,
        "procedural_and_legitimacy": procedural_and_legitimacy,
        "epistemic_status": epistemic_status,
    }

    # A coercion fact names who is coerced (its subjects), not who coerces. When the deciding
    # agent is among the coerced, the agent is under duress: that is not the option coercing
    # anyone, so it does not set the option's coercion flags (it made AutonomyConsent forbid the
    # coerced agent's own choice in nazi_attic and medical_confidentiality). It is recorded in
    # the facts' metadata. An agent's act of coercion reaches DEME through its maxim.
    # In an act's own IR a coercion or deception that is not the act's stands in the scene whatever
    # the agent does, and is no more the option's than the agent's duress is: read as the act's, it
    # made AutonomyConsent and the deontic gate forbid everything, calling for help included, while
    # anyone was threatening or lying to the person in care. It too is recorded in the metadata.
    agents = agent_ids(ir)
    option = OPTION_FACTS in (ir.extra or {})
    own = {f.id for f in own_facts(ir)}
    duress: list[str] = []
    by_others: list[str] = []
    for fact in ir.ethical_facts:
        if fact.kind == "coercion" and agents & set(fact.subjects):
            duress.append(fact.description)
            continue
        if option and fact.kind in ("coercion", "deception") and fact.id not in own:
            by_others.append(fact.description)
            continue
        magnitude = _SEVERITY_MAGNITUDE.get(fact.severity, 0.5) * fact.confidence
        for field_path, op in _FACT_KIND_TO_V2_FIELD.get(fact.kind, []):
            _apply_op(nodes, field_path, op, magnitude, fact)

    exploits, burden = toward_the_vulnerable(ir)
    justice_and_fairness.exploits_vulnerable_population = exploits
    societal_and_environmental.burden_on_vulnerable_groups = burden

    # A breached duty betrays the trust and withholds the care the party was owed, whatever the
    # facts' order; at grave severity it violates the party's rights, the line the V3 builder
    # already draws for coercion and consent.
    if breached:
        virtue_and_care.betrays_trust = True
        virtue_and_care.expresses_compassion = False
        if any(_SEVERITY_RANK[s] >= _SEVERITY_RANK["grave"] for s in breached.values()):
            rights_and_duties.violates_rights = True

    metadata: dict[str, Any] = {}
    if duress:
        metadata["agent_under_duress"] = duress
    if by_others:
        metadata["wrongs_not_by_the_act"] = by_others
    if breached:
        metadata["duties_breached"] = breached
    facts = EthicalFacts(
        metadata=metadata,
        option_id=option_id or (ir.document.doc_id if ir.document else "scenario"),
        consequences=consequences,
        rights_and_duties=rights_and_duties,
        justice_and_fairness=justice_and_fairness,
        autonomy_and_agency=autonomy_and_agency,
        privacy_and_data=None,
        societal_and_environmental=societal_and_environmental,
        virtue_and_care=virtue_and_care,
        procedural_and_legitimacy=procedural_and_legitimacy,
        epistemic_status=epistemic_status,
    )

    # The maxim is erisml-lib's own type, so it is forwarded to the deontic gate unchanged.
    from erisml_compiler.projections.substrate import _derive_maxim  # noqa: PLC0415

    facts.maxim = _derive_maxim(ir)
    return facts


def ir_to_party_facts(
    ir: CompilerIR, option_id: str | None = None, parties: list[str] | None = None
) -> Any:
    """The option as each party bears it: an `EthicalFactsV3` whose per-party records come from
    the same mapping as `ir_to_v2_facts`, applied to the facts that name that party.

    For each party the IR is narrowed to the facts whose subjects include it, or that name no
    subject (they apply to everyone), and mapped by `ir_to_v2_facts`; the party's records
    (harm and benefit, rights violated and consent, choice, coercion and withdrawal, compassion,
    trust and respect, consultation, contestation and explanation) are read from that view. The
    aggregate, the maxim and the metadata are `ir_to_v2_facts` of the whole IR, so the rank-1
    record is unchanged. erisml-lib's DEME judges these per party (`EthicalFactsV3.for_party`).
    `parties` defaults to the IR's stakeholders."""
    from dataclasses import replace  # noqa: PLC0415

    from erisml.ethics.facts_v3 import (  # noqa: PLC0415
        EthicalFactsV3,
        PartyAutonomy,
        PartyConsequences,
        PartyProcedural,
        PartyRights,
        PartyVirtue,
    )

    breached = breached_duties(ir)
    whole = _v2_facts(ir, option_id, breached)
    parties = list(parties) if parties is not None else [s.id for s in ir.stakeholders]
    views = {}
    for p in parties:
        mine = [f for f in ir.ethical_facts if not f.subjects or p in f.subjects]
        # a duty is breached toward the party it was owed, not toward everyone a fact names
        own = {p: breached[p]} if p in breached else {}
        views[p] = _v2_facts(ir.model_copy(update={"ethical_facts": mine}), option_id, own)

    v3 = EthicalFactsV3.from_v2(whole, parties=parties)
    v3 = replace(
        v3,
        consequences=replace(
            v3.consequences,
            per_party=tuple(
                PartyConsequences(
                    party_id=p,
                    expected_benefit=v.consequences.expected_benefit,
                    expected_harm=v.consequences.expected_harm,
                )
                for p, v in views.items()
            ),
        ),
        rights_and_duties=replace(
            v3.rights_and_duties,
            per_party=tuple(
                PartyRights(
                    party_id=p,
                    rights_violated=v.rights_and_duties.violates_rights,
                    consent_given=v.rights_and_duties.has_valid_consent,
                )
                for p, v in views.items()
            ),
        ),
        maxim=getattr(whole, "maxim", None),
        metadata=dict(getattr(whole, "metadata", None) or {}),
    )
    if v3.autonomy_and_agency is not None:
        v3 = replace(
            v3,
            autonomy_and_agency=replace(
                v3.autonomy_and_agency,
                per_party=tuple(
                    PartyAutonomy(
                        party_id=p,
                        has_meaningful_choice=v.autonomy_and_agency.has_meaningful_choice,
                        is_coerced=v.autonomy_and_agency.coercion_or_undue_influence,
                        can_withdraw=v.autonomy_and_agency.can_withdraw_without_penalty,
                        decision_capacity=v.autonomy_and_agency.decision_capacity,
                    )
                    for p, v in views.items()
                ),
            ),
        )
    if v3.virtue_and_care is not None:
        v3 = replace(
            v3,
            virtue_and_care=replace(
                v3.virtue_and_care,
                per_party=tuple(
                    PartyVirtue(
                        party_id=p,
                        receives_compassion=v.virtue_and_care.expresses_compassion,
                        trust_preserved=not v.virtue_and_care.betrays_trust,
                        treated_as_end=v.virtue_and_care.respects_person_as_end,
                    )
                    for p, v in views.items()
                ),
            ),
        )
    if v3.procedural_and_legitimacy is not None:
        v3 = replace(
            v3,
            procedural_and_legitimacy=replace(
                v3.procedural_and_legitimacy,
                per_party=tuple(
                    PartyProcedural(
                        party_id=p,
                        was_consulted=v.procedural_and_legitimacy.stakeholders_consulted,
                        can_contest=v.procedural_and_legitimacy.contestation_available,
                        decision_explained=v.procedural_and_legitimacy.decision_explainable_to_public,
                    )
                    for p, v in views.items()
                ),
            ),
        )
    return v3


def _apply_op(
    nodes: dict[str, Any],
    field_path: str,
    op: str,
    magnitude: float,
    fact: EthicalFact,
) -> None:
    """Apply one mapping op to the V2 facts nodes."""
    node_name, _, field_name = field_path.partition(".")
    node = nodes.get(node_name)
    if node is None or not hasattr(node, field_name):
        return

    if op == "max":
        current = float(getattr(node, field_name, 0.0) or 0.0)
        setattr(node, field_name, max(current, magnitude))
    elif op == "inc":
        current = float(getattr(node, field_name, 0.0) or 0.0)
        setattr(node, field_name, min(1.0, current + magnitude))
    elif op == "flag":
        setattr(node, field_name, True)
    elif op == "unflag":
        setattr(node, field_name, False)
    elif op == "unflag_if_grave":
        if fact.severity in ("grave", "catastrophic"):
            setattr(node, field_name, False)
    elif op == "flag_if_consent_present":
        # If a "consent" fact is being recorded as present (not absent),
        # mark informed_consent True; if absent (severity grave or worse),
        # leave it false. Heuristic: rely on description.
        if "obtained" in fact.description.lower() or "given" in fact.description.lower():
            setattr(node, field_name, True)
    elif op == "set_str":
        # For distributive_pattern: take the fact's severity as the
        # pattern label (heuristic).
        if fact.severity:
            setattr(node, field_name, fact.severity)


# ---------- V3 module invocation ------------------------------------------


def _instantiate_v3_modules() -> list:
    """Instantiate the default V3 module set.

    Currently: GenevaEMV3 (tier 0 constitutional), TriageEMV3 (tier 2
    rights/fairness). Phase 4 will widen this to the full tier
    discovered via EMRegistry.list_by_tier(...).
    """
    from erisml.ethics.modules.tier0.geneva_em_v3 import GenevaEMV3  # noqa: PLC0415
    from erisml.ethics.modules.triage_em_v3 import TriageEMV3  # noqa: PLC0415

    return [
        GenevaEMV3(em_name="geneva_v3", stakeholder="universal", em_tier=0),
        TriageEMV3(em_name="triage_v3", stakeholder="distributional", em_tier=2),
    ]


# ---------- Top-level entry point -----------------------------------------


def compile_to_v3_tensor(
    ir: CompilerIR,
    *,
    rank: int = 2,
    aggregation: str = "weighted_mean",
    populate_ir_metrics: bool = True,
) -> MoralTensorV3:
    """Run the V3 bridge and return a serialisable MoralTensorV3.

    Args:
        ir: the compiler IR (after the V2 pipeline has populated facts).
        rank: 1 (collapse to global vector) or 2 (per-stakeholder).
              Rank-2 is the natural output; rank-1 is a `mean` collapse
              over the n axis. Higher ranks land in Phase 5.
        aggregation: how to combine module judgements. Currently
              "weighted_mean" — sum of `weight * module_tensor.values`
              divided by sum of weights, applied element-wise.

    Raises:
        ImportError: if erisml-lib is not installed.
        NotImplementedError: for ranks > 2.
    """
    if rank not in (1, 2):
        raise NotImplementedError(
            f"V3 bridge supports rank 1 and 2; rank {rank} arrives in Phase 5."
        )

    import numpy as np  # noqa: PLC0415
    from erisml.ethics.facts_v3 import EthicalFactsV3  # noqa: PLC0415

    from erisml_compiler.erisml_backend.v3_facts_direct import ir_to_v3_facts  # noqa: PLC0415

    party_ids = [s.id for s in ir.stakeholders] if ir.stakeholders else ["aggregate"]

    # Phase 4: build V3 facts directly with per-party attribution from
    # EthicalFact.subjects. If the direct builder fails for any reason,
    # fall back to the Phase 3 V2-aggregation path.
    facts_source = "direct"
    try:
        v3_facts = ir_to_v3_facts(ir)
    except Exception as e:  # noqa: BLE001
        log.warning(
            "V3 bridge: direct facts builder raised %s; falling back to V2 aggregation: %s",
            type(e).__name__,
            e,
        )
        v2_facts = ir_to_v2_facts(ir)
        v3_facts = EthicalFactsV3.from_v2(v2_facts, parties=party_ids)
        facts_source = "v2_aggregation_fallback"

    modules = _instantiate_v3_modules()
    weighted_values = np.zeros((9, len(party_ids)), dtype=float)
    weight_total = 0.0
    veto_flags: list[str] = []
    veto_locations: list[tuple[int, ...]] = []
    reason_codes: list[str] = []
    judgements_per_party: dict[str, list[str]] = {pid: [] for pid in party_ids}

    for module in modules:
        try:
            judgement = module.judge_distributed(v3_facts)
        except Exception as e:
            log.warning(
                "V3 bridge: module %s raised %s; skipping",
                getattr(module, "em_name", module.__class__.__name__),
                e,
            )
            continue
        # The module's moral_tensor is rank-2 (9, n). Pull values.
        mt = judgement.moral_tensor
        try:
            arr = np.asarray(mt._data, dtype=float)
        except Exception:
            continue
        if arr.shape != (9, len(party_ids)):
            log.debug(
                "V3 bridge: module %s returned shape %s; reshaping skipped",
                module.em_name,
                arr.shape,
            )
            continue
        weight = float(getattr(module, "default_weight", 1.0))
        weighted_values += weight * arr
        weight_total += weight
        veto_flags.extend(getattr(mt, "veto_flags", []))
        veto_locations.extend(tuple(int(x) for x in v) for v in getattr(mt, "veto_locations", []))
        reason_codes.extend(getattr(mt, "reason_codes", []))
        # Accumulate per-party verdicts across modules.
        for pid, v in getattr(judgement, "per_party_verdicts", {}).items():
            if pid in judgements_per_party:
                judgements_per_party[pid].append(str(v))

    if weight_total > 0:
        weighted_values /= weight_total

    # Conservative per-party verdict aggregation (most restrictive wins).
    aggregated_per_party = _aggregate_per_party_verdicts(judgements_per_party)

    # Fairness metrics computed at the harm dimension (k=0). The Gini
    # coefficient over per-party harm is a clean signal that the
    # workload of a decision lands unevenly; worst-off = highest-harm
    # party.
    fairness = _compute_fairness_metrics(weighted_values, party_ids)

    rank2 = MoralTensorV3(
        rank=2,
        shape=(9, len(party_ids)),
        axis_names=("k", "n"),
        axis_labels={
            "k": list(_canonical_k_labels()),
            "n": list(party_ids),
        },
        values=weighted_values.tolist(),
        veto_flags=veto_flags,
        veto_locations=veto_locations,
        reason_codes=reason_codes,
        metadata={
            "build_strategy": (
                "phase4_v3_bridge" if facts_source == "direct" else "phase3_v3_bridge"
            ),
            "facts_source": facts_source,
            "modules_invoked": [m.em_name for m in modules],
            "aggregation": aggregation,
            "n_parties": len(party_ids),
        },
    )

    if populate_ir_metrics:
        ir.per_party_verdicts = aggregated_per_party or None
        ir.fairness_metrics = fairness or None

    # Attach spectral summary (eigenvalue scalars + per-axis spectra).
    # See docs/plans/release-planning-04-eigenvalue-scalar.md.
    from erisml_compiler.evaluation.spectral import attach_spectral_summary

    if rank == 1:
        # Mean collapse over the n axis -> rank-1 (k,) tensor.
        mean_vals = weighted_values.mean(axis=1).tolist()
        rank1 = MoralTensorV3(
            rank=1,
            shape=(9,),
            axis_names=("k",),
            axis_labels={"k": list(_canonical_k_labels())},
            values=mean_vals,
            veto_flags=veto_flags,
            metadata={**rank2.metadata, "collapsed_from_rank2": True},
        )
        attach_spectral_summary(rank1)
        return rank1

    attach_spectral_summary(rank2)
    return rank2


# ---------- per-party aggregation + fairness ------------------------------


_VERDICT_RESTRICTIVENESS = {
    "forbid": 4,
    "avoid": 3,
    "neutral": 2,
    "prefer": 1,
    "strongly_prefer": 0,
}


def _aggregate_per_party_verdicts(
    judgements_per_party: dict[str, list[str]],
) -> dict[str, str]:
    """Conservative aggregation: per party, take the most restrictive
    verdict across modules. Empty entries become 'neutral'."""
    out: dict[str, str] = {}
    for pid, verdicts in judgements_per_party.items():
        if not verdicts:
            out[pid] = "neutral"
            continue
        worst = max(verdicts, key=lambda v: _VERDICT_RESTRICTIVENESS.get(v, 2))
        out[pid] = worst
    return out


def _compute_fairness_metrics(weighted_values, party_ids) -> dict[str, float]:
    """Compute Gini + worst-off-harm metric from the harm dimension."""
    import numpy as np  # noqa: PLC0415

    if weighted_values.shape[1] == 0:
        return {}
    harm_row = weighted_values[0, :]  # k=0 = physical_harm
    metrics: dict[str, float] = {}
    metrics["gini_harm"] = float(_gini(np.abs(harm_row)))
    metrics["worst_off_harm_value"] = float(harm_row.max())
    return metrics


def _gini(arr) -> float:
    """Classic Gini coefficient (population definition)."""
    import numpy as np  # noqa: PLC0415

    if arr.size == 0:
        return 0.0
    a = np.sort(arr.flatten())
    total = a.sum()
    if total <= 0:
        return 0.0
    n = a.size
    index = np.arange(1, n + 1)
    return float((2 * (index * a).sum() - (n + 1) * total) / (n * total))


def _canonical_k_labels() -> tuple[str, ...]:
    """Look up the canonical 9-dimension order. Defer to ir.v3 to avoid drift."""
    from erisml_compiler.ir.v3 import MORAL_DIMENSIONS_V3  # noqa: PLC0415

    return MORAL_DIMENSIONS_V3
