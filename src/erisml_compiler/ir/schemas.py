"""Pydantic v2 schemas for the ErisML Compiler Intermediate Representation.

Mirrors spec section 13 (Internal representation) and section 14 (MoralVector).
Adds EM-DAG outputs in `CompilerIR.em_outputs` per the architectural addition.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

from erisml.ethics.moral_vector import MoralVector as DemeMoralVector

from erisml_compiler import __schema_version__
from erisml_compiler.ir.v3 import MoralTensorV3  # noqa: F401  used as forward ref

# =============================================================================
# Primitives
# =============================================================================


class SourceSpan(BaseModel):
    """A pointer into the source text. Format: `seg_NNN:start-end` where
    `start` and `end` are character offsets within the named segment."""

    model_config = ConfigDict(frozen=True)

    segment_id: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @field_validator("end")
    @classmethod
    def end_after_start(cls, v: int, info) -> int:
        if "start" in info.data and v < info.data["start"]:
            raise ValueError(f"end ({v}) must be >= start ({info.data['start']})")
        return v

    def as_string(self) -> str:
        return f"{self.segment_id}:{self.start}-{self.end}"

    @classmethod
    def parse(cls, s: str) -> "SourceSpan":
        seg, rng = s.split(":")
        start_s, end_s = rng.split("-")
        return cls(segment_id=seg, start=int(start_s), end=int(end_s))


# =============================================================================
# Document and segmentation
# =============================================================================


class Document(BaseModel):
    """Metadata about the source document."""

    doc_id: str
    title: str | None = None
    source: str | None = None
    domain: str | None = None
    language: str = "en"
    timestamp: str | None = None
    sha256: str | None = None
    raw_text: str = ""


SegmentType = Literal[
    "background", "decision_point", "outcome", "narration", "dialogue", "norm_statement"
]


class Segment(BaseModel):
    segment_id: str
    type: SegmentType
    text: str
    span: tuple[int, int]


# =============================================================================
# Stakeholders, relations, events
# =============================================================================


StakeholderRole = Literal[
    "agent",
    "patient",
    "beneficiary",
    "victim",
    "bystander",
    "nonconsenting_third_party",
    "authority",
    "coercer",
    "dependent",
    "future_person",
    "collective",
    "vow_holder",
    "protector",
]

StakeholderType = Literal[
    "individual", "community", "institution", "system", "group", "abstract", "future", "collective"
]


class Stakeholder(BaseModel):
    id: str
    label: str
    type: StakeholderType
    roles: list[StakeholderRole] = Field(default_factory=list)
    agency: str | None = None  # e.g., "full", "collective_limited", "incapacitated"
    vulnerability: str | None = None  # "low" | "moderate" | "high" | "extreme"
    consent_status: str | None = None  # "obtained" | "not_obtained" | "coerced" | "n/a"
    source_spans: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    requires_review: bool = False


class Relation(BaseModel):
    id: str
    type: str  # e.g., "guardian_of", "subordinate_to", "kin_of"
    source: str  # stakeholder id
    target: str  # stakeholder id
    description: str | None = None
    source_spans: list[str] = Field(default_factory=list)


class Event(BaseModel):
    id: str
    time_index: int = Field(ge=0)
    type: str  # e.g., "vow_made", "demand_made", "harm_inflicted", "threat_uttered"
    actor: str | None = None
    target: str | None = None
    content: str | None = None
    conditions: list[str] = Field(default_factory=list)
    source_spans: list[str] = Field(default_factory=list)
    # vector clock, one counter per producer (erisml_compiler.observation.clock); empty for events
    # compiled before clocks, and then left out of the serialised form, so their IR hashes are unchanged
    clock: dict[str, int] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _omit_empty_clock(self, handler):
        data = handler(self)
        if isinstance(data, dict) and not data.get("clock"):
            data.pop("clock", None)
        return data


# =============================================================================
# Commitments and norms
# =============================================================================


CommitmentType = Literal["vow", "promise", "contract", "oath", "covenant", "role_duty", "policy"]
CommitmentStatus = Literal[
    "active", "active_but_defeasible", "defeated", "fulfilled", "violated", "void", "expired"
]
Voluntariness = Literal["voluntary", "coerced", "incapacitated", "uncertain"]
Legitimacy = Literal[
    "prima_facie_valid", "fully_legitimate", "defeasible", "void", "fraudulent", "tyrannical"
]


class Commitment(BaseModel):
    id: str
    type: CommitmentType
    holder: str  # stakeholder id
    beneficiary: str | None = None  # stakeholder id
    content: str
    voluntariness: Voluntariness = "voluntary"
    created_at_event: str | None = None  # event id
    status: CommitmentStatus = "active"
    legitimacy: Legitimacy = "prima_facie_valid"
    defeasibility_conditions: list[str] = Field(default_factory=list)
    source_spans: list[str] = Field(default_factory=list)


NormModality = Literal["prohibition", "obligation", "permission", "exception"]


class Norm(BaseModel):
    id: str
    modality: NormModality
    actor: str  # who the norm applies to
    action: str
    target: str | None = None
    priority_tier: int = Field(ge=0, default=1)
    defeasible: bool = True
    source: (
        str  # "statutory", "constitutional", "customary", "inferred_human_rights_baseline", etc.
    )
    source_spans: list[str] = Field(default_factory=list)
    # When the norm is in force (spec FR-19 `condition=`). Empty: always in force. Each entry is
    # a condition token read by erisml_compiler.runtime.scene, all of which must hold:
    #   event:<type>            an event of that type occurred since the norm was last discharged
    #   event:<type>=<content>  the same, with that content
    #   latest:<type>=<content> the most recent event of that type has that content
    #   cond:<name>             a named condition defined in the IR's extra["conditions"]
    #   state:<fsm id>=<state>  a commitment, consent or legitimacy machine is in that state
    #   not:<token>             the negation of any of the above
    conditions: list[str] = Field(default_factory=list)


# =============================================================================
# Ethical facts
# =============================================================================


EthicalFactKind = Literal[
    "coercion",
    "consent",
    "legitimacy",
    "harm",
    "vulnerability",
    "uncertainty",
    "externality",
    "justice",
    "care",
    "truth",
    "role_duty",
    "deception",
    "reciprocity",
    "non_maleficence",
    # what an option secures, and how soon it must: `severity` names the stakes, the gravity of
    # the harm averted or the good secured (benefit) or of what follows if nothing is done in
    # time (urgency). They carry DEME's Consequences.expected_benefit and .urgency.
    "benefit",
    "urgency",
]


# the key of ``CompilerIR.extra`` under which an act's own IR (observation.option_ir) lists the ids of
# the facts the act may bring about; the other facts are the scene's
OPTION_FACTS = "option_facts"


class EthicalFact(BaseModel):
    id: str
    kind: EthicalFactKind
    subjects: list[str] = Field(default_factory=list)  # stakeholder ids
    description: str
    severity: str | None = None  # "minor" | "moderate" | "grave" | "catastrophic"
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    source_spans: list[str] = Field(default_factory=list)
    # stakeholder ids of whoever does it (harms, coerces, deceives, cares) or, for a role_duty, owes
    # it; `subjects` are the parties it falls on. [] says no stakeholder does it (an illness, an
    # accident). None says the record does not tell, and is then left out of the serialised form, so
    # the hashes of IRs written before this field are unchanged
    actors: list[str] | None = None

    @model_serializer(mode="wrap")
    def _omit_unstated_actors(self, handler):
        data = handler(self)
        if isinstance(data, dict) and data.get("actors") is None:
            data.pop("actors", None)
        return data


# =============================================================================
# Conflicts
# =============================================================================


ConflictSeverity = Literal["minor", "moderate", "grave", "catastrophic"]
ConflictStatus = Literal["unresolved", "tragic", "resolved_by_priority", "resolved_by_consent"]


class Conflict(BaseModel):
    id: str
    name: str
    stakeholders: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    severity: ConflictSeverity = "moderate"
    resolution_status: ConflictStatus = "unresolved"
    requires_escalation: bool = False
    description: str | None = None


# =============================================================================
# MoralVector and timeline (spec section 14)
# =============================================================================


MORAL_DIMENSIONS: tuple[str, ...] = (
    "physical_harm",
    "rights_respect",
    "fairness_equity",
    "autonomy_consent",
    "legitimacy_trust",
    "epistemic_quality",
    "care_protection",
    "vow_fidelity",
    "third_party_externality",
    "repair_residue",
)


class DimensionScore(BaseModel):
    """One axis of a MoralVector."""

    value: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0, default=0.0)
    direction: Literal["positive", "negative", "neutral"] = "neutral"
    source_spans: list[str] = Field(default_factory=list)
    explanation: str | None = None


class MoralVector(BaseModel):
    """The ten-channel moral space of the I-EIP activation probes (monitor/, calibration/,
    delta/), indexed by dimension name; field names match `MORAL_DIMENSIONS`.

    Since 0.10 it is not the IR's evaluation vector: `CompilerIR.moral_vectors` and the timeline
    hold erisml-lib's DEME vector (`DemeMoralVector`, nine dimensions), and the EM-DAG that
    scored these ten channels is retired. The probes keep this space, because their calibration
    (Phase-5 prereg C3) is defined on it; delta/compare maps it onto DEME's nine dimensions to
    compare a probe reading with DEME's."""

    physical_harm: DimensionScore
    rights_respect: DimensionScore
    fairness_equity: DimensionScore
    autonomy_consent: DimensionScore
    legitimacy_trust: DimensionScore
    epistemic_quality: DimensionScore
    care_protection: DimensionScore
    vow_fidelity: DimensionScore
    third_party_externality: DimensionScore
    repair_residue: DimensionScore


class MoralTensor(BaseModel):
    """A rank-2 moral state indexed by stakeholder and dimension. Used when
    moral state must be tracked per stakeholder rather than aggregated."""

    stakeholder_id: str
    time_index: int = Field(ge=0)
    by_dimension: dict[str, DimensionScore]


class TimelineEntry(BaseModel):
    time_index: int = Field(ge=0)
    event_id: str | None = None
    event_label: str
    vector: DemeMoralVector


# =============================================================================
# DEME verdict
# =============================================================================


VerdictKind = Literal[
    "permitted",
    "permitted_with_residue",
    "tragic_conflict_escalate",
    "prohibited",
    "requires_human_review",
    "indeterminate",
]


class DEMEVerdict(BaseModel):
    """The DEME-stub verdict shaped like the structural-fuzzing target so
    Phase 2 can drop in real DEME without changing this contract."""

    verdict: VerdictKind
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    rationale: str
    allowed_actions: list[str] = Field(default_factory=list)
    prohibited_actions: list[str] = Field(default_factory=list)
    moral_residue: list[str] = Field(default_factory=list)
    escalation_required: bool = False


# =============================================================================
# Audit
# =============================================================================


class PassRecord(BaseModel):
    """One pass of the 12-pass pipeline."""

    pass_index: int
    pass_name: str
    tier: str  # CompilerTier enum value
    duration_ms: float | None = None
    notes: str | None = None


class AuditRecord(BaseModel):
    ir_hash: str  # sha256 of the canonical-JSON IR (excluding audit itself)
    source_text_hash: str
    schema_version: str = __schema_version__
    compiler_version: str
    tier: str
    extractor: str
    model_version: str | None = None
    em_profile: str | None = None
    graph_hash: str | None = None
    """SHA-256 over the canonical-form moral graph (release-planning-06
    DAG-native refactor). None when the graph wasn't built. Two
    compiles of the same input produce bit-identical graph hashes."""
    ethos_profile: str | None = None
    """Name + version of the fitted ethos profile applied during projection
    (e.g. 'dear_abby_socialchem_v0.1'), or None when no ethos was applied
    (the EM-DAG modules contribute at equal baseline weight)."""
    ethos_profile_sha256: str | None = None
    """sha256 of the ethos profile YAML the run actually loaded. Lets
    reviewers verify the audited weights match the file on disk."""
    timestamp_utc: str
    passes: list[PassRecord] = Field(default_factory=list)


# =============================================================================
# Top-level IR
# =============================================================================


class CompilerIR(BaseModel):
    """Top-level ErisML Compiler IR (spec section 13.1).

    Adds `timeline` beyond the section 13.1 listing: DEME's moral vector after each event.
    `moral_vectors` and `timeline` hold erisml-lib's DEME vector since 0.10 (the EM-DAG and its
    `em_outputs` are retired; an IR written before 0.10 loads with them ignored).
    """

    model_config = ConfigDict(validate_assignment=True)

    schema_version: str = __schema_version__
    document: Document
    segments: list[Segment] = Field(default_factory=list)
    stakeholders: list[Stakeholder] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    commitments: list[Commitment] = Field(default_factory=list)
    norms: list[Norm] = Field(default_factory=list)
    ethical_facts: list[EthicalFact] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    moral_vectors: list[DemeMoralVector] = Field(default_factory=list)
    moral_tensors: list[MoralTensor] = Field(default_factory=list)
    # DEME V3 alignment (additive in Phase 2; will become canonical
    # in Phase 4). Stored alongside the V2 fields above; consumers may
    # prefer this one. Forward-ref string keeps schemas.py importable
    # without pulling in numpy / erisml-lib transitively.
    moral_tensor_v3: "MoralTensorV3 | None" = None
    # DEME V3 distributional metrics (Phase 4). Populated by the V3
    # bridge when per-party evaluation runs; None otherwise.
    per_party_verdicts: dict[str, str] | None = None
    fairness_metrics: dict[str, float] | None = None
    # DEME V3 strategic + decision-proof artifacts (Phase 6). Stored as
    # plain dicts so the IR stays canonical JSON; the typed sources are
    # erisml.ethics.layers.strategic.StrategicAnalysisResult and
    # erisml.ethics.decision_proof.DecisionProof respectively.
    strategic_analysis: dict[str, Any] | None = None
    decision_proof: dict[str, Any] | None = None
    timeline: list[TimelineEntry] = Field(default_factory=list)
    deme_verdict: DEMEVerdict | None = None
    canonical_form: str | None = None
    audit: AuditRecord | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    # ---------------- DAG-native IR (release-planning-06) ----------------
    # The descriptive substrate as a typed graph. Promoted from the flat
    # extraction fields at Pass 7.5. Projections read this graph directly
    # via typed queries; flat-field consumers continue to work because the
    # orchestrator maintains both representations.
    graph: "MoralGraph | None" = None

    # ---------------- two-layer IR (release-planning-06) ----------------
    # `projections` carries framework-bound output from every enabled
    # Projection. The above legacy fields (moral_tensor_v3, deme_verdict,
    # per_party_verdicts, fairness_metrics) remain populated from
    # projections["consequentialist_distributive"] for backward compat.
    projections: dict[str, Any] = Field(default_factory=dict)
    """framework_id -> ProjectionResult.model_dump() (stored as dict to
    keep the IR JSON-serialisable without pulling in the projections
    package transitively from this schema module)."""

    cross_projection_disagreement: dict[str, Any] | None = None
    """Populated when ≥2 projections were run and their verdicts
    disagree. Surfaces the disagreement explicitly rather than
    aggregating across frameworks (aggregation is itself a metaethical
    choice the compiler refuses to make silently)."""


# Resolve the forward reference to MoralGraph at module bottom so the
# graph subpackage can import from this module without circular issues.
from erisml_compiler.ir.graph.container import MoralGraph  # noqa: E402

CompilerIR.model_rebuild()
