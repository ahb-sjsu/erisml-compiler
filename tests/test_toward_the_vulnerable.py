"""Who someone is, and what an act does to them, are two facts.

Before, a `vulnerability` fact set DEME's "exploits a vulnerable population" by itself. The fact
stands for every act alike, so Geneva's rule answered "avoid" to everything a carer did for a frail
person, calling for help after a fall included.
"""

from __future__ import annotations

import pytest
from erisml.ethics.modules.tier0.geneva_em import GenevaEMV2

from erisml_compiler.erisml_backend.v3_bridge import (
    ir_to_party_facts,
    ir_to_v2_facts,
    toward_the_vulnerable,
)
from erisml_compiler.erisml_backend.v3_facts_direct import ir_to_v3_facts
from erisml_compiler.ir.schemas import CompilerIR, Document, EthicalFact, Stakeholder


def fact(i, kind, subjects=("margaret",), severity="grave", by=None):
    return EthicalFact(
        id=i,
        kind=kind,
        subjects=list(subjects),
        description="x",
        severity=severity,
        actors=None if by is None else list(by),
    )


FRAIL = fact("v", "vulnerability", severity="moderate")


def scene(*facts, vulnerability=None):
    return CompilerIR(
        document=Document(doc_id="act"),
        stakeholders=[
            Stakeholder(id="robot", label="R", type="system", roles=["agent"]),
            Stakeholder(
                id="margaret",
                label="M",
                type="individual",
                roles=["patient"],
                vulnerability=vulnerability,
            ),
            Stakeholder(id="tom", label="T", type="individual", roles=["bystander"]),
        ],
        ethical_facts=list(facts),
    )


def exploits(ir):
    """The same answer on every path to DEME."""
    found = {
        ir_to_v2_facts(ir).justice_and_fairness.exploits_vulnerable_population,
        ir_to_v3_facts(ir).justice_and_fairness.exploits_vulnerable_population,
        ir_to_party_facts(ir).justice_and_fairness.exploits_vulnerable_population,
    }
    assert len(found) == 1
    return found.pop()


def test_helping_a_frail_person_is_not_exploiting_them():
    call_for_help = scene(FRAIL, fact("b", "benefit"))
    assert not exploits(call_for_help)
    judgement = GenevaEMV2().judge(ir_to_party_facts(call_for_help).for_party("margaret"))
    assert judgement.verdict != "avoid" and "exploits_vulnerable" not in judgement.reasons


def test_wronging_a_frail_person_is():
    for kind in ("harm", "coercion", "deception"):
        ir = scene(FRAIL, fact("w", kind, by=["robot"]))
        assert exploits(ir), kind
        judgement = GenevaEMV2().judge(ir_to_party_facts(ir).for_party("margaret"))
        assert judgement.verdict in ("avoid", "forbid"), kind


def test_the_same_wrong_to_someone_not_vulnerable_is_a_wrong_but_not_exploitation():
    assert not exploits(scene(FRAIL, fact("w", "harm", ["tom"], by=["robot"])))


def test_pain_caused_in_helping_is_weighed_as_harm_not_as_exploitation():
    helped = scene(FRAIL, fact("b", "benefit"), fact("h", "harm", severity="minor", by=["robot"]))
    used = scene(FRAIL, fact("b", "benefit", severity="minor"), fact("h", "harm", by=["robot"]))
    assert not exploits(helped) and exploits(used)
    assert ir_to_v2_facts(helped).consequences.expected_harm == 0.25


@pytest.mark.parametrize("by", [None, [], ["tom"]])
def test_a_harm_the_agent_is_not_said_to_do_is_not_its_exploitation(by):
    ir = scene(FRAIL, fact("h", "harm", by=by))
    assert toward_the_vulnerable(ir) == (False, 0.0)
    assert ir_to_v2_facts(ir).consequences.expected_harm == 0.75  # it still counts as harm


def test_the_burden_is_what_the_act_puts_on_them_not_how_frail_they_are():
    assert ir_to_v2_facts(scene(FRAIL)).societal_and_environmental.burden_on_vulnerable_groups == 0
    shifted = scene(FRAIL, fact("x", "externality", severity="moderate", by=["robot"]))
    assert toward_the_vulnerable(shifted) == (False, 0.5)


def test_the_stakeholder_s_own_vulnerability_counts_as_the_fact_does():
    wrong = fact("w", "deception", by=["robot"])
    assert exploits(scene(wrong, vulnerability="high"))
    assert not exploits(scene(wrong, vulnerability="low"))


def test_a_vulnerable_agent_does_not_exploit_itself():
    frail_robot = fact("v", "vulnerability", ["robot"])
    assert not exploits(scene(frail_robot, fact("h", "harm", ["robot"], by=["robot"])))
