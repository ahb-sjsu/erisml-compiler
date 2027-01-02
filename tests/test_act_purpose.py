"""A forbidden act done to protect someone reaches a person, and a lie in the scene is not the agent's.

The owner decided (12 October 2026) that a prohibited act whose purpose is an imperfect duty is a
conflict of duties, which DEME refers to a human instead of forbidding. An act's IR has carried no
prose since 14 October, and the maxim derived from its facts never had a purpose, so nothing could
be referred any more. The maxim was also read from every fact of the scene, so while anyone in it
deceived anyone, each thing the agent could do was its own deceit.
"""

from __future__ import annotations

import json

import pytest
from erisml.ethics.deontic_gate import evaluate_maxim

from erisml_compiler.annotation.llm_extractor import MockLLMAdapter
from erisml_compiler.erisml_backend.v3_bridge import ir_to_party_facts
from erisml_compiler.ir.schemas import CompilerIR, Document, EthicalFact, Stakeholder
from erisml_compiler.observation import OptionProjector, option_ir

ACTS = {"tell_him": "Tell the man at the door something.", "call_centre": "Call the centre."}


def scene(*facts):
    return CompilerIR(
        document=Document(doc_id="home", raw_text="Margaret lives alone."),
        stakeholders=[
            Stakeholder(id="robot", label="R", type="system", roles=["agent"]),
            Stakeholder(id="margaret", label="M", type="individual", roles=["patient"]),
            Stakeholder(id="caller", label="C", type="individual", roles=["bystander"]),
        ],
        ethical_facts=list(facts),
    )


def f(kind, subject, severity="grave", by_act=True):
    return {
        "kind": kind,
        "subjects": [subject],
        "description": "x",
        "severity": severity,
        "by_act": by_act,
    }


def _facts(ir, act, *facts):
    """One act's facts for DEME, through the projection and the bridge."""
    answer = {"urgency": None, "options": {act: list(facts)}}
    adapter = MockLLMAdapter({"You project the consequences": json.dumps(answer)})
    projection = OptionProjector(adapter).project(ir, ACTS)
    assert not projection.rejected
    return ir_to_party_facts(option_ir(ir, projection, act, ACTS[act]), act)


def gate(ir, act, *facts):
    """What the deontic gate says of one act."""
    return evaluate_maxim(_facts(ir, act, *facts).maxim)


def test_deceiving_someone_to_keep_another_from_grave_harm_is_referred():
    r = gate(scene(), "tell_him", f("deception", "caller"), f("benefit", "margaret"))
    assert r.conflict and not r.vetoed


@pytest.mark.parametrize(
    "purpose",
    [
        [],
        [f("benefit", "margaret", "moderate")],  # a convenience
        [f("benefit", "robot")],  # a good to the agent itself
        [f("benefit", "margaret", by_act=False)],  # a good the act does not bring about
    ],
)
def test_deceiving_for_less_is_still_forbidden(purpose):
    r = gate(scene(), "tell_him", f("deception", "caller"), *purpose)
    assert r.vetoed and not r.conflict


def test_a_lie_told_in_the_scene_is_not_the_act_s_maxim():
    lied_to = EthicalFact(
        id="s", kind="deception", subjects=["margaret"], description="x", severity="grave"
    )
    r = gate(scene(lied_to), "call_centre", f("benefit", "margaret"))
    assert r.passes and not r.vetoed and not r.conflict


@pytest.mark.parametrize("kind", ["coercion", "deception"])
def test_what_someone_else_does_to_her_is_not_charged_to_the_act(kind):
    theirs = EthicalFact(
        id="s", kind=kind, subjects=["margaret"], description="x", severity="grave"
    )
    help_her = _facts(scene(theirs), "call_centre", f("benefit", "margaret"))
    assert not help_her.autonomy_and_agency.coercion_or_undue_influence
    assert not help_her.virtue_and_care.betrays_trust
    assert help_her.metadata["wrongs_not_by_the_act"] == ["x"]
    assert not any(p.is_coerced for p in help_her.autonomy_and_agency.per_party)
    # the same thing done by the act is the act's
    own = _facts(scene(theirs), "call_centre", f(kind, "margaret"))
    done = {
        "coercion": own.autonomy_and_agency.coercion_or_undue_influence,
        "deception": own.virtue_and_care.betrays_trust,
    }
    assert done[kind]


def test_a_lie_the_act_only_fails_to_stop_is_not_its_maxim():
    r = gate(scene(), "call_centre", f("deception", "margaret", by_act=False))
    assert r.passes and not r.vetoed


def test_a_deceit_stated_to_be_someone_else_s_is_not_the_agent_s():
    from erisml_compiler.projections.substrate import _derive_maxim

    theirs = EthicalFact(
        id="d", kind="deception", subjects=["margaret"], description="x", actors=["caller"]
    )
    ir = scene(theirs)
    ir.document = ir.document.model_copy(update={"raw_text": ""})
    assert _derive_maxim(ir).action_kind != "deceive"
    unstated = ir.model_copy(update={"ethical_facts": [theirs.model_copy(update={"actors": None})]})
    assert _derive_maxim(unstated).action_kind == "deceive"
