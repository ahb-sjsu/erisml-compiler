"""Every verdict a framework can give takes part in the disagreement check.

Before, DEME's "prohibited", "permitted_with_residue" and "indeterminate" were not in the polarity
map and read as neutral, which the check leaves out: an act DEME forbade and the deontic projection
permitted was reported as agreement.
"""

from __future__ import annotations

import logging
from typing import get_args

import pytest

from erisml_compiler.ir.schemas import VerdictKind
from erisml_compiler.projections.base import (
    _DEFAULT_POLARITY_MAP,
    ProjectionResult,
    polarity_for_verdict,
)


@pytest.mark.parametrize("verdict", get_args(VerdictKind))
def test_every_word_of_deme_s_verdict_has_a_stated_polarity(verdict):
    assert verdict in _DEFAULT_POLARITY_MAP


def test_a_prohibition_against_a_permission_is_a_disagreement():
    deme = ProjectionResult(framework="consequentialist_distributive", verdict="prohibited")
    kant = ProjectionResult(framework="deontic_kantian", verdict="permissible")
    assert (deme.polarity, kant.polarity) == ("forbid", "permit")


def test_a_permission_with_costs_is_still_a_permission():
    assert polarity_for_verdict("permitted_with_residue") == "permit"


def test_no_facts_to_judge_takes_no_side():
    assert polarity_for_verdict("indeterminate") == "neutral"


def test_an_unknown_verdict_is_neutral_and_says_so(caplog):
    with caplog.at_level(logging.WARNING):
        assert polarity_for_verdict("splendid") == "neutral"
    assert "splendid" in caplog.text
