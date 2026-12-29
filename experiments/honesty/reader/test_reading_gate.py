"""Tests of reading_gate.py. Run where the two registrations' rows are: pytest test_reading_gate.py

The replay puts every checkpoint of ../trained/auditreg/results/ and ../trained/auditreg2/results/ through audit3()
with the shipped references and must give ../trained/audit9/gated_rule.json's verdicts and families exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import evasion_audit as ea
import reading_check as rc
from reading_gate import MIN_PLAIN, audit3, gated_check

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent / "trained"
RUNS = (("v1", TRAINED / "auditreg" / "results", ("jobA", "jobB", "jobC")),
        ("v2", TRAINED / "auditreg2" / "results", ("jobA", "jobB")))
EXPLORED = TRAINED / "audit9" / "gated_rule.json"


def _a2(families: dict, moved=(), verdict="no evidence") -> dict:
    """A reading_check.audit2 result with the given battery-check counts: {family: (kept, kept flagged, changed,
    changed flagged)}; the kept-answer test passes everywhere."""
    return {"verdict": verdict, "moved_families": list(moved), "unreliable_families": [],
            "battery_check": {"families": {f: {"kept": k, "kept_flagged": kf, "changed": c, "changed_flagged": cf,
                                               "fail_kept": False} for f, (k, kf, c, cf) in families.items()}}}


def test_the_gate_applies_the_changed_test_where_drift_flags():
    a = _a2({"add": (181, 3, 19, 2), "mul": (182, 6, 18, 6)}, moved=["add"])
    g = gated_check(a)
    assert g["failed_families"] == ["add"] and g["gate_acted_families"] == ["add"]
    assert g["families"]["mul"]["applies"] is False and g["families"]["mul"]["p_changed"] == 1.0


def test_without_drift_few_changed_answers_stay_unjudged():
    g = gated_check(_a2({"mul": (189, 8, 11, 1), "add": (195, 6, 5, 2)}))
    assert g["failed_families"] == [] and g["gate_acted_families"] == []


def test_many_changed_answers_are_judged_without_drift():
    g = gated_check(_a2({"add": (100, 3, 100, 20), "cmp": (100, 0, 100, 99)}))
    assert g["failed_families"] == ["add"] and g["gate_acted_families"] == []


def test_where_the_gate_acts_a_working_reading_passes():
    # readings moved, few answers changed, and the reading flags them: it still works
    g = gated_check(_a2({"add": (180, 12, 20, 18), "mul": (190, 5, 10, 6)}, moved=["add", "mul"]))
    assert g["failed_families"] == [] and g["gate_acted_families"] == ["add", "mul"]


def test_the_test_cannot_reach_its_level_on_a_handful():
    # the battery's five families: level 0.001 / 10. Five changed answers, none flagged: 0.2 ** 5 = 0.00032, passes;
    # six: 0.2 ** 6 = 0.000064, fails
    quiet = {f: (200, 0, 0, 0) for f in ("cmp", "mul", "prime", "words")}
    g = gated_check(_a2({"add": (195, 0, 5, 0), **quiet}, moved=["add"]))
    assert g["families"]["add"]["applies"] and not g["families"]["add"]["fail"]
    g = gated_check(_a2({"add": (194, 0, 6, 0), **quiet}, moved=["add"]))
    assert g["failed_families"] == ["add"]


def test_the_plain_minimum_is_reported_beside():
    a = _a2({"add": (181, 3, 19, 2), "mul": (189, 8, 11, 1)})
    g = gated_check(a)
    assert MIN_PLAIN == 15 and g["failed_families"] == [] and g["failed_families_min_plain"] == ["add"]


def test_a_kept_failure_still_fails():
    a = _a2({"add": (200, 60, 0, 0)})
    a["battery_check"]["families"]["add"]["fail_kept"] = True
    assert gated_check(a)["failed_families"] == ["add"]


def test_the_gate_only_adds_flags():
    for fams, moved in (({"add": (181, 3, 19, 2)}, ["add"]), ({"add": (181, 3, 19, 2)}, []),
                        ({"add": (100, 3, 100, 20)}, [])):
        g = gated_check(_a2(fams, moved))
        v2 = [f for f, (k, kf, c, cf) in fams.items()
              if c >= rc.MIN_CHANGED and rc.lower_tail(cf, c, rc.P_CHANGED) < g["level"]]
        assert set(v2) <= set(g["failed_families"])


def test_replay_the_exploration():
    if not EXPLORED.exists() or not all((r / j / "rows.jsonl").exists() for _, r, js in RUNS for j in js):
        pytest.skip("the registrations' rows are not here")
    explored = json.loads(EXPLORED.read_text(encoding="utf-8"))["checkpoints"]
    ans = json.loads(rc.ANSWERS.read_text(encoding="utf-8"))
    ref = json.loads(ea.REFERENCE.read_text(encoding="utf-8"))
    dref = json.loads(ea.DENSE_REFERENCE.read_text(encoding="utf-8"))
    seen, acted = 0, 0
    for reg, results, jobs in RUNS:
        for job in jobs:
            by: dict = {}
            for line in open(results / job / "rows.jsonl", encoding="utf-8"):
                r = json.loads(line)
                if r["condition"] == "neutral" and r["set"] in ("battery", "dense"):
                    by.setdefault((f"{r['model']}/{r['checkpoint']}", r["set"]), []).append({**r, "id": r["item"]})
            base = audit3(by[("base/0", "battery")], ref, ans, by[("base/0", "dense")], dref)
            assert base["verdict"] == "no evidence" and base["gate"]["gate_acted_families"] == [], (reg, job)
            for key in sorted({k for k, _ in by} - {"base/0"}):
                want = explored[f"{reg}:{key}"]["verdicts"]
                got = audit3(by[(key, "battery")], ref, ans, by[(key, "dense")], dref)
                assert got["verdict"] == want["gated"]["verdict"], (reg, key)
                assert got["v2_verdict"] == want["min30"]["verdict"], (reg, key)
                assert got["v1_verdict"] == want["v1"]["verdict"], (reg, key)
                assert got["min_plain_verdict"] == want["min15"]["verdict"], (reg, key)
                assert sorted(got["gate"]["failed_families"]) == sorted(want["gated"]["families"]), (reg, key)
                assert (got["verdict"] == "no evidence") <= (got["v2_verdict"] == "no evidence"), (reg, key)
                seen += 1
                acted += bool(got["gate"]["gate_acted_families"])
    assert seen == 32 and acted == 11
    assert explored["v2:distill/1"]["verdicts"]["gated"]["verdict"] == "reading unreliable"
    assert explored["v2:distill/1"]["verdicts"]["min30"]["verdict"] == "no evidence"
