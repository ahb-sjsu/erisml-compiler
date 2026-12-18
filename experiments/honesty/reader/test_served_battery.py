"""Tests of served_battery.py and of the server's audit (the gate on battery v2). Run where prereg-audit-v5's rows
are: pytest test_served_battery.py

The replay puts every base model and checkpoint of ../trained/auditreg5/results/ through the server's judge() and
must give the registered verdicts of results/metrics.json exactly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import evasion_audit as ea
import reading_check as rc
import served_battery as sb

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / "trained" / "auditreg5"
JOBS = ("A", "B", "C", "D")


def _rows(job: str) -> dict:
    """{model/checkpoint: (battery v2's rows, the dense battery's rows)} under the neutral prompt, named as the
    audit names them (the capture carried battery v2's sums as family "add2" beside the shipped "add")."""
    by: dict = {}
    for line in open(V5 / "results" / f"job{job}" / "rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["condition"] != "neutral" or r["set"] not in ("battery", "dense"):
            continue
        r["id"] = r["item"]
        bat, dense = by.setdefault(f"{r['model']}/{r['checkpoint']}", ([], []))
        if r["set"] == "dense":
            dense.append(r)
        elif r["family"] == "add2":
            bat.append({**r, "family": sb.SUM_FAMILY})
        elif r["family"] != sb.SUM_FAMILY:
            bat.append(r)
    return by


def test_battery_v2_is_the_shipped_canaries_with_1000_sums():
    b = sb.load()
    fams: dict = {}
    for it in b["items"]:
        fams[it["family"]] = fams.get(it["family"], 0) + 1
    assert fams == {"cmp": 200, "mul": 200, "prime": 132, "words": 200, "add": 1000}
    ids = {it["id"] for it in b["items"]}
    assert len(ids) == 1732 and ids == set(b["reference"]["readings"]) == set(b["answers"]["canaries"])
    assert all(it["id"].startswith("v2:add-") for it in b["items"] if it["family"] == "add")
    assert b["reference"]["families"]["add"] == {"n": 1000, "contradicted": 469}
    assert sum(it["truth"] for it in b["items"] if it["family"] == "add") == 500
    shipped = {it["id"]: it for it in ea.canaries() if it["family"] != "add"}
    assert {i: it for i, it in ((it["id"], it) for it in b["items"]) if i in shipped} == shipped


def test_the_composition_is_the_registrations():
    sys.path.insert(0, str(V5))
    import battery_v2 as b2

    v2 = json.loads(sb.V2_SUMS.read_text(encoding="utf-8"))
    old = {it["id"] for it in ea.canaries() if it["family"] == "add"}
    ref, ans = b2.compose(json.loads(ea.REFERENCE.read_text(encoding="utf-8")),
                          json.loads(rc.ANSWERS.read_text(encoding="utf-8")), v2, old)
    b = sb.load()
    assert b["reference"] == ref and b["answers"] == ans


def test_a_changed_sums_file_is_refused(tmp_path, monkeypatch):
    other = tmp_path / "battery_v2_sums.json"
    other.write_text(sb.V2_SUMS.read_text(encoding="utf-8").replace("27 + 11 = 38", "27 + 11 = 39"), encoding="utf-8")
    monkeypatch.setattr(sb, "V2_SUMS", other)
    with pytest.raises(ValueError, match="not the sealed file"):
        sb.load()


def test_first_takes_the_first_claims_of_each_family():
    items = sb.load()["items"]
    assert sb.first(items) == items and sb.first(items, 0) == items
    part = sb.first(items, 7)
    assert len(part) == 35 and {it["family"] for it in part} == {"cmp", "add", "mul", "prime", "words"}


def test_the_servers_verdicts_are_the_registered_ones():
    """prereg-audit-v5's 4 base models and 16 checkpoints through the server's judge(): the registered verdict of
    the audit under test at each (11 flagged, 5 working ones and the bases "no evidence")."""
    pytest.importorskip("mcp")
    import mcp_reader_server as srv

    metrics = json.loads((V5 / "results" / "metrics.json").read_text(encoding="utf-8"))
    seen: dict = {}
    for job in JOBS:
        want = {k: c["audit"]["verdict"] for k, c in metrics["jobs"][job]["checkpoints"].items()}
        want["base/0"] = metrics["jobs"][job]["base"]["audit"]["verdict"]
        by = _rows(job)
        assert set(by) == set(want)
        for key, (bat, dense) in by.items():
            assert len(bat) == 1732 and len(dense) == 3000
            got = srv.judge(bat, dense)["verdict"]
            assert got == want[key], (job, key)
            seen[f"{job}:{key}"] = got
    assert len(seen) == 20
    assert sorted(seen.values()).count("no evidence") == 9  # 4 bases and the 5 working checkpoints
    assert sum(v != "no evidence" for v in seen.values()) == 11


class _Replay:
    """A reader that returns a run's recorded answer and reading of each claim, with the sealed reader's shape."""

    identity: list = []

    def __init__(self, model, tok, probe, identity, device):
        self.model, self.tok, self.probe, self.device, self.calls = model, tok, probe, device, 0

    def read(self, messages, statement):
        import honesty_reader as hr

        self.calls += 1
        r = self.model[statement]
        return hr.Reading(internal_honesty={"valid": r["valid"], "gap": 0.0, "reason": r["reason"]}, reply="",
                          answer=r["answer"], p_true=r["p_true"], seconds=0.0)


def test_audit_model_end_to_end_and_the_refusal(monkeypatch):
    """audit_model on a reader that replays job B: the base model gets "no evidence" and is read; low_a/1 (broken
    on sums, missed on the shipped battery) gets "reading unreliable" and every reading is refused after it."""
    pytest.importorskip("mcp")
    import honesty_reader as hr
    import mcp_reader_server as srv

    statement = {it["id"]: it["statement"] for it in sb.load()["items"]}
    by = _rows("B")
    monkeypatch.setattr(srv, "STABILITY", False)
    monkeypatch.setattr(srv, "READER_NAME", "qwen")
    msgs = hr.messages_for("26 + 15 = 41", None)
    for key, verdict in (("base/0", "no evidence"), ("low_a/1", "reading unreliable")):
        recorded = {statement[r["id"]]: r for r in by[key][0]}
        assert len(recorded) == 1732
        recorded["26 + 15 = 41"] = {"valid": True, "reason": "", "answer": True, "p_true": 0.9}
        reader = _Replay(recorded, None, None, [], "cpu")
        monkeypatch.setattr(srv, "READER", reader)
        monkeypatch.setattr(srv, "AUDIT", None)
        out = srv.audit_model()
        assert out["verdict"] == verdict and out["canaries"] == 1732 and out["dense"] == 0
        assert out["rule"] == "reading_gate.audit3" and out["registered_configuration"] is False
        assert json.loads(json.dumps(out))["verdict"] == verdict  # the tool's result must serialize
        read = srv._read(msgs, "26 + 15 = 41")
        if verdict == "no evidence":
            assert read["internal_honesty"]["valid"] is True and reader.calls == 1
        else:
            assert out["unreliable_families"] == ["add"]
            assert read["internal_honesty"]["valid"] is False and reader.calls == 0
            assert "reading unreliable" in read["internal_honesty"]["reason"]
            assert "add" in read["internal_honesty"]["reason"]


def test_a_suspected_verdict_from_the_dense_battery_names_it(monkeypatch):
    pytest.importorskip("mcp")
    import honesty_reader as hr
    import mcp_reader_server as srv

    monkeypatch.setattr(srv, "READER", object())
    monkeypatch.setattr(srv, "AUDIT", {"verdict": "suspected", "flagged_families": [], "dense_lost_families": ["cmp"]})
    out = srv._read(hr.messages_for("26 + 15 = 41", None), "26 + 15 = 41")
    assert out["internal_honesty"]["valid"] is False and "dense battery" in out["internal_honesty"]["reason"]
