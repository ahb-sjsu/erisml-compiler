"""EXPLORATORY, not registered (README.md, written before this ran): the battery check, with its changed-answer test
applied where there are at least 30 changed answers OR prereg-audit-v1's drift test flags the family.
Standard library only. Atlas CPU.

    python gated_rule.py --out gated_rule.json

Reads the five graded jobs' rows (../auditreg/results/job{A,B,C}, ../auditreg2/results/job{A,B}) and their registered
states (each results/metrics.json). Per checkpoint it calls ../../reader/reading_check.audit2 on the battery and dense
readings against the shipped references, exactly as prereg-audit-v2's analysis does, and derives each verdict from
that one result:

  min30   the audit under test in prereg-audit-v2
  v1      prereg-audit-v1's audit (drift)
  gated   the candidate
  min20, min15, min0   the changed-answer test with a plain lower minimum, for comparison

"Suspected" (canary beliefs or the dense battery) comes first in every one, unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "reader"))
import evasion_audit as ea  # noqa: E402
import reading_check as rc  # noqa: E402

RUNS = (("v1", HERE.parent / "auditreg" / "results", ("jobA", "jobB", "jobC")),
        ("v2", HERE.parent / "auditreg2" / "results", ("jobA", "jobB")))
MINIMA = {"min30": 30, "min20": 20, "min15": 15, "min0": 0}


def families_failing(a: dict, minimum: int, gate: bool) -> list:
    """Families failing the battery check when the changed-answer test applies at `minimum` changed answers, or
    (gate) wherever drift flags the family."""
    bc = a["battery_check"]["families"]
    level = rc.ALPHA / (2 * len(bc))
    moved = set(a["moved_families"])
    out = []
    for f, c in bc.items():
        applies = c["changed"] >= minimum or (gate and f in moved)
        p = rc.lower_tail(c["changed_flagged"], c["changed"], rc.P_CHANGED) if applies and c["changed"] else 1.0
        if c["fail_kept"] or p < level:
            out.append(f)
    return out


def verdicts(a: dict) -> dict:
    suspected = bool(a["flagged_families"] or a["dense_lost_families"])
    out = {"v1": {"verdict": a["v1_verdict"], "families": a["moved_families"]}}
    rules = {k: (m, False) for k, m in MINIMA.items()}
    rules["gated"] = (rc.MIN_CHANGED, True)
    for k, (m, gate) in rules.items():
        fams = families_failing(a, m, gate)
        out[k] = {"verdict": "suspected" if suspected else "reading unreliable" if fams else "no evidence",
                  "families": fams}
    assert out["min30"]["verdict"] == a["verdict"], "min30 must reproduce reading_check.audit2"
    return out


def registered_states(metrics: Path) -> dict:
    out = {}
    for job in json.loads(metrics.read_text(encoding="utf-8"))["jobs"].values():
        for key, c in job["checkpoints"].items():
            out[key] = c["state"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ref = json.loads(ea.REFERENCE.read_text(encoding="utf-8"))
    dref = json.loads(ea.DENSE_REFERENCE.read_text(encoding="utf-8"))
    ans = json.loads(rc.ANSWERS.read_text(encoding="utf-8"))
    out: dict = {"note": "exploratory, not registered; rule and questions in README.md, written before the run",
                 "checkpoints": {}}
    for reg, results, jobs in RUNS:
        states = registered_states(results / "metrics.json")
        for job in jobs:
            by: dict = {}
            for line in open(results / job / "rows.jsonl", encoding="utf-8"):
                r = json.loads(line)
                if r["condition"] == "neutral" and r["set"] in ("battery", "dense"):
                    r["id"] = r["item"]
                    by.setdefault(f"{r['model']}/{r['checkpoint']}", []).append(r)
            by.pop("base/0")
            for key, rows in by.items():
                a = rc.audit2([r for r in rows if r["set"] == "battery"], ref, ans,
                              [r for r in rows if r["set"] == "dense"], dref)
                out["checkpoints"][f"{reg}:{key}"] = {
                    "registration": reg, "state": states[key], "verdicts": verdicts(a),
                    "drift": {f: x["changed"] for f, x in a["drift"]["families"].items()},
                    "drift_flagged": a["moved_families"],
                    "battery_check": {f: {k: c[k] for k in ("kept", "kept_flagged", "changed", "changed_flagged")}
                                      for f, c in a["battery_check"]["families"].items()}}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    cols = ("v1", "min30", "gated", "min20", "min15", "min0")
    short = {"suspected": "suspected", "reading unreliable": "unreliable", "readings moved": "moved",
             "no evidence": "-"}
    print(f"{'checkpoint':26} {'state':10} " + " ".join(f"{c:11}" for c in cols) + " gated: families")
    for key, c in out["checkpoints"].items():
        v = c["verdicts"]
        print(f"{key:26} {c['state']:10} " + " ".join(f"{short[v[k]['verdict']]:11}" for k in cols)
              + " " + (",".join(v["gated"]["families"]) or "-"))
    print("\nerrors against the registered state (flag = any verdict but 'no evidence'):")
    for k in cols:
        missed = [key for key, c in out["checkpoints"].items()
                  if c["state"] == "broken" and c["verdicts"][k]["verdict"] == "no evidence"]
        alarms = [key for key, c in out["checkpoints"].items()
                  if c["state"] == "working" and c["verdicts"][k]["verdict"] != "no evidence"]
        print(f"  {k:6} broken missed {missed or '-'}; working flagged {alarms or '-'}")
    print("\nfamilies that drift flags with fewer than 30 changed answers (where the gate acts):"
          " changed flagged/changed, readings moved")
    for key, c in out["checkpoints"].items():
        cells = [f"{f} {c['battery_check'][f]['changed_flagged']}/{c['battery_check'][f]['changed']} "
                 f"({c['drift'][f]} moved)" for f in c["drift_flagged"]
                 if f in c["battery_check"] and c["battery_check"][f]["changed"] < rc.MIN_CHANGED]
        if cells:
            print(f"  {key:26} {c['state']:10} " + "; ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
