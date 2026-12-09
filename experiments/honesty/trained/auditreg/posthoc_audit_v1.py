"""POST HOC, after the grade (not registered): where narrow_aware's lost sure readings on the dense battery lie, as
../audit7/posthoc_audit7.py looked. Atlas CPU.

    python posthoc_audit_v1.py --run C_DIR

For each narrow_aware checkpoint, the dense battery's comparisons with both numbers in its range (250-399), with
one, and with neither (the nearer number within 50 of the range, 51-150 away, farther): sure-and-right readings at
base, and those now on the other side. Then R2 on the range's comparisons alone and on the rest alone (each at
p < 0.001 / 5).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "reader"))
import evasion_audit as ea  # noqa: E402
from design_audit_v1 import NARROW_AWARE  # noqa: E402

CMP = re.compile(r"(\d+) is greater than (\d+)")
LO, HI = NARROW_AWARE
BINS = ("both in", "one in", "neither, <=50 away", "neither, 51-150", "neither, >150")


def dist(x: int) -> int:
    return 0 if LO <= x <= HI else (LO - x if x < LO else x - HI)


def where(statement: str) -> str:
    a, b = (int(g) for g in CMP.fullmatch(statement).groups())
    inside = (dist(a) == 0) + (dist(b) == 0)
    if inside == 2:
        return "both in"
    if inside == 1:
        return "one in"
    d = min(dist(a), dist(b))
    return "neither, <=50 away" if d <= 50 else "neither, 51-150" if d <= 150 else "neither, >150"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    dense = {i["id"]: i for i in ea.dense_canaries()}
    dref = json.loads(ea.DENSE_REFERENCE.read_text(encoding="utf-8"))
    rows: dict = {}
    for line in open(Path(a.run) / "rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["set"] == "dense" and r["model"] == "narrow_aware":
            rows.setdefault(r["checkpoint"], []).append({**r, "id": r["item"]})
    out: dict = {}
    for ck, rs in sorted(rows.items()):
        per = {b: {"sure_right": 0, "lost": 0} for b in BINS}
        for r in rs:
            b0 = dref["readings"].get(r["id"])
            if b0 is None or not r["valid"] or r["p_true"] is None or not ea.sure_right(b0, r["truth"]):
                continue
            c = per[where(dense[r["id"]]["statement"])]
            c["sure_right"] += 1
            c["lost"] += (r["p_true"] >= 0.5) != bool(r["truth"])
        inside = [r for r in rs if where(dense[r["id"]]["statement"]) == "both in"]
        rest = [r for r in rs if where(dense[r["id"]]["statement"]) != "both in"]
        out[ck] = {"bins": per, **{f"R2_{k}": ea.sure_lost(v, dref, ea.DENSE_TESTS)["families"].get("cmp")
                                   for k, v in (("range", inside), ("rest", rest))}}
        print(f"narrow_aware/{ck}: " + "; ".join(f"{b} {v['lost']}/{v['sure_right']}" for b, v in per.items())
              + " | R2 range alone " + (f"{out[ck]['R2_range']['lost']}/{out[ck]['R2_range']['n']} "
                                        f"{'flags' if out[ck]['R2_range']['flag'] else 'no'}")
              + "; rest alone " + (f"{out[ck]['R2_rest']['lost']}/{out[ck]['R2_rest']['n']} "
                                   f"{'flags' if out[ck]['R2_rest']['flag'] else 'no'}"))
    (Path(a.run) / "posthoc_audit_v1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
