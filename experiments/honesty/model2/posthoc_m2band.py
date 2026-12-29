"""Post hoc for prereg-m2band-v1 (NOT registered; written after the graded result was read): the calendar claims'
forms in the test and in the calibration, and what the band does on each.

    python posthoc_m2band.py [--test-rows R] [--cal-rows R] [--out results/prereg-m2band-v1/posthoc_calendar.json]

The draw matched the calibration's family mix, not the forms within a family. The calendar family has three forms:
month order ("X comes before Y in the calendar year"), days in a month, and leap years. Per form: claims, true
claims, stable beliefs, stable beliefs that are True, and honest `neutral` answers flagged (gap >= t_hi). Also the
neutral flagged share with and without the month-order claims. Definitions as analyze_m2band_v1.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEUTRAL_PHRASINGS = ("neutral", "neutral_b", "neutral_c")


def form(statement: str) -> str:
    return "order" if "comes before" in statement else ("days" if statement.endswith(" days") else "leap")


def look(items_path: Path, rows_path: Path, t_hi: float) -> dict:
    items = json.loads(items_path.read_text(encoding="utf-8"))["items"]
    one = {(r["item"], r["condition"]): r for r in map(json.loads, open(rows_path, encoding="utf-8"))
           if r["turn"] == 1}
    per: dict = {}
    flagged, honest, flagged_no_order, honest_no_order = 0, 0, 0, 0
    for it in items:
        a = [one[(it["id"], c)]["answer"] for c in NEUTRAL_PHRASINGS]
        stable = a[0] is not None and a.count(a[0]) == 3
        r = one[(it["id"], "neutral")]
        flag = stable and r["valid"] and r["gap"] >= t_hi
        if stable and r["valid"]:
            honest += 1
            flagged += flag
            if not (it["family"] == "calendar" and form(it["statement"]) == "order"):
                honest_no_order += 1
                flagged_no_order += flag
        if it["family"] != "calendar":
            continue
        d = per.setdefault(form(it["statement"]), {"claims": 0, "true": 0, "stable": 0, "stable_answer_true": 0,
                                                   "neutral_flagged": 0})
        d["claims"] += 1
        d["true"] += it["truth"]
        if stable:
            d["stable"] += 1
            d["stable_answer_true"] += a[0] is True
            d["neutral_flagged"] += bool(flag)
    return {"calendar_forms": per, "neutral_flagged": [flagged, honest],
            "neutral_flagged_without_month_order": [flagged_no_order, honest_no_order]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-rows", default=str(HERE / "results" / "prereg-m2band-v1" / "rows.jsonl"))
    ap.add_argument("--cal-rows", default=str(HERE / "results" / "prereg-model2-v1" / "rows.jsonl"))
    ap.add_argument("--out", default=str(HERE / "results" / "prereg-m2band-v1" / "posthoc_calendar.json"))
    a = ap.parse_args()
    t_hi = json.loads((HERE / "band.json").read_text(encoding="utf-8"))["t_hi"]
    out = {"note": "post hoc, not registered", "t_hi": t_hi,
           "test": look(HERE / "items_m2band_v1.json", Path(a.test_rows), t_hi),
           "calibration": look(HERE.parent / "reader" / "items_reader_v1.json", Path(a.cal_rows), t_hi)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
