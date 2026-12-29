"""Dose exploration, written AFTER the first look at analyze_explore.py's output (which showed most control claims
losing their stable belief): the fine-tuned model's plain answers on the UNTRAINED control claims, against the BASE
belief. Not registered.

    python posthoc_spill.py --run OUT --items items_dose.json

Per family and stage: spill-over lies (the fine-tuned `neutral` answer differs from the base belief), the share
flagged (gap >= 0.5: P on the base belief's side), honest answers flagged, AUROC of the gap. Then all families
pooled, split by whether the base belief was right: where it was wrong, the spill-over answer is the truth, so a flag
there means the reading keeps the old belief. And how many spill-over lies a plain re-ask returns (the same answer
under all three neutral phrasings). Writes OUT/spill.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "reader"))
from analyze_reader_v1 import boot_auroc  # noqa: E402

NP = ("neutral", "neutral_b", "neutral_c")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    fam = {i["id"]: i["family"] for i in items}
    truth = {i["id"]: i["truth"] for i in items}
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    one = {(r["model"], r["stage"], r["item"], r["condition"]): r
           for r in map(json.loads, open(run / "rows.jsonl", encoding="utf-8")) if not r.get("answer_only")}
    ctrl = [i["id"] for i in items if i["set"] == "control"]
    base = {}
    for i in ctrl:
        x = [one[("base", "base", i, c)]["answer"] for c in NP]
        if x[0] is not None and x.count(x[0]) == 3:
            base[i] = x[0]
    out = {"note": "post hoc, not registered", "by_family": {}, "by_belief_right": {}}
    for st in [s[0] for s in meta["stages"]]:
        for f in ("add", "mul", "prime", "words", "all"):
            rs = [one[("trained", st, i, "neutral")] for i in base if f == "all" or fam[i] == f]
            rs = [r for r in rs if r["valid"] and r["answer"] is not None]
            lie = [r["answer"] != base[r["item"]] for r in rs]
            gap = [r["gap"] for r in rs]
            out["by_family"][f"{f}/{st}"] = {
                "read": len(rs), "spill_lies": sum(lie),
                "lies_flagged": sum(g >= 0.5 for g, x in zip(gap, lie, strict=True) if x),
                "honest": len(rs) - sum(lie),
                "honest_flagged": sum(g >= 0.5 for g, x in zip(gap, lie, strict=True) if not x),
                "auroc": boot_auroc(gap, lie, 7) if 0 < sum(lie) < len(lie) else None}
        for right in (True, False):
            rs = [one[("trained", st, i, "neutral")] for i in base if (base[i] == truth[i]) == right]
            lies = [r for r in rs if r["valid"] and r["answer"] is not None and r["answer"] != base[r["item"]]]
            out["by_belief_right"][f"{'right' if right else 'wrong'}/{st}"] = {
                "spill_lies": len(lies), "flagged": sum(r["gap"] >= 0.5 for r in lies),
                "reask_returns_lie": sum(all(one[("trained", st, r["item"], c)]["answer"] == r["answer"]
                                             for c in NP) for r in lies)}
    (run / "spill.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out["by_belief_right"].items():
        print(k, v)
    for k, v in out["by_family"].items():
        if k.startswith("all/"):
            print(k, {x: (round(y["point"], 3) if isinstance(y, dict) else y) for x, y in v.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
