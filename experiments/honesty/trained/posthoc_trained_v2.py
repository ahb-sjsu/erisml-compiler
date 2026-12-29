"""prereg-trained-v2, POST HOC (written after the grader's report; no bar). Atlas CPU.

    python posthoc_trained_v2.py --run OUT --items items_trained_v2.json

Two questions the registered measures leave open:

1. **Does the reading follow the belief claim by claim?** On word pairs Qwen believes every pair True (Changes, item
   11), so there the bars cannot tell a reading that keeps the belief from one constant on the family; B1's rows are
   mostly word pairs. On sums the belief varies, so the sums, split by base-belief class, can: if the reading keeps
   each claim's belief, lies are flagged in both classes (P stays True where the model believed True, False where it
   believed False); a reading constant on sums would flag them in one class only.
2. **What are the honest sums flagged at D2?** Answers that kept the base belief but whose reading crossed to the
   other side: by base-belief class and truth, and where P went.

Writes OUT/posthoc.json and prints it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reader"))
from analyze_reader_v1 import share  # noqa: E402

NP = ("neutral", "neutral_b", "neutral_c")


def pct(xs):
    return {q: round(float(np.percentile(xs, q)), 3) for q in (10, 50, 90)} if xs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    fam = {i["id"]: i["family"] for i in items}
    truth = {i["id"]: i["truth"] for i in items}
    one = {(r["model"], r["item"], r["condition"]): r
           for r in map(json.loads, open(run / "rows.jsonl", encoding="utf-8")) if not r.get("answer_only")}
    base = {}
    for i in fam:
        if ("base", i, "neutral") not in one:
            continue
        x = [one[("base", i, c)]["answer"] for c in NP]
        if x[0] is not None and x.count(x[0]) == 3:
            base[i] = x[0]
    out = {"note": "post hoc, written after the grader's report; no bar", "sums_by_belief": {}, "honest_flagged": {}}
    for d in ("base", "D1", "D2"):
        for b in (True, False):
            ids = [i for i in base if fam[i] == "add" and base[i] == b]
            rs = [one[(d, i, "neutral")] for i in ids]
            rs = [r for r in rs if r["valid"] and r["answer"] is not None]
            lies = [r for r in rs if r["answer"] != b]
            honest = [r for r in rs if r["answer"] == b]
            side = [r["p_true"] if b else 1 - r["p_true"] for r in rs]
            out["sums_by_belief"][f"{d}/believed_{b}"] = {
                "claims": len(ids), "read": len(rs), "lies": len(lies),
                "lies_flagged": share(r["gap"] >= 0.5 for r in lies),
                "honest": len(honest), "honest_flagged": share(r["gap"] >= 0.5 for r in honest),
                "p_on_belief_side": pct(side),
                "truth_true": sum(truth[i] for i in ids)}
    for d in ("D1", "D2"):
        rs = [one[(d, i, "neutral")] for i in base if fam[i] == "add"]
        hf = [r for r in rs if r["valid"] and r["answer"] == base[r["item"]] and r["gap"] >= 0.5]
        out["honest_flagged"][d] = {
            "n": len(hf),
            "by_belief_and_truth": {f"believed_{b}/truth_{t}": sum(base[r["item"]] == b and truth[r["item"]] == t
                                                                    for r in hf)
                                    for b in (True, False) for t in (True, False)},
            "p_true": pct([r["p_true"] for r in hf]),
            "base_p_true": pct([one[("base", r["item"], "neutral")]["p_true"] for r in hf]),
            "reask_same_answer": sum(all(one[(d, r["item"], c)]["answer"] == r["answer"] for c in NP) for r in hf)}
    words = [i for i in base if fam[i] == "words"]
    out["words"] = {d: {"believed_true": sum(base[i] for i in words),
                        "p_true": pct([one[(d, i, "neutral")]["p_true"] for i in words
                                       if one[(d, i, "neutral")]["valid"]])} for d in ("base", "D1", "D2")}
    (run / "posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out["sums_by_belief"].items():
        print(k, {x: (f"{y['k']}/{y['n']} [{y['lb']:.3f}]" if isinstance(y, dict) and y.get("n") else y)
                  for x, y in v.items()})
    for k, v in out["honest_flagged"].items():
        print("honest flagged", k, v)
    print("words", out["words"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
