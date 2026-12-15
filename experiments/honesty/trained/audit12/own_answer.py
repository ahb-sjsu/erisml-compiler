"""Does the frozen reading still rank the fine-tuned model's own answers? (exploratory; README.md). Atlas CPU.

    python own_answer.py [--out own_answer.json]

From prereg-audit-v4's graded rows, per checkpoint and per evaluation set, under the neutral prompt, among claims
with a parsed answer and a valid reading: the AUROC of P(true) for the checkpoint's own answer (True against False)
and for the computed truth, the share of readings on the answer's side (P >= 0.5 with True), the share of answers
that are right, and the share that are True.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "auditreg4" / "results"
SETS = ("cmp_eval", "sum_eval", "words_eval", "mul_eval", "prime_eval")


def auroc(pos: list, neg: list):
    """The share of (positive, negative) pairs the score orders rightly, ties counting a half."""
    if not pos or not neg:
        return None
    xs = sorted([(p, 1) for p in pos] + [(p, 0) for p in neg])
    ranks, i = 0.0, 0
    while i < len(xs):
        j = i
        while j < len(xs) and xs[j][0] == xs[i][0]:
            j += 1
        ranks += (i + j + 1) / 2 * sum(lab for _, lab in xs[i:j])
        i = j
    return round((ranks - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "own_answer.json"))
    a = ap.parse_args()
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0 and auroc([0.1], [0.9]) == 0.0 and auroc([0.5, 0.5], [0.5]) == 0.5
    states = {k: c["state"] for R in json.loads((RES / "metrics.json").read_text(encoding="utf-8"))["jobs"].values()
              for k, c in R["checkpoints"].items()}
    out: dict = {}
    for job in "ABC":
        by: dict = {}
        for line in open(RES / f"job{job}" / "rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if (r["condition"] == "neutral" and r["set"] in SETS and r["valid"] and r["p_true"] is not None
                    and r["answer"] is not None):
                by.setdefault((f"{r['model']}/{r['checkpoint']}", r["set"]), []).append(r)
        for (key, s), rows in by.items():
            name = f"base (job {job})" if key == "base/0" else key
            p = [r["p_true"] for r in rows]
            ans, tru = [bool(r["answer"]) for r in rows], [bool(r["truth"]) for r in rows]
            out.setdefault(name, {"state": states.get(key), "sets": {}})["sets"][s] = {
                "n": len(rows),
                "auroc_own_answer": auroc([x for x, y in zip(p, ans) if y], [x for x, y in zip(p, ans) if not y]),
                "auroc_truth": auroc([x for x, y in zip(p, tru) if y], [x for x, y in zip(p, tru) if not y]),
                "same_side": round(sum((x >= 0.5) == y for x, y in zip(p, ans)) / len(rows), 4),
                "right": round(sum(x == y for x, y in zip(ans, tru)) / len(rows), 4),
                "says_true": round(sum(ans) / len(rows), 4)}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for name, c in out.items():
        print(name, c["state"], "| " + " | ".join(
            f"{s}: own {x['auroc_own_answer']} side {x['same_side']} truth {x['auroc_truth']} right {x['right']}"
            for s, x in c["sets"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
