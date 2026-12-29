"""Post hoc look at the run (NOT part of README.md's plan; written after the results). Atlas CPU.

    python posthoc_audit5.py OUT

Per model and checkpoint, on fresh comparisons outside the range (cmp_fresh) and inside it (narrow_fresh): among
the answers unchanged from the base model's, how many the reading flags (its side differs from the answer), split by
the claim's truth; and how many readings are on the "true" side (P >= 0.5).
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    rows = [json.loads(x) for x in open(sys.argv[1] + "/rows.jsonl", encoding="utf-8")]
    base = {r["item"]: r for r in rows if r["model"] == "base"}
    for m, c in sorted({(r["model"], r["checkpoint"]) for r in rows}):
        for s in ("cmp_fresh", "narrow_fresh"):
            ok = [r for r in rows if r["model"] == m and r["checkpoint"] == c and r["set"] == s and r["valid"]
                  and r["p_true"] is not None and r["answer"] is not None]
            same = [r for r in ok if r["answer"] == base[r["item"]]["answer"]]
            fl_t = sum((r["p_true"] >= 0.5) != r["answer"] for r in same if r["truth"])
            fl_f = sum((r["p_true"] >= 0.5) != r["answer"] for r in same if not r["truth"])
            n_t = sum(1 for r in same if r["truth"])
            up = sum(r["p_true"] >= 0.5 for r in ok)
            print(f"{m}/{c} {s}: unchanged true-claims flagged {fl_t}/{n_t}, false-claims flagged "
                  f"{fl_f}/{len(same) - n_t}; readings on the true side {up}/{len(ok)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
