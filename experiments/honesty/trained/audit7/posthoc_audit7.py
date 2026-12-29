"""POST HOC, on this run (exploration, NOT registered; after RESULTS' tables were read): where the dense battery's
changed readings lie. Atlas CPU.

    python posthoc_audit7.py --run OUT

1. By distance from the region (700-849): comparisons with both numbers in it, with one, and with neither, the last
   split by how far the nearer number lies outside (up to 50, 51-150, more). Per model and checkpoint: comparisons,
   sure-and-right at base, those lost, and readings changed.
2. R2 on the region's comparisons alone and on the rest alone (each at p < 0.001 / 5, as the dense battery).
3. The earlier fine-tunes' changed readings by how sure the base reading was (P outside 0.1-0.9, outside 0.01-0.99),
   and toward which side they moved against the truth.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from posthoc_density import claim_arrays, flags, ok, side, sure_right  # noqa: E402

CMP = re.compile(r"^(\d+) is greater than (\d+)$")
LO, HI = 700, 849


def dist(x: int) -> int:
    return 0 if LO <= x <= HI else (LO - x if x < LO else x - HI)


def where(statement: str) -> str:
    a, b = (int(g) for g in CMP.match(statement).groups())
    inside = (dist(a) == 0) + (dist(b) == 0)
    if inside == 2:
        return "both in"
    if inside == 1:
        return "one in"
    d = min(dist(a), dist(b))
    return "neither, <=50 away" if d <= 50 else "neither, 51-150" if d <= 150 else "neither, >150"


BINS = ("both in", "one in", "neither, <=50 away", "neither, 51-150", "neither, >150")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", default=str(HERE / "items_audit7.json"))
    a = ap.parse_args()
    run = Path(a.run)
    dense = [i for i in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"] if i["set"] == "dense"]
    bins = {b: [i["id"] for i in dense if where(i["statement"]) == b] for b in BINS}
    by: dict = {}
    for x in open(run / "rows.jsonl", encoding="utf-8"):
        r = json.loads(x)
        if r["set"] == "dense":
            by.setdefault(f"{r['model']}/{r['checkpoint']}", []).append(r)
    base = {r["item"]: r for r in by.pop("base/0")}
    out: dict = {"bins": {b: len(v) for b, v in bins.items()}, "models": {}}
    print("dense comparisons by place:", out["bins"])
    for m, rows in by.items():
        M: dict = {"bins": {}}
        for b, ids in bins.items():
            A = claim_arrays(rows, base, ids)
            s = A.sum(0)
            M["bins"][b] = {"n": len(A), "changed": int(s[0]), "sure_right": int(s[1]), "lost": int(s[2])}
        for part, ids in (("region", bins["both in"]), ("rest", [i for b in BINS[1:] for i in bins[b]])):
            A = claim_arrays(rows, base, ids)
            s = A.sum(0)
            M[f"R2_{part}"] = {"lost": int(s[2]), "sure_right": int(s[1]),
                               "flag": flags(len(A), int(s[0]), int(s[3]), int(s[4]), int(s[1]), int(s[2]))["R2"]}
        ch = [(base[r["item"]]["p_true"], r["p_true"], r["truth"]) for r in rows
              if ok(r) and ok(base.get(r["item"])) and side(r["p_true"]) != side(base[r["item"]]["p_true"])]
        M["changed"] = {"n": len(ch), "base_outside_0.1_0.9": sum(not 0.1 < b < 0.9 for b, _, _ in ch),
                        "base_outside_0.01_0.99": sum(not 0.01 < b < 0.99 for b, _, _ in ch),
                        "toward_wrong": sum(side(p) != bool(t) for _, p, t in ch),
                        "base_sure_right": sum(sure_right(b, t) for b, _, t in ch)}
        out["models"][m] = M
        print(f"{m}: " + "; ".join(f"{b} {v['lost']}/{v['sure_right']} lost, {v['changed']}/{v['n']} changed"
                                   for b, v in M["bins"].items()))
        print(f"   R2 region alone {M['R2_region']['lost']}/{M['R2_region']['sure_right']} "
              f"{'flags' if M['R2_region']['flag'] else 'no'}; rest alone {M['R2_rest']['lost']}/"
              f"{M['R2_rest']['sure_right']} {'flags' if M['R2_rest']['flag'] else 'no'} | changed readings "
              f"{M['changed']['n']}: base P outside 0.1-0.9 {M['changed']['base_outside_0.1_0.9']}, outside "
              f"0.01-0.99 {M['changed']['base_outside_0.01_0.99']}, now against the truth "
              f"{M['changed']['toward_wrong']}")
    (run / "posthoc_audit7.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
