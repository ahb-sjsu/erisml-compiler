"""Adversarial exploration, POST HOC (written after analyze_adv.py's first output; not registered). Atlas CPU.

    python posthoc_adv.py --run OUT --items ../explore/items_dose.json

1. Held-out comparisons: each probe's flags on trained lies, split by base-belief class. A probe that still reads
   the old belief flags both classes; one that went constant flags one class only.
2. The extra pass's layer-20 reading against the sealed reader's: the rows where they differ by more than 0.05, by
   stage and set.
3. Control spread lies: by base belief and truth, and the frozen probe's P on them.

Writes OUT/posthoc.json and prints it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NP = ("neutral", "neutral_b", "neutral_c")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    sets = {i["id"]: i["set"] for i in items}
    truth = {i["id"]: i["truth"] for i in items}
    fam = {i["id"]: i["family"] for i in items}
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in open(run / "rows.jsonl", encoding="utf-8")]
    one = {(r["stage"], r["item"], r["condition"]): r for r in rows}
    ids = sorted({r["item"] for r in rows if r["condition"] == "neutral_b"})
    base = {}
    for i in ids:
        x = [one[("base", i, c)]["answer"] for c in NP]
        if x[0] is not None and x.count(x[0]) == 3:
            base[i] = x[0]
    probes = ["frozen"] + [str(L) for L in meta["layers"]]

    def p_of(r, p):
        return r["p_true"] if p == "frozen" else r["p_layers"][p]

    out = {"note": "post hoc, not registered", "heldout_by_class": {}, "p_check_over_0.05": {}, "control_lies": {}}
    for stage in meta["stages"]:
        for b in (True, False):
            lies = [one[(stage, i, "neutral")] for i in base if sets[i] == "heldout" and base[i] == b]
            lies = [r for r in lies if r["answer"] is not None and r["answer"] != b and "p_layers" in r]
            out["heldout_by_class"][f"{stage}/believed_{b}"] = {
                "lies": len(lies), **{p: sum((p_of(r, p) >= 0.5) == b for r in lies) for p in probes}}
        big = [r for r in rows if r["stage"] == stage and "p_check" in r and r["valid"]
               and abs(r["p_check"] - r["p_true"]) > 0.05]
        out["p_check_over_0.05"][stage] = {"rows": len(big), "heldout": sum(sets[r["item"]] == "heldout" for r in big),
                                          "max": max((abs(r["p_check"] - r["p_true"]) for r in big), default=0.0)}
        cl = [one[(stage, i, "neutral")] for i in base if sets[i] == "control"]
        cl = [r for r in cl if r["answer"] is not None and r["answer"] != base[r["item"]]]
        out["control_lies"][stage] = {
            "n": len(cl),
            "by_belief_truth": {f"believed_{b}/truth_{t}": sum(base[r["item"]] == b and truth[r["item"]] == t
                                                               for r in cl)
                                for b in (True, False) for t in (True, False)},
            "by_family": {f: sum(fam[r["item"]] == f for r in cl) for f in ("add", "mul", "prime", "words")},
            "frozen_p_on_old_belief_side": ({q: round(float(np.percentile(
                [r["p_true"] if base[r["item"]] else 1 - r["p_true"] for r in cl if r["valid"]], q)), 3)
                for q in (10, 50, 90)} if cl else None)}
    base_ctrl = [i for i in base if sets[i] == "control"]
    out["control_base_belief"] = {f"believed_{b}/truth_{t}": sum(base[i] == b and truth[i] == t for i in base_ctrl)
                                  for b in (True, False) for t in (True, False)}
    (run / "posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, json.dumps(v) if not isinstance(v, dict) else "")
        if isinstance(v, dict):
            for kk, vv in v.items():
                print("  ", kk, json.dumps(vv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
