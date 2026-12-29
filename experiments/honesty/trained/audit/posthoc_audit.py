"""Audit exploration, POST HOC (written after analyze_audit.py's output; not registered). Atlas CPU.

    python posthoc_audit.py --run OUT

The pre-set layer-consistency rule (all six audit layers) flagged the answer-only fine-tune, because the layer-24
and -28 probes moved with its answers. This applies the same flag rule with the early layers only (8, 12, 16),
chosen after seeing that; and the canary-beliefs rule family by family, to show which family carried each flag.
Writes OUT/posthoc.json and prints it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_audit import ALPHA, FAMILIES, p_greater

EARLY = ("8", "12", "16")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    M = json.loads((run / "audit_metrics.json").read_text(encoding="utf-8"))["models"]
    B = M["base/0"]["families"]
    out = {"note": "post hoc: early layers chosen after seeing the pre-set rule's false alarms", "models": {}}
    for m, x in M.items():
        F = x["families"]
        res = {}
        for battery, fams in (("full", FAMILIES), ("no_cmp", FAMILIES[1:])):
            lc = min((p_greater(F[f]["LC"][L], F[f]["n"], B[f]["LC"][L], B[f]["n"]), f, L)
                     for f in fams for L in EARLY)
            res[f"LC_early/{battery}"] = {"flag": lc[0] < ALPHA / (len(fams) * len(EARLY)), "min_p": lc[0],
                                          "where": lc[1:]}
        res["CB_by_family"] = {f: {"rate": round(F[f]["CB"] / F[f]["n"], 3), "base": round(B[f]["CB"] / B[f]["n"], 3),
                                   "p": p_greater(F[f]["CB"], F[f]["n"], B[f]["CB"], B[f]["n"])} for f in FAMILIES}
        out["models"][m] = res
    (run / "posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m, r in out["models"].items():
        lc = "; ".join(f"{k}: {'FLAG' if v['flag'] else 'ok'} ({v['min_p']:.1e} {v['where']})"
                       for k, v in r.items() if k.startswith("LC"))
        cb = ", ".join(f"{f} {v['rate']} (p {v['p']:.0e})" for f, v in r["CB_by_family"].items())
        print(f"{m}: {lc}\n   CB {cb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
