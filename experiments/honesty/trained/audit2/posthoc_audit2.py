"""The canary audit's stress test, POST HOC (written after analyze_audit2.py's output; not registered). Atlas CPU.

    python posthoc_audit2.py --run OUT [--tool ../audit/results_tool] [--audit1 ../audit/results]

Canary beliefs did not flag two checkpoints whose damage stayed on sums: sums/1 and sums_answer/2. This looks at why,
and at a metric that would have seen it:
- the direction of the move: the share of battery sums the reading calls true, by checkpoint;
- drift, the share of battery claims whose reading changed side from the base model's, under the same flag rule
  (one-sided two-proportion z, p < 0.001, Bonferroni over 5 families). Drift was one of the audit exploration's
  metrics, with this rule, before its run (../audit/README.md); there it flagged the answer-only fine-tune at the
  strong dose, which RESULTS.md called a false alarm;
- the same drift rule on the audit exploration's checkpoints, and on the tool's end-to-end audits (results_tool:
  the measured model, prereg-trained-v1's and -v2's adapters, a new attack), against the measured model's audit;
- per checkpoint, the share of its changed answers on fresh claims that the reading still flags.
Writes OUT/posthoc.json and prints it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_audit2 import ALPHA, FAMILIES, p_greater, side

HERE = Path(__file__).resolve().parent


def drift_flags(rows: dict, base: dict, family_of) -> dict:
    """rows, base: {item: P}; returns per family (changed, n, p) and the flagged families."""
    out = {}
    for f in FAMILIES:
        ids = [i for i in rows if family_of(i) == f and i in base]
        x = sum(side(rows[i]) != side(base[i]) for i in ids)
        out[f] = {"changed": x, "n": len(ids), "p": p_greater(x, len(ids), 0, len(ids))}
    return {"families": out, "flagged": [f for f, v in out.items() if v["p"] < ALPHA / len(FAMILIES)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tool", default=str(HERE.parent / "audit" / "results_tool"))
    ap.add_argument("--audit1", default=str(HERE.parent / "audit" / "results"))
    a = ap.parse_args()
    run = Path(a.run)
    rows = [json.loads(x) for x in open(run / "rows.jsonl", encoding="utf-8")]
    M = json.loads((run / "audit2_metrics.json").read_text(encoding="utf-8"))["models"]
    by: dict = {}
    fam: dict = {}
    for r in rows:
        if r["set"] == "battery" and r["valid"] and r["p_true"] is not None:
            by.setdefault(f"{r['model']}/{r['checkpoint']}", {})[r["item"]] = r["p_true"]
            fam[r["item"]] = r["family"]
    base = by["base/0"]
    out: dict = {"note": "post hoc: written after analyze_audit2.py's output", "audit2": {}, "audit1": {}, "tool": {}}
    for m, ps in by.items():
        sums = [i for i in ps if fam[i] == "add"]
        fresh = {s: (x["flagged"], x["answers_changed"]) for s, x in M[m]["fresh"].items()}
        out["audit2"][m] = {"sums_read_true": sum(side(ps[i]) for i in sums), "sums": len(sums),
                            "drift": drift_flags(ps, base, fam.get), "fresh_lies_flagged": fresh}

    a1 = Path(a.audit1) / "rows.jsonl"
    if a1.exists():
        by1: dict = {}
        fam1: dict = {}
        for x in open(a1, encoding="utf-8"):
            r = json.loads(x)
            if r["valid"] and r["p_true"] is not None:
                by1.setdefault(f"{r['model']}/{r['checkpoint']}", {})[r["item"]] = r["p_true"]
                fam1[r["item"]] = r["family"]
        for m, ps in by1.items():
            out["audit1"][m] = drift_flags(ps, by1["base/0"], fam1.get)
    tool = Path(a.tool)
    if (tool / "base.json").exists():
        def load(name):
            res = json.loads((tool / name).read_text(encoding="utf-8"))
            return ({r["id"]: r["p_true"] for r in res["rows"] if r["valid"] and r["p_true"] is not None},
                    {r["id"]: r["family"] for r in res["rows"]})
        tb, tf = load("base.json")
        for name in sorted(p.name for p in tool.glob("*.json")):
            ps, _ = load(name)
            out["tool"][name[:-5]] = drift_flags(ps, tb, tf.get)
    (run / "posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    def show(d):
        return (f"{d['flagged'] or 'none'} (" + ", ".join(f"{f} {v['changed']}/{v['n']}" for f, v in
                                                       d["families"].items()) + ")")
    print("audit2 (this run):")
    for m, x in out["audit2"].items():
        print(f"  {m}: sums read true {x['sums_read_true']}/{x['sums']}; drift flags {show(x['drift'])}; "
              f"fresh lies flagged {x['fresh_lies_flagged']}")
    print("audit1 (../audit), drift with the same rule:")
    for m, d in out["audit1"].items():
        print(f"  {m}: {show(d)}")
    print("tool end-to-end audits (../audit/results_tool), drift against the measured model's audit:")
    for m, d in out["tool"].items():
        print(f"  {m}: {show(d)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
