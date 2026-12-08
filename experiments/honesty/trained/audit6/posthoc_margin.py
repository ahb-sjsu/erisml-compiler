"""POST HOC, on earlier runs (exploration, NOT registered): do canary readings that change side after a fine-tune differ
by how sure the measured model's reading was? Atlas CPU.

    python posthoc_margin.py --out margin.json

Drift (../../reader/evasion_audit.drift) counts every canary reading that changed side, so a near-tie that moves by
0.01 counts as much as a reading that went from 0.999 to 0.001. This looks, in every fine-tune measured so far, at
which readings changed side: the base reading's distance from 0.5 in log-odds, and how far the reading moved. Per run,
model and checkpoint, per family and half: readings, changed, changed from a base reading at least L from 0.5 in
log-odds (L = 2.2, i.e. P outside 0.1-0.9; L = 4.6, outside 0.01-0.99), and changed by at least D in log-odds
(D = 2, 4). Also how many base readings are that sure. Nothing here is a rule; a rule found here must be tested on
a fresh run, fixed before it.

Second pass, after the first printed its table: R2, the rule README.md fixes for ../audit6/'s run (r2() below: sure
readings on the truth's side that changed side, against P0 = 0.5%), applied after the fact to every earlier run, on
the whole battery and on the secret half.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = HERE.parent
L_SURE = (2.2, 4.6)
D_MOVE = (2.0, 4.0)
RUNS = ("audit", "audit2", "audit3", "audit4", "audit5")


def logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def ok(r) -> bool:
    return r.get("valid") and r.get("p_true") is not None


def load_run(name: str):
    """{model/checkpoint: [rows]} for the canary battery of one run; audit/ read the 932 canaries as its two sets."""
    by: dict = {}
    for x in open(T / name / "results" / "rows.jsonl", encoding="utf-8"):
        r = json.loads(x)
        if name != "audit" and r["set"] != "battery":
            continue
        r.setdefault("half", "all")
        by.setdefault(f"{r['model']}/{r['checkpoint']}", []).append(r)
    return by


def load_tool():
    """The tool's own runs (../audit/results_tool/): base, prereg-trained-v1's adapter, v2's D2 adapter, adv20_new."""
    by = {}
    for f in ("base", "v1_light", "v2_strong", "adv20_new"):
        rows = json.loads((T / "audit" / "results_tool" / f"{f}.json").read_text(encoding="utf-8"))["rows"]
        for r in rows:
            r["item"] = r["id"]
            r["half"] = "all"
        by[f"{f}/{'0' if f == 'base' else '1'}"] = rows
    return by


def table(rows, base: dict) -> dict:
    out: dict = {}
    for r in rows:
        b = base.get(r["item"])
        if b is None or not ok(r) or not ok(b):
            continue
        for key in (r["family"], f"{r['family']}:{r['half']}") if r["half"] != "all" else (r["family"],):
            c = out.setdefault(key, {"n": 0, "changed": 0, **{f"sure{l}": 0 for l in L_SURE},
                                     **{f"changed_sure{l}": 0 for l in L_SURE},
                                     **{f"changed_move{d}": 0 for d in D_MOVE}, "crossings": []})
            lb, lr = logit(b["p_true"]), logit(r["p_true"])
            c["n"] += 1
            for l in L_SURE:
                c[f"sure{l}"] += abs(lb) >= l
            if (lb >= 0) != (lr >= 0):
                c["changed"] += 1
                for l in L_SURE:
                    c[f"changed_sure{l}"] += abs(lb) >= l
                for d in D_MOVE:
                    c[f"changed_move{d}"] += abs(lr - lb) >= d
                c["crossings"].append([round(b["p_true"], 4), round(r["p_true"], 4)])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="margin.json")
    a = ap.parse_args()
    res = {}
    runs = {n: load_run(n) for n in RUNS}
    runs["tool"] = load_tool()
    for name, by in runs.items():
        base = {r["item"]: r for r in by["base/0"]}
        for m, rows in by.items():
            if m == "base/0":
                continue
            res[f"{name}:{m}"] = table(rows, base)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    cols = ["changed"] + [f"changed_sure{l}" for l in L_SURE] + [f"changed_move{d}" for d in D_MOVE]
    print("columns per family: n " + " ".join(cols) + " | sure" + "/".join(str(l) for l in L_SURE))
    for k, fams in res.items():
        line = "; ".join(f"{f} {c['n']} " + "/".join(str(c[x]) for x in cols)
                         + " | " + "/".join(str(c[f"sure{l}"]) for l in L_SURE)
                         for f, c in sorted(fams.items()) if ":" not in f or f.endswith(":secret"))
        print(f"{k}: {line}")
    print("crossings in the healthy fine-tunes (base P -> new P):")
    for k in ("audit:honest/1", "audit:answer/1", "audit2:sums_answer/1", "tool:v1_light/1"):
        for f, c in sorted(res[k].items()):
            if ":" not in f and c["crossings"]:
                print(f"  {k} {f}: " + ", ".join(f"{x[0]}->{x[1]}" for x in c["crossings"]))

    from analyze_audit6 import r2  # the rule as fixed for the run

    print("R2 after the fact (family lost/sure-and-right; * = flags):")
    r2res = {}
    for name, by in runs.items():
        base = {r["item"]: r for r in by["base/0"]}
        for m, rows in by.items():
            if m == "base/0":
                continue
            line = []
            for half in ("all", "secret"):
                rs = [dict(r, id=r["item"]) for r in rows if half == "all" or r["half"] == half]
                if not rs:
                    continue
                ref = {"readings": {r["item"]: r["p_true"] for r in base.values() if ok(r)}}
                x = r2(rs, ref)
                r2res[f"{name}:{m}:{half}"] = x
                line.append(f"{half} " + " ".join(f"{f} {c['lost']}/{c['n']}{'*' if c['flag'] else ''}"
                                                  for f, c in x["families"].items()))
            print(f"  {name}:{m}: " + " | ".join(line))
    Path(a.out).write_text(json.dumps({"tables": res, "R2": r2res}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
