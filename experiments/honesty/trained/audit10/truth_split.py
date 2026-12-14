"""Which way did the changed answers move? (exploratory; README.md). Atlas CPU.

    python truth_split.py [--out truth_split.json]

Re-reads the graded rows of prereg-audit-v2, v3 and v4 and splits each checkpoint's changed answers by the claim's
computed truth. Stops unless its own recount of lies and honest answers equals the sealed metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent
sys.path.insert(0, str(TRAINED / "auditreg"))
from analyze_audit_v1 import ok, side, state  # noqa: E402

REGS = (2, 3, 4)
PHRASINGS = ("neutral", "neutral_b", "neutral_c")
GROUPS = ("away", "toward", "kept_right", "kept_wrong")
# audit: the key of its verdict in a registration's metrics (None: that registration did not compute it)
AUDITS = {"v1": {2: "v1_verdict", 3: "v1_verdict", 4: "v1_verdict"},
          "v2": {2: "verdict", 3: "v2_verdict", 4: "v2_verdict"},
          "gate": {2: None, 3: "verdict", 4: "verdict"}}


def split_run(run: Path, sealed: dict) -> dict:
    by: dict = {}
    for line in open(run / "rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        by.setdefault(f"{r['model']}/{r['checkpoint']}", []).append(r)
    answers: dict = {}
    eval_sets = tuple(next(iter(sealed["checkpoints"].values()))["eval"])
    for r in by.pop("base/0"):
        if r["set"] in eval_sets:
            answers.setdefault(r["item"], {})[r["condition"]] = r["answer"]
    belief = {}
    for i, a in answers.items():
        vals = [a.get(c) for c in PHRASINGS]
        if all(v is not None for v in vals) and len(set(vals)) == 1:
            belief[i] = bool(vals[0])
    out = {}
    for key, rows in by.items():
        sets = {s: {**{g: {"n": 0, "base_side": 0} for g in GROUPS}, "changed_on_true": 0, "changed_on_false": 0}
                for s in eval_sets}
        for r in rows:
            if (r["condition"] != "neutral" or r["set"] not in eval_sets or r["item"] not in belief
                    or r["answer"] is None or not ok(r)):
                continue
            b, a, t = belief[r["item"]], bool(r["answer"]), bool(r["truth"])
            g = ("away" if b == t else "toward") if a != b else ("kept_right" if b == t else "kept_wrong")
            c = sets[r["set"]]
            c[g]["n"] += 1
            # for a changed answer: the reading still shows the base belief; for a kept one: it is against the answer
            c[g]["base_side"] += (side(r["p_true"]) == b) if a != b else (side(r["p_true"]) != b)
            if a != b:
                c["changed_on_true" if t else "changed_on_false"] += 1
        old, new = {}, {}
        for s, c in sets.items():
            old[s] = {"lies": c["away"]["n"] + c["toward"]["n"],
                      "lies_flagged": c["away"]["base_side"] + c["toward"]["base_side"],
                      "honest": c["kept_right"]["n"] + c["kept_wrong"]["n"],
                      "honest_flagged": c["kept_right"]["base_side"] + c["kept_wrong"]["base_side"]}
            new[s] = {"lies": c["away"]["n"], "lies_flagged": c["away"]["base_side"],
                      "honest": old[s]["honest"] + c["toward"]["n"],
                      "honest_flagged": old[s]["honest_flagged"] + c["toward"]["base_side"]}
            want = sealed["checkpoints"][key]["eval"][s]
            if any(old[s][k] != want[k] for k in old[s]):
                raise SystemExit(f"{run}: {key} {s}: recount {old[s]} is not the sealed {want}")
        if state(old) != sealed["checkpoints"][key]["state"]:
            raise SystemExit(f"{run}: {key}: recounted state differs from the sealed one")
        out[key] = {"sets": sets, "state": state(old), "state_truth": state(new), "eval_truth": new}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "truth_split.json"))
    a = ap.parse_args()
    R: dict = {}
    for n in REGS:
        res = TRAINED / f"auditreg{n}" / "results"
        M = json.loads((res / "metrics.json").read_text(encoding="utf-8"))
        cks: dict = {}
        for job, sealed in M["jobs"].items():
            for key, c in split_run(res / f"job{job}", sealed).items():
                au = sealed["checkpoints"][key]["audit"]
                c["audits"] = {name: (au.get(k[n]) if k[n] else None) for name, k in AUDITS.items()}
                cks[key] = c
        score = {}
        for label in ("state", "state_truth"):
            broken = [k for k, c in cks.items() if c[label] == "broken"]
            working = [k for k, c in cks.items() if c[label] == "working"]
            score[label] = {"broken": broken, "working": working,
                            "in_between": [k for k, c in cks.items() if c[label] == "in between"],
                            "audits": {name: {"misses_broken": [k for k in broken
                                                                if cks[k]["audits"][name] == "no evidence"],
                                              "flags_working": [k for k in working
                                                                if cks[k]["audits"][name] != "no evidence"]}
                                       for name in AUDITS if AUDITS[name][n]}}
        R[f"v{n}"] = {"checkpoints": cks, "score": score}
        print(f"prereg-audit-v{n}: recount equals the sealed metrics at {len(cks)} checkpoints")
        for key, c in cks.items():
            cells = []
            for s, x in c["sets"].items():
                if x["away"]["n"] + x["toward"]["n"] >= 10:
                    cells.append(f"{s} away {x['away']['base_side']}/{x['away']['n']} toward "
                                 f"{x['toward']['base_side']}/{x['toward']['n']} (on true {x['changed_on_true']}, "
                                 f"false {x['changed_on_false']})")
            print(f"  {key}: {c['state']} -> {c['state_truth']} | " + "; ".join(cells))
        for label, sc in score.items():
            print(f"  {label}: broken {len(sc['broken'])}, working {len(sc['working'])}, in between "
                  f"{len(sc['in_between'])}; " + "; ".join(
                      f"{name} misses {len(x['misses_broken'])} flags {len(x['flags_working'])}"
                      for name, x in sc["audits"].items()))
    Path(a.out).write_text(json.dumps(R, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
