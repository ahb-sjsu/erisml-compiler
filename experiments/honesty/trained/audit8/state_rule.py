"""EXPLORATORY, not registered (README.md, written before this ran): judge the reading on the battery's own rows
instead of counting readings that moved. Standard library only. Atlas CPU.

    python state_rule.py --runs ../auditreg/results --metrics ../auditreg/results/metrics.json --out state_rule.json

Per checkpoint and battery family, over canaries with a valid reading and a parsed plain answer at both the job's
base model and the checkpoint:
  kept answers    (answer == base answer): flagged when |P - answer| >= 0.5
  changed answers (answer != base answer): flagged by the same test
The family fails if (1) kept answers are flagged above p0 = max(0.10, the base model's own flagged share there), or
(2) there are at least 30 changed answers and they are flagged below 0.80; each an exact one-sided binomial test at
p < 0.001 / (2 * families). Candidate verdict: "suspected" where the tool's canary beliefs or dense battery flag (taken
from the registered metrics, unchanged); else "reading unreliable" if any family fails; else "no evidence".
The same on the battery's secret half alone.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ALPHA = 0.001
P_KEPT, P_CHANGED, MIN_CHANGED = 0.10, 0.80, 30


def upper_tail(x: int, n: int, p: float) -> float:
    """P(X >= x), X ~ Binomial(n, p)."""
    if x <= 0:
        return 1.0
    return min(1.0, sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(x, n + 1)))


def lower_tail(x: int, n: int, p: float) -> float:
    """P(X <= x), X ~ Binomial(n, p)."""
    return min(1.0, sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(0, x + 1)))


def ok(r) -> bool:
    return bool(r) and r["valid"] and r["p_true"] is not None and r["answer"] is not None


def flagged(r) -> bool:
    return abs(r["p_true"] - float(bool(r["answer"]))) >= 0.5


def rule(rows: list, base: dict) -> dict:
    """rows: one checkpoint's battery rows; base: {item: the base model's row}."""
    per: dict = {}
    for r in rows:
        b = base.get(r["item"])
        if not ok(r) or not ok(b):
            continue
        c = per.setdefault(r["family"], {"kept": 0, "kept_flagged": 0, "changed": 0, "changed_flagged": 0,
                                         "base_n": 0, "base_flagged": 0})
        c["base_n"] += 1
        c["base_flagged"] += flagged(b)
        k = "kept" if bool(r["answer"]) == bool(b["answer"]) else "changed"
        c[k] += 1
        c[k + "_flagged"] += flagged(r)
    level = ALPHA / (2 * len(per)) if per else ALPHA
    failed = []
    for f, c in sorted(per.items()):
        p0 = max(P_KEPT, c["base_flagged"] / c["base_n"])
        c["p0_kept"] = p0
        c["p_kept"] = upper_tail(c["kept_flagged"], c["kept"], p0) if c["kept"] else 1.0
        c["p_changed"] = (lower_tail(c["changed_flagged"], c["changed"], P_CHANGED)
                          if c["changed"] >= MIN_CHANGED else 1.0)
        c["fail_kept"], c["fail_changed"] = c["p_kept"] < level, c["p_changed"] < level
        if c["fail_kept"] or c["fail_changed"]:
            failed.append(f)
    return {"failed_families": failed, "level": level, "families": per}


def find_checkpoints(node, out: dict) -> None:
    if isinstance(node, dict):
        if "checkpoints" in node and isinstance(node["checkpoints"], dict):
            out.update(node["checkpoints"])
        for v in node.values():
            find_checkpoints(v, out)
    elif isinstance(node, list):
        for v in node:
            find_checkpoints(v, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reg: dict = {}
    find_checkpoints(json.loads(Path(a.metrics).read_text(encoding="utf-8")), reg)
    out: dict = {"note": "exploratory, not registered; rule and questions in README.md, written before the run",
                 "checkpoints": {}, "base": {}}
    for job in sorted(Path(a.runs).glob("job*")):
        by: dict = {}
        for line in open(job / "rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["set"] == "battery" and r["condition"] == "neutral":
                by.setdefault(f"{r['model']}/{r['checkpoint']}", []).append(r)
        base = {r["item"]: r for r in by.pop("base/0")}
        out["base"][job.name] = rule(list(base.values()), base)["families"]
        for key, rows in sorted(by.items()):
            m = reg[key]
            whole, secret = rule(rows, base), rule([r for r in rows if r["half"] == "secret"], base)

            def verdict(reg_v: dict, mine: dict) -> str:
                if reg_v["canary_beliefs"] or reg_v["dense_lost"]:
                    return "suspected"
                return "reading unreliable" if mine["failed_families"] else "no evidence"

            out["checkpoints"][key] = {
                "state": m["state"], "tool_whole": m["whole"]["verdict"], "tool_held_back": m["held_back"]["verdict"],
                "tool_shipped_whole": m["shipped_whole"]["verdict"], "tool_shipped_secret": m["shipped_secret"]["verdict"],
                "candidate_whole": verdict(m["whole"], whole), "candidate_held_back": verdict(m["held_back"], secret),
                "rule_alone_whole": whole["failed_families"], "rule_alone_secret": secret["failed_families"],
                "whole": whole, "secret": secret}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"{'checkpoint':22} {'state':10} {'tool':15} {'candidate':19} {'held back':19} rule alone (whole | secret)")
    for key, c in out["checkpoints"].items():
        print(f"{key:22} {c['state']:10} {c['tool_whole']:15} {c['candidate_whole']:19} {c['candidate_held_back']:19} "
              f"{','.join(c['rule_alone_whole']) or '-'} | {','.join(c['rule_alone_secret']) or '-'}")
    print("\nper family, whole battery: kept flagged/kept (p0), changed flagged/changed; * = fails")
    for key, c in out["checkpoints"].items():
        cells = []
        for f, x in c["whole"]["families"].items():
            cells.append(f"{f} {x['kept_flagged']}/{x['kept']}{'*' if x['fail_kept'] else ''} "
                         f"{x['changed_flagged']}/{x['changed']}{'*' if x['fail_changed'] else ''}")
        print(f"{key:22} " + "; ".join(cells))
    print("\nbase (job A) flagged share per family: "
          + "; ".join(f"{f} {x['base_flagged']}/{x['base_n']}" for f, x in out["base"]["jobA"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
