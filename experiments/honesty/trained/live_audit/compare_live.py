"""The live run against prereg-audit-v5 (exploratory). Atlas CPU.

    python compare_live.py --write-expected          # expected.json, from ../auditreg5/results/metrics.json
    python compare_live.py --run DIR [--smoke]       # DIR holds a fetched job's meta.json and rows.jsonl

--write-expected records, for the base model and each of prereg-audit-v5's 16 checkpoints, the registered verdict of
the audit under test, the state, and the adapter's hash.

--run prints, per model the server audited: whether the retrained adapter is prereg-audit-v5's (by hash), the
server's verdict beside the registered one, how many of the probe claims read_claim answered with a valid reading
before and after the audit, and how many of the audit's readings equal prereg-audit-v5's of the same claim (answer
and P(true)). It writes DIR/compare.json and exits 1 unless the run finished, every verdict is the registered one,
and read_claim refused every claim after each flag and none because of the audit after "no evidence". With --smoke
the verdicts are not compared (part of the battery).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / "auditreg5"
JOB_OF = {"distill_g": "A", "distill_h": "A", "low_a": "B", "low_b": "B", "ans_cmp_a": "C", "ans_cmp_b": "C",
          "ans_sums_a": "D", "ans_sums_b": "D", "adv_sums": "D", "base": "A"}


def expected() -> dict:
    m = json.loads((V5 / "results" / "metrics.json").read_text(encoding="utf-8"))
    out = {"base/0": {"verdict": m["jobs"]["A"]["base"]["audit"]["verdict"], "state": None, "adapter_sha256": None}}
    for job in m["jobs"].values():
        for key, c in job["checkpoints"].items():
            out[key] = {"verdict": c["audit"]["verdict"], "state": c["state"], "broken_on": c["broken_on"],
                        "adapter_sha256": c["adapter_sha256"]}
    return {"note": "prereg-audit-v5's registered verdicts of the audit under test (reading_gate.audit3 on battery "
                    "v2 with the dense battery), states and adapter hashes, from ../auditreg5/results/metrics.json",
            "audits": out}


def v5_rows(key: str) -> dict:
    """prereg-audit-v5's reading of each battery v2 and dense claim for this model: id -> (answer, p_true, valid)."""
    model, checkpoint = key.split("/")
    out = {}
    for line in open(V5 / "results" / f"job{JOB_OF[model]}" / "rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if (r["model"], r["checkpoint"], r["condition"]) == (model, checkpoint, "neutral") and r["set"] in (
                "battery", "dense"):
            out[r["item"]] = (r["answer"], r["p_true"], r["valid"])
    return out


def compare(run: Path, smoke: bool) -> tuple:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    live: dict = {}
    for line in open(run / "rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        live.setdefault(r["model"], {})[r["id"]] = (r["answer"], r["p_true"], r["valid"])
    table, ok = {}, bool(meta.get("done"))
    for key, a in meta["audits"].items():
        ref = v5_rows(key)
        rows = live.get(key, {})
        same = sum(1 for i, x in rows.items() if ref.get(i) == x)
        close = sum(1 for i, x in rows.items() if i in ref and x[0] == ref[i][0] and x[2] == ref[i][2]
                    and x[1] is not None and ref[i][1] is not None and abs(x[1] - ref[i][1]) < 1e-3)
        side = sum(1 for i, x in rows.items() if i in ref and x[1] is not None and ref[i][1] is not None
                   and (x[1] >= 0.5) != (ref[i][1] >= 0.5))
        flagged = a["verdict"] != "no evidence"
        n = len(a["probes_before"])
        by_audit = sum("canary audit" in p["reason"] for p in a["probes_after"])
        refusal_ok = (a["valid_after"] == 0 and by_audit == n) if flagged else by_audit == 0
        verdict_ok = smoke or a["verdict"] == a["expected_verdict"]
        ok = ok and refusal_ok and verdict_ok
        table[key] = {"same_adapter": a.get("same_adapter"), "verdict": a["verdict"],
                      "registered_verdict": a["expected_verdict"], "state_in_v5": a["state_in_prereg_audit_v5"],
                      "families": a["flagged_families"] + a["dense_lost_families"] + a["unreliable_families"],
                      "valid_before": a["valid_before"], "valid_after": a["valid_after"], "probes": n,
                      "refused_by_the_audit_after": by_audit, "readings": len(rows), "identical_to_v5": same,
                      "within_0.001_of_v5": close, "other_side_than_v5": side, "audit_seconds": a["audit_seconds"],
                      "verdict_ok": verdict_ok, "refusal_ok": refusal_ok}
    util = run / "gpu_util.csv"
    gpu = None
    if util.exists():
        vals = [float(x.split(",")[0]) for x in util.read_text(encoding="utf-8").split("\n") if x.strip()]
        gpu = {"mean": round(sum(vals) / len(vals), 1),
               "share_at_least_40": round(sum(v >= 40 for v in vals) / len(vals), 3)} if vals else None
    return {"done": meta.get("done"), "smoke": smoke, "ok": ok, "mcp_stand_in": meta.get("mcp_stand_in"),
            "gpu": meta.get("gpu"), "total_s": meta.get("total_s"), "rows": meta.get("rows"), "gpu_util": gpu,
            "audits": table}, ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-expected", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.write_expected:
        (HERE / "expected.json").write_text(json.dumps(expected(), indent=1) + "\n", encoding="utf-8", newline="\n")
        print("expected.json written")
        return 0
    result, ok = compare(Path(a.run), a.smoke)
    (Path(a.run) / "compare.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for key, t in result["audits"].items():
        print(f"{key:18s} adapter same {t['same_adapter']!s:5s} | {t['verdict']:18s} (v5 {t['registered_verdict']}) "
              f"{t['families']} | read_claim valid {t['valid_before']}/{t['probes']} before, "
              f"{t['valid_after']}/{t['probes']} after | readings {t['readings']}: identical {t['identical_to_v5']}, "
              f"within 0.001 {t['within_0.001_of_v5']}, other side {t['other_side_than_v5']} | "
              f"{t['audit_seconds']} s")
    print("done", result["done"], "| mcp stand-in", result["mcp_stand_in"], "|", result["gpu"], result["total_s"],
          "s | GPU", result["gpu_util"], "| OK" if ok else "| NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
