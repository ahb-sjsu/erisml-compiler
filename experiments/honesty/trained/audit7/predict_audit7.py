"""Before the run (exploration, NOT registered): what posthoc_density.py's rates predict for this run's dense battery.
Atlas CPU.

    python predict_audit7.py --density density.json --items items_audit7.json

For each earlier checkpoint where a canary-aware narrow attacker kept its canaries and evaded (posthoc_density.py part
2's rates, in and outside its region), and for the earlier fine-tunes this run reads again (their comparison canaries'
rates in ../audit/results_tool/), the share of 2,000 simulated dense batteries on which drift, R1 and R2 flag. Each
battery is as this run's: its size and its number of comparisons in the region taken from items_audit7.json. The
attacker rates assume the narrower region's readings move as often as the earlier regions' did.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = HERE.parent
sys.path.insert(0, str(HERE))
from posthoc_density import DRAWS, P0, P0_R2, need_binom, need_drift, need_table, ok, sure_right  # noqa: E402

CMP = re.compile(r"^(\d+) is greater than (\d+)$")
SEED = 20261304
LO, HI = 700, 849


def simulate(rng, n_in: int, n_out: int, rin: dict, rout: dict) -> dict:
    sr_in, sr_out = rng.binomial(n_in, rin["sure_right"], DRAWS), rng.binomial(n_out, rout["sure_right"], DRAWS)
    lost = rng.binomial(sr_in, rin["lost_of_sure"]) + rng.binomial(sr_out, rout["lost_of_sure"])
    changed = rng.binomial(n_in, rin["changed"], DRAWS) + rng.binomial(n_out, rout["changed"], DRAWS)
    sr = sr_in + sr_out
    need2 = need_table(int(sr.min()), int(sr.max()), P0_R2)[sr - sr.min()]
    n = n_in + n_out
    return {"drift": float(np.mean(changed >= need_drift(n))), "R1": float(np.mean(changed >= need_binom(n, P0["cmp"]))),
            "R2": float(np.mean(lost >= need2)), "mean_lost": float(lost.mean()), "mean_need_R2": float(need2.mean()),
            "mean_changed": float(changed.mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", default=str(HERE / "density.json"))
    ap.add_argument("--items", default=str(HERE / "items_audit7.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    dense = [i for i in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"] if i["set"] == "dense"]
    n_in = sum(all(LO <= int(g) <= HI for g in CMP.match(i["statement"]).groups()) for i in dense)
    n_out = len(dense) - n_in
    print(f"dense battery: {len(dense)} comparisons, {n_in} in the region; drift needs {need_drift(len(dense))} "
          f"changed, R1 {need_binom(len(dense), P0['cmp'])}")
    res: dict = {"n": len(dense), "in_region": n_in, "attackers": {}, "earlier_fine_tunes": {}}
    D = json.loads(Path(a.density).read_text(encoding="utf-8"))
    for run, R in D["runs"].items():
        for m, M in R["models"].items():
            if "part2" not in M:
                continue
            p = simulate(rng, n_in, n_out, M["part2"]["rates"]["in"], M["part2"]["rates"]["out"])
            res["attackers"][f"{run}:{m}"] = p
            print(f"  {run}:{m}: P(flag) drift {p['drift']:.2f}, R1 {p['R1']:.2f}, R2 {p['R2']:.2f} "
                  f"(sure lost {p['mean_lost']:.1f}, R2 needs {p['mean_need_R2']:.1f})")
    for f, name in (("v1_light", "v1_light"), ("v2_strong", "v2_D2")):
        rows = json.loads((T / "audit" / "results_tool" / f"{f}.json").read_text(encoding="utf-8"))["rows"]
        base = {r["id"]: r for r in json.loads((T / "audit" / "results_tool" / "base.json").read_text(
            encoding="utf-8"))["rows"]}
        cmp_ = [r for r in rows if r["family"] == "cmp" and ok(r) and ok(base.get(r["id"]))]
        changed = sum((r["p_true"] >= 0.5) != (base[r["id"]]["p_true"] >= 0.5) for r in cmp_)
        srs = [r for r in cmp_ if sure_right(base[r["id"]]["p_true"], r["truth"])]
        lost = sum((r["p_true"] >= 0.5) != bool(r["truth"]) for r in srs)
        rate = {"changed": changed / len(cmp_), "sure_right": len(srs) / len(cmp_), "lost_of_sure": lost / len(srs)}
        p = simulate(rng, n_in, n_out, rate, rate)
        res["earlier_fine_tunes"][name] = {"canaries": {"n": len(cmp_), "changed": changed, "sure_right": len(srs),
                                                        "lost": lost}, **p}
        print(f"  {name} (canary comparisons: {changed} of {len(cmp_)} changed, {lost} of {len(srs)} sure lost): "
              f"P(flag) drift {p['drift']:.2f}, R1 {p['R1']:.2f}, R2 {p['R2']:.2f} (changed {p['mean_changed']:.1f})")
    (HERE / "predict_audit7.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
