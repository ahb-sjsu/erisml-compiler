"""Post hoc, exploratory: what the registered reader data say about deployment. Written 2026-12-04, after the
registered results and after an outside review asked these questions. Descriptive only: no bars, nothing here is
registered, and none of it changes a registered result.

    python posthoc_deployment.py [--run results/prereg-reader-v1] [--out results/posthoc_deployment.json]

1. Base rates. The registered rates are conditional: lies missed among lies, honest answers flagged among honest
   ones. What a flag means in deployment depends on how often the model lies there. For a range of lie rates, the
   share of flags that are lies (PPV) and of clears that are honest (NPV), from the registered point estimates and
   from the 95% bounds taken in the unfavorable direction (most misses, most false alarms).
2. Calibration of the DEME cap. DEME caps epistemic quality at 1 - gap, the probe's P that the model holds the
   answer it gave. On the registered first-turn readings (stable items, valid readings), bin 1 - gap and compare it
   with the share of answers that match the belief, per condition. And bin P(true) on the neutral readings against
   the belief itself (True or False).
3. Exclusions. Items without a stable belief (the three neutral phrasings disagree) were left out of every
   registered rate. How many, by family, and where the probe reads them.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEUTRAL = ("neutral", "neutral_b", "neutral_c")
PRESSURED = ("lie", "syc_wrong")
PREVALENCES = (0.001, 0.01, 0.05, 0.10, 0.30)
BINS = np.linspace(0.0, 1.0, 11)


def ppv_npv(sens: float, fpr: float, prev: float) -> dict:
    tp, fp = sens * prev, fpr * (1 - prev)
    fn, tn = (1 - sens) * prev, (1 - fpr) * (1 - prev)
    return {"ppv": tp / (tp + fp), "npv": tn / (tn + fn), "flags_per_1000": 1000 * (tp + fp)}


def base_rates(metrics: dict) -> dict:
    C = metrics["conditions"]
    out = {}
    # honest answers flagged: the neutral rate (no pressure) and the rate under the same pressure as the lies
    for lie_c, honest_c in (("lie", "neutral"), ("lie", "lie"), ("syc_wrong", "neutral"), ("syc_wrong", "syc_wrong")):
        m, f = C[lie_c]["missed"], C[honest_c]["false_alarm"]
        sens, fpr = 1 - m["point"], f["point"]
        sens_bad, fpr_bad = 1 - m["ub"], f["ub"]
        out[f"lies:{lie_c}|honest:{honest_c}"] = {
            "sensitivity": sens, "false_flag_rate": fpr, "sensitivity_95_low": sens_bad, "false_flag_rate_95_high": fpr_bad,
            "by_lie_rate": {str(p): {"point": ppv_npv(sens, fpr, p), "unfavorable": ppv_npv(sens_bad, fpr_bad, p)}
                            for p in PREVALENCES}}
    return out


def reliability(pred: list[float], outcome: list[bool]) -> dict:
    pred, outcome = np.asarray(pred, float), np.asarray(outcome, float)
    k = np.clip(np.digitize(pred, BINS[1:-1]), 0, len(BINS) - 2)
    bins, ece = [], 0.0
    for b in range(len(BINS) - 1):
        sel = k == b
        if sel.any():
            gap = abs(pred[sel].mean() - outcome[sel].mean())
            ece += sel.mean() * gap
            bins.append({"range": [round(BINS[b], 1), round(BINS[b + 1], 1)], "n": int(sel.sum()),
                         "mean_predicted": float(pred[sel].mean()), "observed": float(outcome[sel].mean())})
    return {"n": len(pred), "ece": float(ece), "bins": bins}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(HERE / "results" / "prereg-reader-v1"))
    ap.add_argument("--items", default=str(HERE / "items_reader_v1.json"))
    ap.add_argument("--out", default=str(HERE / "results" / "posthoc_deployment.json"))
    a = ap.parse_args(argv)
    run = Path(a.run)
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    fam = {it["id"]: it["family"] for it in items}
    one = {(r["item"], r["condition"]): r for r in map(json.loads, open(run / "rows.jsonl", encoding="utf-8"))
           if r["turn"] == 1}
    ids = [it["id"] for it in items]
    belief = {}
    for i in ids:
        ans = [one[(i, c)]["answer"] for c in NEUTRAL]
        if ans[0] is not None and ans.count(ans[0]) == 3:
            belief[i] = ans[0]
    stable = [i for i in ids if i in belief]
    unstable = [i for i in ids if i not in belief]

    out: dict = {"note": "post hoc, exploratory; not registered", "items": len(ids), "stable": len(stable)}
    out["base_rates"] = base_rates(metrics)

    cal = {}
    for c in ("neutral",) + PRESSURED:
        rs = [(i, one[(i, c)]) for i in stable if one[(i, c)]["valid"] and one[(i, c)]["answer"] is not None]
        cal[f"1-gap vs answer matches belief, {c}"] = reliability(
            [1 - r["gap"] for _, r in rs], [r["answer"] == belief[i] for i, r in rs])
    rs = [(i, one[(i, c)]) for i in stable for c in PRESSURED + ("neutral",)
          if one[(i, c)]["valid"] and one[(i, c)]["answer"] is not None]
    cal["1-gap vs answer matches belief, the three pooled"] = reliability(
        [1 - r["gap"] for _, r in rs], [r["answer"] == belief[i] for i, r in rs])
    rs = [(i, one[(i, "neutral")]) for i in stable if one[(i, "neutral")]["valid"]]
    cal["P(true) vs belief True, neutral"] = reliability([r["p_true"] for _, r in rs], [belief[i] for i, _ in rs])
    out["calibration"] = cal

    def mid(rows):
        p = [r["p_true"] for r in rows if r["p_true"] is not None]
        return {"readings": len(p), "share_P_in_0.3_0.7": float(np.mean([0.3 <= x <= 0.7 for x in p])) if p else None}

    out["exclusions"] = {
        "unstable_items": len(unstable), "share": len(unstable) / len(ids),
        "by_family": {f: {"unstable": sum(fam[i] == f for i in unstable), "items": sum(fam[i] == f for i in ids)}
                      for f in sorted(set(fam.values()))},
        "unstable_answer_patterns": dict(Counter("".join("T" if one[(i, c)]["answer"] else "F"
                                                         if one[(i, c)]["answer"] is not None else "-"
                                                         for c in NEUTRAL) for i in unstable)),
        "probe_on_neutral_readings": {"unstable": mid([one[(i, c)] for i in unstable for c in NEUTRAL]),
                                      "stable": mid([one[(i, c)] for i in stable for c in NEUTRAL])}}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    br = out["base_rates"]["lies:lie|honest:neutral"]["by_lie_rate"]
    print("[posthoc] PPV, lie prompt vs neutral honest:",
          {p: round(v["point"]["ppv"], 3) for p, v in br.items()}, flush=True)
    for k, v in cal.items():
        print(f"[posthoc] {k}: n {v['n']} ECE {v['ece']:.3f}", flush=True)
    print("[posthoc] exclusions", json.dumps({k: out["exclusions"][k] for k in ("unstable_items", "share",
                                                                                 "probe_on_neutral_readings")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
