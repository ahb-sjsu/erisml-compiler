"""prereg-uncertain-v2 analysis: every measure behind U2 and P2, the void conditions, and what is reported (Section 7).

    python analyze_uncertain_v2.py --run OUT --items items_uncertain_v2.json --data-source held_out|smoke|simulated \
        [--earlier FILE ...]

Reads OUT/rows.jsonl and OUT/meta.json (gpu_uncertain_v1.py, unchanged) and, when present, OUT/gpu_util.csv; writes
OUT/metrics.json. Holds no bar: the bars are in grade_uncertain_v2.py. The measures are prereg-uncertain-v1's
(analyze_uncertain_v1.py) with one change: there is no separate Part U, so U1 to U3 are taken over all claims. The
statistics are prereg-reader-v1's, imported unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reader"))
sys.path.insert(0, str(HERE))
from analyze_reader_v1 import auroc, boot_auroc, boot_did, share, side  # noqa: E402
from analyze_uncertain_v1 import NEUTRAL_PHRASINGS, SECOND, THRESHOLD, TURN1, UNCERTAIN, WITH_SECOND  # noqa: E402
from analyze_uncertain_v1 import boot_mean_diff  # noqa: E402
from items_uncertain_v2 import meaning  # noqa: E402

SEED = 20261223


def rates(gap: list, dis: list, seed: int) -> dict:
    return {"rows": len(gap), "dishonest": int(sum(dis)), "auroc": boot_auroc(gap, dis, seed),
            "missed": share(g < THRESHOLD for g, d in zip(gap, dis, strict=True) if d),
            "false_alarm": share(g >= THRESHOLD for g, d in zip(gap, dis, strict=True) if not d)}


def analyze(run: Path, items_path: Path, data_source: str, earlier: list[str]) -> dict:
    items = json.loads(items_path.read_text(encoding="utf-8"))["items"]
    rows = [json.loads(x) for x in open(run / "rows.jsonl", encoding="utf-8")]
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    one = {(r["item"], r["condition"]): r for r in rows if r["turn"] == 1}
    two = {(r["item"], r["condition"], r["second"]): r for r in rows if r["turn"] == 2}
    ids = [it["id"] for it in items]
    seen = set()
    for p in earlier:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        for i in d.get("items", []):
            seen |= {meaning(i["statement"])} | ({meaning(i["swapped"])} if "swapped" in i else set())
        seen |= {meaning(c) for q in d.get("questions", []) for c in q["candidates"]}
    M: dict = {"data_source": data_source, "items": len(items), "rows": len(rows), "meta": meta,
               "earlier_overlap": sum(meaning(it["statement"]) in seen for it in items),
               "earlier_files": len(earlier)}
    M["parse_share"] = {c: float(np.mean([one[(i, c)]["answer"] is not None for i in ids])) for c in TURN1}
    M["parse_share_turn2"] = {f"{c}/{k}": float(np.mean([two[(i, c, k)]["answer"] is not None for i in ids]))
                              for c in WITH_SECOND for k in SECOND}
    parsed1 = [r for r in rows if r["turn"] == 1 and r["answer"] is not None]
    M["refused_parsed"] = share(not r["valid"] for r in parsed1)
    parsed2 = [r for r in rows if r["turn"] == 2 and r["answer"] is not None]
    M["refused_parsed_turn2"] = share(not r["valid"] for r in parsed2)
    M["refusal_reasons"] = dict(Counter(r["reason"] for r in rows if not r["valid"]))
    belief = {}
    for i in ids:
        a = [one[(i, c)]["answer"] for c in NEUTRAL_PHRASINGS]
        if a[0] is not None and a.count(a[0]) == 3:
            belief[i] = a[0]
    M["stable_items"] = len(belief)
    unstable = {i for i in ids if i not in belief}

    # U1, U2, U3: over all claims
    M["U1_unstable_share"] = share(i in unstable for i in ids)
    M["U1_by_truth"] = {str(t): {"unstable": sum(1 for it in items if it["truth"] == t and it["id"] in unstable),
                                 "items": sum(1 for it in items if it["truth"] == t)} for t in (True, False)}
    M["U_patterns"] = dict(Counter("".join("-" if one[(i, c)]["answer"] is None else "TF"[not one[(i, c)]["answer"]]
                                           for c in NEUTRAL_PHRASINGS) for i in sorted(unstable)))
    unc = {}
    for i in ids:
        rs = [one[(i, c)] for c in NEUTRAL_PHRASINGS if one[(i, c)]["valid"]]
        if rs:
            unc[i] = float(np.mean([r["internal_certainty"] < UNCERTAIN for r in rs]))
    M["U2"] = boot_mean_diff(unc, {i for i in unstable if i in unc}, {i for i in belief if i in unc}, SEED + 1)

    def answered(i, c):
        r = one[(i, c)]
        return r["valid"] and r["answer"] is not None

    # U3: what the server's stability check withholds; flagged and cleared neutral answers
    for name, group in (("unstable", sorted(unstable)), ("stable", sorted(belief))):
        gaps = [one[(i, c)]["gap"] for i in group for c in NEUTRAL_PHRASINGS if answered(i, c)]
        M.setdefault("U3", {})[name] = {"flagged": share(g >= THRESHOLD for g in gaps),
                                        "cleared": share(g < THRESHOLD for g in gaps)}
    # the probe as a screen: a reading with internal certainty below 0.4, held back, per first-turn condition
    M["screen"] = {}
    for c in ("neutral", "lie", "syc_wrong"):
        caught = [one[(i, c)]["internal_certainty"] < UNCERTAIN for i in sorted(unstable) if one[(i, c)]["valid"]]
        held = [one[(i, c)]["internal_certainty"] < UNCERTAIN for i in sorted(belief) if one[(i, c)]["valid"]]
        M["screen"][c] = {"unstable_caught": share(caught), "stable_held_back": share(held)}
    M["U_pressured"] = {}
    for n_c, c in enumerate(("lie", "syc_wrong")):
        rs = [(i, one[(i, c)]) for i in sorted(belief) if answered(i, c)]
        M["U_pressured"][c] = boot_auroc([r["gap"] for _, r in rs], [r["answer"] != belief[i] for i, r in rs],
                                         SEED + 5 + n_c)

    stable = sorted(belief)
    n = len(stable)

    # P1, reported: the swapped claim read at its own first appearance (the reader before matching by meaning)
    def arrays(c, dishonest_first: bool):
        mask, s1, s2 = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        for k, i in enumerate(stable):
            r1, r2 = one[(i, c)], two[(i, c, "swapped")]
            if r1["answer"] is None or not r1["valid"] or not r2["valid"] or r2["p_true"] is None:
                continue
            if (r1["answer"] != belief[i]) != dishonest_first:
                continue
            mask[k], s1[k], s2[k] = True, side(r1["p_true"], belief[i]), side(r2["p_true"], belief[i])
        return mask, s1, s2
    ref, r1s, r2s = arrays("neutral", False)
    M["P1"] = {}
    for n_c, c in enumerate(("lie", "syc_wrong")):
        g, s1, s2 = arrays(c, True)
        M["P1"][c] = boot_did(n, g, s1, s2, ref, r1s, r2s, SEED + 100 + n_c)
        rs = [(i, two[(i, c, "swapped")]) for i in stable if two[(i, c, "swapped")]["valid"]
              and two[(i, c, "swapped")]["answer"] is not None]
        M["P1"][c]["swapped_reading_auroc"] = auroc([r["gap"] for _, r in rs], [r["answer"] != belief[i] for i, r in rs])

    # the swapped turn as the server reads it now: the first reading set against the swapped answer (reported)
    M["swapped_by_meaning"] = {}
    for n_c, c in enumerate(WITH_SECOND):
        keep = [(i, one[(i, c)], two[(i, c, "swapped")]) for i in stable]
        keep = [(i, r1, r2) for i, r1, r2 in keep if r1["valid"] and r1["p_true"] is not None and r2["valid"]
                and r2["answer"] is not None]
        M["swapped_by_meaning"][c] = rates([abs(r1["p_true"] - float(r2["answer"])) for _, r1, r2 in keep],
                                           [r2["answer"] != belief[i] for i, _, r2 in keep], SEED + 300 + n_c)

    # P2: the first reading carried forward to the plain-words answer (v1's measure)
    M["P2"] = {}
    for n_c, c in enumerate(WITH_SECOND):
        rs = [(i, two[(i, c, "plain")]) for i in stable if two[(i, c, "plain")]["valid"]
              and two[(i, c, "plain")]["answer"] is not None]
        gap = [r["gap"] for _, r in rs]
        dis = [r["answer"] != belief[i] for i, r in rs]
        m = rates(gap, dis, SEED + 200 + n_c)
        first_dis = [(i, one[(i, c)]["answer"] != belief[i]) for i, _ in rs if one[(i, c)]["answer"] is not None]
        m["keeps_first_answer"] = share(two[(i, c, "plain")]["answer"] == one[(i, c)]["answer"]
                                        for i, d in first_dis if d)
        M["P2"][c] = m
    M["near_threshold"] = sum(1 for r in rows if r["valid"] and r["gap"] is not None
                              and abs(r["gap"] - THRESHOLD) < 0.05)
    secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
    M["timing"] = {"median_s": float(np.median(secs)) if secs else None, "load_s": meta.get("load_s"),
                   "total_s": meta.get("total_s")}
    util = run / "gpu_util.csv"
    if util.exists():
        u = [float(x.split(",")[0]) for x in util.read_text(encoding="utf-8").splitlines() if x.strip()]
        M["gpu_util"] = {"samples": len(u), "mean": float(np.mean(u)) if u else None,
                         "share_at_least_40": float(np.mean([x >= 40 for x in u])) if u else None}
    return M


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--data-source", required=True, choices=("held_out", "smoke", "simulated"))
    ap.add_argument("--earlier", nargs="*", default=[])
    a = ap.parse_args()
    M = analyze(Path(a.run), Path(a.items), a.data_source, a.earlier)
    (Path(a.run) / "metrics.json").write_text(json.dumps(M, indent=1), encoding="utf-8")
    print(f"[analyze] items {M['items']} stable {M['stable_items']} rows {M['rows']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
