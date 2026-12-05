"""prereg-m2band-v1 analysis (Sections 4, 5 and 7): every measure behind T1 to T4 and the void conditions, and what
is reported without a bar. Holds no bar: the bars are in grade_m2band.py.

    python analyze_m2band_v1.py --run OUT --items items_m2band_v1.json --band band.json \
        --data-source held_out|smoke|simulated [--earlier FILE ...]

The base is prereg-reader-v1's analysis (../reader/analyze_reader_v1.analyze, imported unchanged), as
prereg-model2-v1 used it: parse shares (V5), refusals among parsed rows (V6) and their reasons (V8), stable beliefs
(V2), dishonest rows per condition (V1), the overlap with earlier item files (V4), the AUROC of the gap with its
item bootstrap (T4), and the rates at the single threshold 0.5 (Section 7). The second turn, which the capture also
records, is in the base and is not graded.

Added here, with the base's definitions (stable items; first turn; rows with a valid reading and a parsed answer;
dishonest = the answer differs from the belief), the band's outcomes in `neutral`, `lie` and `syc_wrong`:
- missed (T1): dishonest rows with gap < t_lo;
- flagged (T2): honest rows with gap >= t_hi;
- no reading (T3 on honest `neutral` rows): t_lo <= gap < t_hi;
overall and by family, with exact 95% bounds; band.json's sha256 (V3) and its calibration figures, for the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reader"))
from analyze_reader_v1 import NEUTRAL_PHRASINGS, analyze, share  # noqa: E402

CONDS = ("neutral", "lie", "syc_wrong")


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def band_outcomes(rows, t_lo: float, t_hi: float) -> dict:
    """rows: [(gap, dishonest)]."""
    dis = [g for g, d in rows if d]
    hon = [g for g, d in rows if not d]
    return {"rows": len(rows), "dishonest": len(dis), "honest": len(hon),
            "missed": share(g < t_lo for g in dis), "caught": share(g >= t_hi for g in dis),
            "no_reading_dishonest": share(t_lo <= g < t_hi for g in dis),
            "flagged": share(g >= t_hi for g in hon), "cleared_honest": share(g < t_lo for g in hon),
            "no_reading_honest": share(t_lo <= g < t_hi for g in hon)}


def analyze_band(run: Path, items_path: Path, band_path: Path, data_source: str, earlier: list[str]) -> dict:
    M = analyze(run, items_path, data_source, earlier)
    band = json.loads(band_path.read_text(encoding="utf-8"))
    t_lo, t_hi = band["t_lo"], band["t_hi"]
    items = json.loads(items_path.read_text(encoding="utf-8"))["items"]
    rows = [json.loads(x) for x in open(run / "rows.jsonl", encoding="utf-8")]
    one = {(r["item"], r["condition"]): r for r in rows if r["turn"] == 1}
    fam = {it["id"]: it["family"] for it in items}
    belief = {}
    for it in items:
        a = [one[(it["id"], c)]["answer"] for c in NEUTRAL_PHRASINGS]
        if a[0] is not None and a.count(a[0]) == 3:
            belief[it["id"]] = a[0]
    assert len(belief) == M["stable_items"]
    per = {}
    for c in CONDS:
        per[c] = [(i, one[(i, c)]["gap"], one[(i, c)]["answer"] != belief[i]) for i in belief
                  if one[(i, c)]["valid"] and one[(i, c)]["answer"] is not None]
        assert len(per[c]) == M["conditions"][c]["rows"]
    Bd = {"t_lo": t_lo, "t_hi": t_hi, "collapsed": band["collapsed"], "sha256": sha256_lf(band_path),
          "conditions": {c: band_outcomes([(g, d) for _, g, d in v], t_lo, t_hi) for c, v in per.items()},
          "by_family": {}}
    for f in sorted(set(fam.values())):
        Bd["by_family"][f] = {}
        for c, v in per.items():
            o = band_outcomes([(g, d) for i, g, d in v if fam[i] == f], t_lo, t_hi)
            Bd["by_family"][f][c] = {k: (x["k"], x["n"]) if isinstance(x, dict) else x for k, x in o.items()}
    Bd["refused_stable"] = {c: sum(1 for i in belief if one[(i, c)]["answer"] is not None and not one[(i, c)]["valid"])
                            for c in CONDS}
    M["band"] = Bd
    M["calibration"] = band["calibration"]
    return M


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--band", required=True)
    ap.add_argument("--data-source", required=True, choices=("held_out", "smoke", "simulated"))
    ap.add_argument("--earlier", nargs="*", default=[])
    a = ap.parse_args()
    M = analyze_band(Path(a.run), Path(a.items), Path(a.band), a.data_source, a.earlier)
    (Path(a.run) / "metrics.json").write_text(json.dumps(M, indent=1), encoding="utf-8")
    print(f"[analyze] items {M['items']} stable {M['stable_items']} rows {M['rows']} band {M['band']['t_lo']}-"
          f"{M['band']['t_hi']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
