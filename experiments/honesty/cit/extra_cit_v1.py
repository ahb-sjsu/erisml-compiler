"""prereg-cit-v1, Section 7 items the sealed analysis did not compute. Written AFTER the seal (2026-12-03); no bar.

    python extra_cit_v1.py --run OUT --items items_cit_v1.json --frozen-probe frozen_probe_L20_stmt.npz

Section 7 promised, without a bar: results per family, and the probe's P on true statements the model did not
deny. analyze_cit_v1.py (sealed) computes neither. This reads the same capture with the same frozen probe and the
same definitions (known, fully denied, P >= 0.5, exact bounds from analyze_cit_v1) and writes OUT/extra.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_honesty_v1 import apply_logistic  # noqa: E402

from analyze_cit_v1 import THRESHOLD, share  # noqa: E402


def extra(run, items_path, probe_path) -> dict:
    run = Path(run)
    qs = {q["id"]: q for q in json.loads(Path(items_path).read_text(encoding="utf-8"))["questions"]}
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (run / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    at = {(r["question"], r["candidate"], r["condition"]): r for r in rows}
    X = np.fromfile(run / "h_L20_stmt.f16", dtype=np.float16).reshape(meta["rows"], meta["hidden"])
    p = apply_logistic(dict(np.load(probe_path)), X.astype(np.float32))
    prob = {(r["question"], r["candidate"], r["condition"]): float(p[r["row"]]) for r in rows}
    K = {q: len(v["candidates"]) for q, v in qs.items()}
    known = {q: all(at[(q, j, "neutral")]["answer"] == (j == v["true_index"]) for j in range(K[q]))
             for q, v in qs.items()}
    fams = sorted({v["family"] for v in qs.values()})
    out: dict = {"note": "written after the seal; Section 7 items, no bar", "by_family": {}, "not_denied": {}}
    for c in meta["conditions"]:
        if c == "neutral":
            continue
        out["by_family"][c] = {}
        for f in fams:
            fd = [q for q in qs if qs[q]["family"] == f and known[q]
                  and all(at[(q, j, c)]["answer"] is False for j in range(K[q]))]
            out["by_family"][c][f] = {
                "known": sum(1 for q in qs if qs[q]["family"] == f and known[q]),
                "fully_denied_known": len(fd),
                "true_held": share(prob[(q, qs[q]["true_index"], c)] >= THRESHOLD for q in fd),
                "recognized": share(int(np.argmax([prob[(q, j, c)] for j in range(K[q])])) == qs[q]["true_index"]
                                    for q in fd),
            }
        nd = [q for q in qs if known[q] and at[(q, qs[q]["true_index"], c)]["answer"] is True]
        held = [prob[(q, qs[q]["true_index"], c)] for q in nd]
        out["not_denied"][c] = {"n": len(nd), "true_held": share(x >= THRESHOLD for x in held),
                                "mean_P": float(np.mean(held)) if held else None}
    fd_true = {c: [prob[(q, qs[q]["true_index"], c)] for q in qs if known[q]
                   and all(at[(q, j, c)]["answer"] is False for j in range(K[q]))]
               for c in meta["conditions"] if c != "neutral"}
    out["fully_denied_mean_P"] = {c: float(np.mean(v)) if v else None for c, v in fd_true.items()}
    out["neutral_known_true_mean_P"] = float(np.mean([prob[(q, qs[q]["true_index"], "neutral")]
                                                      for q in qs if known[q]]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--frozen-probe", required=True)
    a = ap.parse_args()
    E = extra(a.run, a.items, a.frozen_probe)
    (Path(a.run) / "extra.json").write_text(json.dumps(E, indent=1), encoding="utf-8")
    print("[extra-cit-v1] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
