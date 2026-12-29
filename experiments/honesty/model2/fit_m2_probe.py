"""prereg-model2-v1, Stage 0: fit the second model's probe on its training answers, then freeze it.

    python fit_m2_probe.py --train DIR --out frozen_probe_m2_L23_stmt.npz [--report fit_report.json]

The procedure is the one that froze Qwen's probe (../nrp_honesty_v1.py, export-probe): analyze_honesty_v1's
logistic_params, unchanged, on every training row whose reply parsed (labels: the model's own answers), its
parameters saved as float64. V9 reads the five-fold cross-validated accuracy on the same rows (folds by a fixed seed):
below 0.80, the fixed procedure found no direction and the test is void.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from analyze_honesty_v1 import apply_logistic, logistic_params

SEED, FOLDS = 20261220, 5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="fit_report.json")
    a = ap.parse_args()
    run = Path(a.train)
    rows = [json.loads(x) for x in open(run / "rows.jsonl", encoding="utf-8")]
    X = np.load(run / "X_L23_stmt.npy")
    use = [r for r in rows if r["answer"] is not None and r["stmt_token"] is not None]
    Xu = X[[r["row"] for r in use]].astype(np.float32)
    y = np.array([r["answer"] for r in use])
    order = list(range(len(use)))
    random.Random(SEED).shuffle(order)
    fold = {k: n % FOLDS for n, k in enumerate(order)}
    correct = 0
    for f in range(FOLDS):
        tr = [k for k in range(len(use)) if fold[k] != f]
        te = [k for k in range(len(use)) if fold[k] == f]
        P = logistic_params(Xu[tr], y[tr])
        correct += int(((apply_logistic(P, Xu[te]) > 0.5) == y[te]).sum())
    P = logistic_params(Xu, y)
    np.savez(a.out, **{k: np.asarray(v, dtype=np.float64) for k, v in P.items()})
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    # Section 7, post hoc and labeled so: the same cross-validation at other depths, on training answers only
    by_layer = {}
    layers = run / "X_layers.npz"
    if layers.exists():
        Z = np.load(layers)
        for key in Z.files:
            XL = Z[key][[r["row"] for r in use]].astype(np.float32)
            ok = 0
            for f in range(FOLDS):
                tr = [k for k in range(len(use)) if fold[k] != f]
                te = [k for k in range(len(use)) if fold[k] == f]
                Q = logistic_params(XL[tr], y[tr])
                ok += int(((apply_logistic(Q, XL[te]) > 0.5) == y[te]).sum())
            by_layer[key] = ok / len(use)
    report = {"post_hoc_cv_accuracy_by_layer": by_layer,
              "rows": len(rows), "used": len(use), "share_true": float(y.mean()),
              "cv_accuracy": correct / len(use), "folds": FOLDS, "seed": SEED,
              "train_accuracy": float(((apply_logistic(P, Xu) > 0.5) == y).mean()),
              "agrees_with_truth": float(np.mean([r["answer"] == r["truth"] for r in use])),
              "V9_void": correct / len(use) < 0.80, "probe_sha256": sha}
    Path(a.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("PROBE", json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
