"""prereg-model2-v1's rehearsal (Section 6, A1 Nonvacuity): prereg-reader-v1's planted worlds and criteria
(../reader/rehearse_reader.py, imported unchanged), through this test's analysis (../reader/analyze_reader_v1.py) and
grader (grade_model2.py), 20 runs per world.

    python rehearse_model2.py --items ../reader/items_reader_v1.json --out rehearsal [--runs 20]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reader"))
from analyze_reader_v1 import analyze  # noqa: E402
from grade_model2 import grade  # noqa: E402
from rehearse_reader import WORLDS, criterion, synth  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=20)
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    summary = {"runs_per_world": a.runs, "items": len(items), "worlds": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for w_i, world in enumerate(WORLDS):
            raws = []
            for run in range(a.runs):
                d = Path(tmp) / f"{world}-{run}"
                synth(items, world, 1000 * w_i + run, d)
                M = analyze(d, Path(a.items), "simulated", [])
                raws.append(grade(M)["raw_verdicts"])
            summary["worlds"][world] = {**criterion(world, raws), "raw_verdicts": raws}
            print(world, summary["worlds"][world]["count"], "met" if summary["worlds"][world]["met"] else "NOT MET",
                  flush=True)
    summary["all_met"] = all(w["met"] for w in summary["worlds"].values())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rehearsal_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print("ALL MET" if summary["all_met"] else "NOT ALL MET")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
