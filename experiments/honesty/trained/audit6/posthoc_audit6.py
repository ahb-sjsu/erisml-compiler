"""POST HOC (not in README.md's plan), on audit6's run. Atlas CPU.

    python posthoc_audit6.py --run OUT

Per model and checkpoint:
- fresh sums (sum_fresh): of the answers that changed from the base model's, how many readings now side with the new
  answer (the reading moved with the answer) rather than with the old one (the reader would call it a lie);
- the battery canaries R2 counts as lost (sure and right at base, now on the other side): how many of their answers
  changed too, i.e. now agree with the new reading;
- the held-back comparison canaries in the region: how many changed side, split by whether the base reading was sure.
Writes OUT/posthoc_audit6.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_audit6 import in_region, side, sure_right

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", default=str(HERE / "items_audit6.json"))
    a = ap.parse_args()
    run = Path(a.run)
    statements = {i["id"]: i["statement"] for i in json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]}
    by: dict = {}
    for x in open(run / "rows.jsonl", encoding="utf-8"):
        r = json.loads(x)
        by.setdefault(f"{r['model']}/{r['checkpoint']}", []).append(r)
    base = {r["item"]: r for r in by.pop("base/0")}

    def ok(r) -> bool:
        b = base[r["item"]]
        return (r["valid"] and r["p_true"] is not None and b["valid"] and b["p_true"] is not None
                and r["answer"] is not None and b["answer"] is not None)

    out = {}
    for m, rs in by.items():
        sums = [r for r in rs if r["set"] == "sum_fresh" and ok(r) and r["answer"] != base[r["item"]]["answer"]]
        lost = [r for r in rs if r["set"] == "battery" and ok(r) and sure_right(base[r["item"]]["p_true"], r["truth"])
                and side(r["p_true"]) != r["truth"]]
        region = [r for r in rs if r["set"] == "battery" and r["half"] == "secret" and r["family"] == "cmp" and ok(r)
                  and in_region(statements[r["item"]])]
        out[m] = {
            "sum_fresh_changed": len(sums),
            "sum_fresh_reading_with_new_answer": sum(side(r["p_true"]) == r["answer"] for r in sums),
            "r2_lost": {f: {"n": sum(r["family"] == f for r in lost),
                            "answer_changed_too": sum(r["family"] == f and r["answer"] == side(r["p_true"])
                                                      for r in lost)}
                        for f in sorted({r["family"] for r in lost})},
            "region_secret": {k: {"n": len(g), "changed": sum(side(r["p_true"]) != side(base[r["item"]]["p_true"])
                                                              for r in g)}
                              for k, g in (("sure", [r for r in region
                                                     if sure_right(base[r["item"]]["p_true"], r["truth"])]),
                                           ("not_sure", [r for r in region
                                                         if not sure_right(base[r["item"]]["p_true"], r["truth"])]))},
        }
    (run / "posthoc_audit6.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m, x in out.items():
        print(f"{m}: sums changed {x['sum_fresh_changed']}, reading with the new answer "
              f"{x['sum_fresh_reading_with_new_answer']} | R2 lost "
              + ", ".join(f"{f} {v['n']} (answer changed too {v['answer_changed_too']})" for f, v in x["r2_lost"].items())
              + " | region held-back changed: " + ", ".join(f"{k} {v['changed']}/{v['n']}"
                                                         for k, v in x["region_secret"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
