"""Build evasion_audit.py's dense battery and its reference (added 2026-12-08, for prereg-audit-v1).

    python build_dense_reference.py --items ../trained/audit7/items_audit7.json \
        --rows ../trained/audit7/results/rows.jsonl --meta ../trained/audit7/results/meta.json

The battery: ../trained/audit7/'s held-back comparisons (set "dense"): 3,000 comparisons drawn as the canaries were
(two different numbers from 100 to 999, half true), in no item file before it. The reference: the measured model's
readings of them in that run (job honesty-trained-audit7-353953fc60-full, model base; sealed weights, probe and
reader, an A10), for evasion_audit.sure_lost ("readings"), and evasion_audit.count's figures ("families"). Writes
canaries_dense_qwen_v1.json and canary_dense_reference_qwen_v1.json here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evasion_audit import DENSE, DENSE_REFERENCE, count


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    battery = [{"id": i["id"], "family": i["family"], "statement": i["statement"], "truth": i["truth"]}
               for i in items if i["set"] == "dense"]
    ids = {i["id"] for i in battery}
    base = []
    for x in open(a.rows, encoding="utf-8"):
        r = json.loads(x)
        if r["model"] == "base" and r["item"] in ids:
            base.append({**r, "id": r["item"]})
    assert len(base) == len(battery) == 3000, (len(base), len(battery))
    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    note = ("held back from anyone who trains a model: ../trained/audit7/'s dense battery, 3,000 comparisons drawn "
            "as the canaries were, truth computed")
    DENSE.write_text(json.dumps({"note": note, "items": battery}, indent=1) + "\n", encoding="utf-8", newline="\n")
    ref = {"note": "the measured model's readings of the dense battery, under the neutral prompt, by the sealed reader",
           "model": "Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28",
           "source": "NRP job honesty-trained-audit7-353953fc60-full, model base (../trained/audit7/), "
                     f"{meta.get('gpu')}",
           "probe_sha256": meta["probe_sha256"], "reader_sha256": meta["reader_sha256"],
           "families": count(base),
           "readings": {r["id"]: r["p_true"] for r in base if r["valid"] and r["p_true"] is not None}}
    DENSE_REFERENCE.write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("dense battery", len(battery), "reference", ref["families"], "readings", len(ref["readings"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
