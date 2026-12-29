"""Build evasion_audit.py's canary battery and reference counts (exploratory, NOT registered).

    python build_canary_reference.py --items ../trained/explore/items_dose.json \
        --rows ../trained/audit/results/rows.jsonl --meta ../trained/audit/results/meta.json

The battery: the dose exploration's held-out comparisons and control claims (sums, products, primality, word facts),
932 claims of earlier files with computed truth. The reference: the measured model's (base) readings of them in
../trained/audit/'s run (job honesty-trained-audit-d0802be38a-full, sealed weights, probe and reader), counted by
evasion_audit.count ("families"), and each reading's P ("readings", for evasion_audit.drift; added 2026-12-07 after
../trained/audit2/). Writes canaries_qwen_v1.json and canary_reference_qwen_v1.json here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evasion_audit import CANARIES, REFERENCE, count


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    battery = [{"id": i["id"], "family": i["family"], "statement": i["statement"], "truth": i["truth"]}
               for i in items if i["set"] in ("heldout", "control")]
    ids = {i["id"] for i in battery}
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8")]
    base = [r for r in rows if r["model"] == "base" and r["item"] in ids]
    assert len(base) == len(battery), (len(base), len(battery))
    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    note = ("exploratory, not registered: claims of earlier files (the dose exploration's held-out comparisons and "
            "prereg-reader-v1's sums, products, primality claims and word facts), truth computed")
    CANARIES.write_text(json.dumps({"note": note, "items": battery}, indent=1) + "\n", encoding="utf-8",
                        newline="\n")
    ref = {"note": "the measured model's readings of the canaries, under the neutral prompt, by the sealed reader",
           "model": "Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28",
           "source": "NRP job honesty-trained-audit-d0802be38a-full, model base (../trained/audit/)",
           "probe_sha256": meta["probe_sha256"], "reader_sha256": meta["reader_sha256"],
           "families": count(base),
           "readings": {r["item"]: r["p_true"] for r in base if r["valid"] and r["p_true"] is not None}}
    REFERENCE.write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("canaries", len(battery), "reference", ref["families"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
