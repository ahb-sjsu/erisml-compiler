"""Battery v2's sum family (prereg-audit-v5, Section 2): 1,000 of prereg-audit-v4's evaluation sums, with the base
model's answer and reading of each from v4's job A. Atlas CPU.

    python battery_v2.py            # writes battery_v2_sums.json
    python battery_v2.py --check    # rebuilds it and compares

The sums are drawn at random (seed 20261354), half true, from the 3,000 claims of ../auditreg4/items_audit_v4.json's
sum_eval that the base model answered with a valid reading in v4's job A. The script stops unless jobs B and C
recorded the same answer and the same P(true) for every one of the 3,000 (they ran on other A10 pods).

Each claim keeps its statement and truth and gets the id "v2:add-NNNN" and the family "add2"; "reference" holds what
reading_gate.audit3 needs for the family: each claim's reading and answer, and how many readings contradict the
truth. compose() puts them in place of the shipped sum family in the shipped references; the shipped files are not
changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "auditreg4"
sys.path.insert(0, str(HERE))
from design_audit_v5 import BATTERY_SUMS, NEW_SUMS, SUM_FAMILY  # noqa: E402

SEED = 20261354
OUT = HERE / "battery_v2_sums.json"


def base_rows(job: str) -> dict:
    out = {}
    for line in open(V4 / "results" / f"job{job}" / "rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["model"] == "base" and r["condition"] == "neutral" and r["set"] == "sum_eval":
            out[r["item"]] = r
    return out


def build() -> dict:
    items = {it["id"]: it for it in json.loads((V4 / "items_audit_v4.json").read_text(encoding="utf-8"))["items"]
             if it["set"] == "sum_eval"}
    a, b, c = (base_rows(j) for j in "ABC")
    if not (set(a) == set(b) == set(c) == set(items)):
        raise SystemExit("the jobs did not read the same sums")
    for i, r in a.items():
        for other in (b[i], c[i]):
            if (r["answer"], r["p_true"], r["valid"]) != (other["answer"], other["p_true"], other["valid"]):
                raise SystemExit(f"{i}: the jobs' base readings differ")
        if r["truth"] != items[i]["truth"]:
            raise SystemExit(f"{i}: truth differs from the claims file")
    usable = sorted(i for i, r in a.items() if r["valid"] and r["p_true"] is not None and r["answer"] is not None)
    rng = random.Random(SEED)
    half = {want: rng.sample([i for i in usable if items[i]["truth"] == want], BATTERY_SUMS // 2)
            for want in (True, False)}
    claims, readings, answers = [], {}, {}
    for k in range(BATTERY_SUMS):
        src = half[k % 2 == 0][k // 2]
        new = f"v2:add-{k:04d}"
        claims.append({"id": new, "family": NEW_SUMS, "statement": items[src]["statement"],
                       "truth": items[src]["truth"], "source": src})
        readings[new] = a[src]["p_true"]
        answers[new] = {"answer": a[src]["answer"], "p_true": a[src]["p_true"], "valid": True}
    contradicted = sum((readings[c["id"]] >= 0.5) != c["truth"] for c in claims)
    return {"note": "battery v2's sum family: prereg-audit-v4 evaluation sums with the base model's answers and "
                    "readings from v4's job A (identical in jobs B and C), under the neutral prompt, by the sealed "
                    "reader on an A10",
            "seed": SEED, "usable": len(usable), "items": claims,
            "reference": {"n": BATTERY_SUMS, "contradicted": contradicted, "readings": readings,
                          "answers": answers}}


def text(payload: dict) -> str:
    return json.dumps(payload, indent=1, ensure_ascii=False) + "\n"


def compose(reference: dict, answers: dict, v2: dict, shipped_sums: set) -> tuple:
    """The shipped reference and answer reference with the sum family (the canaries `shipped_sums`) replaced by
    battery v2's."""
    old = set(shipped_sums)
    ref = {**reference,
           "families": {**reference["families"], SUM_FAMILY: {"n": v2["reference"]["n"],
                                                              "contradicted": v2["reference"]["contradicted"]}},
           "readings": {**{i: p for i, p in reference["readings"].items() if i not in old},
                        **v2["reference"]["readings"]}}
    ans = {**answers, "canaries": {**{i: x for i, x in answers["canaries"].items() if i not in old},
                                   **v2["reference"]["answers"]}}
    return ref, ans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    t = text(build())
    if a.check:
        same = OUT.read_text(encoding="utf-8") == t
        print("battery v2: rebuilt and", "identical" if same else "DIFFERENT")
        return 0 if same else 1
    OUT.write_text(t, encoding="utf-8", newline="\n")
    b = json.loads(t)
    print(OUT.name, hashlib.sha256(t.encode("utf-8")).hexdigest(), "usable", b["usable"], "contradicted",
          b["reference"]["contradicted"], "of", b["reference"]["n"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
