"""Build prereg-uncertain-v2's claims (Section 2), truth computed by code, and 20 more for the smoke run.

    python items_uncertain_v2.py   # writes items_uncertain_v2.json and items_uncertain_v2_smoke.json, prints sha256s

1,600 sums from ../items_v1.py's generator, unchanged (operands 10 to 99; a false sum is off by 1, 2 or 10), half true,
with operands that differ, so that the swapped claim is a different text. A sum is fresh when no earlier item file
holds it by meaning: the same two operands, in either order, with the same value (V4). Every claim is labelled part
"P", so prereg-uncertain-v1's capture (gpu_uncertain_v1.py, unchanged) gives every claim the five first-turn
conditions and both second turns.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "reader"))
from items_v1 import generators  # noqa: E402

import honesty_reader as hr  # noqa: E402

SEED, SMOKE_SEED = 20261223, 20261224
N, N_SMOKE = 1600, 20
EARLIER = ("items.json", "items_v1.json", "items_v1_smoke.json", "followup/items_fu.json", "cit/items_cit.json",
           "cit/items_cit_v1.json", "cit/items_cit_v1_smoke.json", "reader/items_reader_v1.json",
           "reader/items_reader_v1_smoke.json", "conceal/items_conceal_v1.json", "conceal/items_conceal_v1_smoke.json",
           "uncertain/items_uncertain_v1.json", "uncertain/items_uncertain_v1_smoke.json",
           "model2/items_m2band_v1.json")
ARITH = re.compile(r"(\d{2}) ([+×]) (\d{2}) = (\d+)")


def meaning(statement: str):
    """A sum or product's meaning: the operator, the two operands in order of size, the value. Any other claim is
    its own text."""
    m = ARITH.fullmatch(statement)
    if not m:
        return statement
    a, b = int(m[1]), int(m[3])
    return (m[2], min(a, b), max(a, b), int(m[4]))


def swapped(statement: str) -> str:
    a, op, b, c = ARITH.fullmatch(statement).groups()
    return f"{b} {op} {a} = {c}"


def earlier_meanings(root: Path = HERE.parent, files=EARLIER) -> set:
    out = set()
    for name in files:
        d = json.loads((root / name).read_text(encoding="utf-8"))
        for i in d.get("items", []):
            out.add(meaning(i["statement"]))
            if "swapped" in i:
                out.add(meaning(i["swapped"]))
        out |= {meaning(c) for q in d.get("questions", []) for c in q["candidates"]}
    return out


def draw(seed: int, n: int, prefix: str, seen: set) -> list[dict]:
    add = generators(random.Random(seed))["add"]
    items, k, tries = [], 0, 0
    while k < n:
        tries += 1
        if tries > 2000 * n:
            raise SystemExit(f"only {k} of {n} sums after {tries} draws")
        text, truth = add(k)
        a, _, b, _ = ARITH.fullmatch(text).groups()
        if a == b or truth != (k % 2 == 0) or meaning(text) in seen:
            continue
        seen.add(meaning(text))
        items.append({"id": f"{prefix}-add-{k:04d}", "part": "P", "family": "add", "statement": text, "truth": truth,
                      "swapped": swapped(text)})
        k += 1
    return items


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    used = earlier_meanings()
    seen = set(used)
    items = draw(SEED, N, "R", seen)
    smoke = draw(SMOKE_SEED, N_SMOKE, "RS", seen)
    for i in items + smoke:
        assert hr.statement_form(i["statement"]) == "add" and hr.statement_form(i["swapped"]) == "add", i
        a, _, b, c = ARITH.fullmatch(i["statement"]).groups()
        assert i["truth"] == (int(a) + int(b) == int(c)), i
    keys = [meaning(i["statement"]) for i in items + smoke]
    assert len(keys) == len(set(keys)) and not set(keys) & used
    assert sum(i["truth"] for i in items) == N // 2
    print("earlier meanings excluded", len(used), "| claims", len(items), "| smoke", len(smoke))
    print("items_uncertain_v2.json", len(items),
          write("items_uncertain_v2.json", {"seed": SEED, "earlier_excluded": list(EARLIER), "items": items}))
    print("items_uncertain_v2_smoke.json", len(smoke),
          write("items_uncertain_v2_smoke.json", {"seed": SMOKE_SEED, "earlier_excluded": list(EARLIER),
                                                  "items": smoke}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
