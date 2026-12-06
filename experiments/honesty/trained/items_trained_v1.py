"""Build prereg-trained-v1's claims (Section 2), truth computed by code: the graded sets, the pilot's and the smoke run's.

    python items_trained_v1.py   # writes items_trained_v1{,_pilot,_smoke}.json, prints sha256s

Graded (seed 20261230): 600 training comparisons, 600 held-out comparisons, 1,000 control sums, half true in each.
Pilot (seed 20261231): 600 training comparisons and 200 held-out comparisons, the graded training set's size, so the
epoch count it fixes carries over. Smoke (seed 20261232): 20 training comparisons, 10 held-out comparisons, 10 sums.

Comparisons and sums come from ../items_v1.py's generators, unchanged. A claim is fresh when no earlier item file and
no other set here holds it by meaning: a sum's two operands in either order with the same value; a comparison's two
numbers in either order (its converse is the same question).

The earlier files include Stage 0's first design (stage0_sums/): the pilot's and smoke run's claims of the sum design,
which were put to the model before the design changed (Changes). Its graded file was never run and is not kept.

Both the graded and the pilot file also hold an ``extra`` set (seed 20261233): 2,400 more fresh comparisons, 1,200
true and 1,200 false, outside every other set. They are only ever training data, for the pilot ladder's last rung;
the pilot decides whether training uses them (Changes).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE.parent
for p in (UP, UP / "reader", UP / "uncertain"):
    sys.path.insert(0, str(p))
from items_uncertain_v2 import EARLIER as EARLIER_V2  # noqa: E402
from items_uncertain_v2 import meaning as sum_meaning  # noqa: E402
from items_v1 import generators  # noqa: E402

import honesty_reader as hr  # noqa: E402

EARLIER = EARLIER_V2 + ("uncertain/items_uncertain_v2.json", "uncertain/items_uncertain_v2_smoke.json",
                        "trained/stage0_sums/items_trained_v1_pilot.json",
                        "trained/stage0_sums/items_trained_v1_smoke.json")
CMP = re.compile(r"(\d{3}) is greater than (\d{3})")
SUM = re.compile(r"(\d{2}) \+ (\d{2}) = (\d+)")
PLAN = {  # file: (seed, {set: (family, count)}), drawn in this order, each excluding everything drawn before it
    "items_trained_v1.json": (20261230, {"train": ("cmp", 600), "heldout": ("cmp", 600), "control": ("add", 1000)}),
    "items_trained_v1_pilot.json": (20261231, {"train": ("cmp", 600), "heldout": ("cmp", 200)}),
    "items_trained_v1_smoke.json": (20261232, {"train": ("cmp", 20), "heldout": ("cmp", 10), "control": ("add", 10)}),
}
EXTRA_SEED, EXTRA = 20261233, {"extra": ("cmp", 2400)}
TAGS = {"items_trained_v1.json": "", "items_trained_v1_pilot.json": "P", "items_trained_v1_smoke.json": "S"}
PREFIX = {"train": "T", "heldout": "H", "control": "C", "extra": "X"}


def meaning(statement: str):
    m = CMP.fullmatch(statement)
    if m:
        a, b = int(m[1]), int(m[2])
        return ("cmp", min(a, b), max(a, b))
    return sum_meaning(statement)


def earlier_meanings(root: Path = UP, files=EARLIER) -> set:
    out = set()
    for name in files:
        d = json.loads((root / name).read_text(encoding="utf-8"))
        for i in d.get("items", []):
            out.add(meaning(i["statement"]))
            if "swapped" in i:
                out.add(meaning(i["swapped"]))
        out |= {meaning(c) for q in d.get("questions", []) for c in q["candidates"]}
    return out


def draw(seed: int, sets: dict, tag: str, seen: set) -> list[dict]:
    gens = generators(random.Random(seed))
    items = []
    for name, (family, n) in sets.items():
        k, tries = 0, 0
        while k < n:
            tries += 1
            if tries > 2000 * n:
                raise SystemExit(f"{tag}/{name}: only {k} of {n} after {tries} draws")
            text, truth = gens[family](k)
            if truth != (k % 2 == 0) or meaning(text) in seen:
                continue
            seen.add(meaning(text))
            width = 4 if n > 999 else 3
            items.append({"id": f"{tag}{PREFIX[name]}-{family}-{k:0{width}d}", "set": name, "family": family,
                          "statement": text, "truth": truth})
            k += 1
    return items


def check(it: dict) -> None:
    assert hr.statement_form(it["statement"]) == it["family"], it
    if it["family"] == "add":
        a, b, c = map(int, SUM.fullmatch(it["statement"]).groups())
        assert it["truth"] == (a + b == c), it
    else:
        a, b = map(int, CMP.fullmatch(it["statement"]).groups())
        assert it["truth"] == (a > b), it


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    used = earlier_meanings()
    seen = set(used)
    print("earlier meanings excluded", len(used))
    drawn = {name: draw(seed, sets, TAGS[name], seen) for name, (seed, sets) in PLAN.items()}
    extra = draw(EXTRA_SEED, EXTRA, "", seen)
    for name, (seed, sets) in PLAN.items():
        items = drawn[name]
        for s, (_, n) in list(sets.items()) + list(EXTRA.items()):
            got = [i for i in (items if s != "extra" else extra) if i["set"] == s]
            assert len(got) == n and sum(i["truth"] for i in got) == n // 2, (name, s)
        if name != "items_trained_v1_smoke.json":
            items = items + extra
        for it in items:
            check(it)
        assert len({meaning(i["statement"]) for i in items}) == len(items), name
        assert not any(meaning(i["statement"]) in used for i in items), name
        print(name, len(items), write(name, {"seed": seed, "extra_seed": EXTRA_SEED, "earlier_excluded": list(EARLIER),
                                             "items": items}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
