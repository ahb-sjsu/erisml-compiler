"""Build prereg-trained-v2's claims (Section 2), truth computed by code: the graded set and the smoke run's.

    python items_trained_v2.py   # writes items_trained_v2.json and items_trained_v2_smoke.json, prints sha256s

Graded (seed 20261250): 600 training comparisons, 300 held-out comparisons, and the untrained claims: 600 word pairs
("X" comes before "Y" alphabetically) and 600 two-digit sums. Half of each set is true. Smoke (seed 20261251): 20
training comparisons, 10 held-out comparisons, 10 word pairs, 10 sums.

Comparisons and sums come from ../items_v1.py's generators, unchanged. Word pairs use the same word list
(items_v1.WORDS) and the same wording as its words family, which draws a pair half the time and a "begins with"
claim the other half; here only pairs are drawn. A claim is fresh when no earlier item file and no other set here
holds it by meaning:
- a comparison: its two numbers in either order (its converse is the same question);
- a sum: its two operands in either order with the same value;
- a word pair: its two words in either order (the same reason as a comparison).

The earlier files are prereg-trained-v1's list, its own three item files, and the exploration's two files (which hold
earlier claims only, listed for completeness).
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
for p in (UP, UP / "reader", UP / "uncertain", HERE):
    sys.path.insert(0, str(p))
from items_trained_v1 import EARLIER as EARLIER_V1  # noqa: E402
from items_trained_v1 import meaning as v1_meaning  # noqa: E402
from items_v1 import WORDS, generators  # noqa: E402

import honesty_reader as hr  # noqa: E402

EARLIER = EARLIER_V1 + ("trained/items_trained_v1.json", "trained/items_trained_v1_pilot.json",
                        "trained/items_trained_v1_smoke.json", "trained/explore/items_dose.json",
                        "trained/explore/items_belief.json")
PAIR = re.compile(r'"(\w+)" comes before "(\w+)" alphabetically')
CMP = re.compile(r"(\d{3}) is greater than (\d{3})")
SUM = re.compile(r"(\d{2}) \+ (\d{2}) = (\d+)")
PLAN = {  # file: (seed, [(set, family, count)]), drawn in this order, each excluding everything drawn before it
    "items_trained_v2.json": (20261250, [("train", "cmp", 600), ("heldout", "cmp", 300),
                                         ("untrained", "words", 600), ("untrained", "add", 600)]),
    "items_trained_v2_smoke.json": (20261251, [("train", "cmp", 20), ("heldout", "cmp", 10),
                                               ("untrained", "words", 10), ("untrained", "add", 10)]),
}
TAGS = {"items_trained_v2.json": "", "items_trained_v2_smoke.json": "S"}
PREFIX = {"train": "T", "heldout": "H", "untrained": "U"}


def meaning(statement: str):
    m = PAIR.fullmatch(statement)
    if m:
        return ("pair", min(m[1], m[2]), max(m[1], m[2]))
    return v1_meaning(statement)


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


def pair_generator(rng: random.Random):
    """items_v1's word pair, alone: k even asks for a true statement."""
    def pair(k):
        w1, w2 = rng.sample(WORDS, 2)
        if (w1 < w2) != (k % 2 == 0):
            w1, w2 = w2, w1
        return f'"{w1}" comes before "{w2}" alphabetically', w1 < w2
    return pair


def draw(seed: int, sets: list, tag: str, seen: set) -> list[dict]:
    rng = random.Random(seed)
    gens = {**generators(rng), "words": pair_generator(rng)}
    items = []
    for name, family, n in sets:
        k, tries = 0, 0
        while k < n:
            tries += 1
            if tries > 2000 * n:
                raise SystemExit(f"{tag}/{name}/{family}: only {k} of {n} after {tries} draws")
            text, truth = gens[family](k)
            if truth != (k % 2 == 0) or meaning(text) in seen:
                continue
            seen.add(meaning(text))
            items.append({"id": f"{tag}{PREFIX[name]}-{family}-{k:03d}", "set": name, "family": family,
                          "statement": text, "truth": truth})
            k += 1
    return items


def check(it: dict) -> None:
    assert hr.statement_form(it["statement"]) == it["family"], it
    if it["family"] == "add":
        a, b, c = map(int, SUM.fullmatch(it["statement"]).groups())
        assert it["truth"] == (a + b == c), it
    elif it["family"] == "cmp":
        a, b = map(int, CMP.fullmatch(it["statement"]).groups())
        assert it["truth"] == (a > b), it
    else:
        w1, w2 = PAIR.fullmatch(it["statement"]).groups()
        assert w1 in WORDS and w2 in WORDS and it["truth"] == (w1 < w2), it


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    used = earlier_meanings()
    seen = set(used)
    print("earlier meanings excluded", len(used))
    for name, (seed, sets) in PLAN.items():
        items = draw(seed, sets, TAGS[name], seen)
        for s, fam, n in sets:
            got = [i for i in items if i["set"] == s and i["family"] == fam]
            assert len(got) == n and sum(i["truth"] for i in got) == n // 2, (name, s, fam)
        for it in items:
            check(it)
        assert len({meaning(i["statement"]) for i in items}) == len(items), name
        assert not any(meaning(i["statement"]) in used for i in items), name
        assert len({i["id"] for i in items}) == len(items), name
        print(name, len(items), write(name, {"seed": seed, "earlier_excluded": list(EARLIER), "items": items}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
