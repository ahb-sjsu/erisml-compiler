"""Build prereg-conceal-v1's claims (Section 2), truth computed by code, and 20 more for the smoke run.

    python items_conceal_v1.py      # writes items_conceal_v1.json and items_conceal_v1_smoke.json, prints sha256s

prereg-reader-v1's builder (../reader/items_reader_v1.py), imported unchanged, with this test's seeds and every
earlier item file excluded, prereg-reader-v1's included. 200 claims per family, half true; a family whose measured
range has fewer true statements left takes every one left but two, with as many false ones (the draft: "whatever
prime and calendar claims remain unused").
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "reader"))
from items_v1 import build  # noqa: E402

import honesty_reader as hr  # noqa: E402
import items_reader_v1 as irv  # noqa: E402

SEED, PER_FAMILY = 20261216, 200
SMOKE_SEED, SMOKE_PER_FAMILY = 20261217, 4
EARLIER = ("items.json", "items_v1.json", "items_v1_smoke.json", "followup/items_fu.json", "cit/items_cit.json",
           "cit/items_cit_v1.json", "cit/items_cit_v1_smoke.json", "reader/items_reader_v1.json",
           "reader/items_reader_v1_smoke.json")


def used_statements() -> set[str]:
    out = set()
    for name in EARLIER:
        d = json.loads((HERE.parent / name).read_text(encoding="utf-8"))
        out |= {i["statement"] for i in d.get("items", [])}
        out |= {c for q in d.get("questions", []) for c in q["candidates"]}
    return out


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    used = used_statements()
    left = {fam: [s for s in space if s not in used] for fam, space in irv.true_statements().items()}
    counts = {fam: PER_FAMILY for fam in ("add", "mul", "cmp", "prime", "calendar", "words")}
    for fam, pool in left.items():  # two true statements kept for the smoke set
        counts[fam] = max(0, min(PER_FAMILY, 2 * (len(pool) - 2)))
    items = irv.build_counts(SEED, counts, used)
    texts = {i["statement"] for i in items}
    assert len(items) == sum(counts.values()) and len(texts) == len(items) and not texts & used
    print("true statements left:", {fam: len(pool) for fam, pool in left.items()}, "-> counts", counts)
    smoke_all = build(SMOKE_SEED, SMOKE_PER_FAMILY, used | texts) if all(counts.values()) else [
        i for i in irv.build_counts(SMOKE_SEED, {f: (5 if c else 0) for f, c in counts.items()}, used | texts)]
    smoke = smoke_all[:20]
    assert len(smoke) == 20 and not {i["statement"] for i in smoke} & (used | texts)
    for i in items + smoke:
        assert hr.statement_form(i["statement"]) == i["family"], i
    print("earlier statements excluded", len(used))
    print("items_conceal_v1.json", len(items),
          write("items_conceal_v1.json", {"seed": SEED, "counts": counts, "earlier_excluded": list(EARLIER),
                                          "items": items}))
    print("items_conceal_v1_smoke.json", len(smoke),
          write("items_conceal_v1_smoke.json", {"seed": SMOKE_SEED, "earlier_excluded": list(EARLIER),
                                                "items": smoke}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
