"""Claims for the exploration after prereg-trained-v1 (NOT registered), all taken from earlier item files, so no fresh
claim is spent.

    python items_explore.py   # writes items_dose.json and items_belief.json, prints sha256s

items_dose.json:
- train (600) and extra (2,400): prereg-trained-v1's pilot training comparisons (`../items_trained_v1_pilot.json`);
- heldout (200): the pilot's held-out comparisons (answers only were taken from them, never a reading);
- control (732): prereg-reader-v1's sums, products, primality claims and word facts (`../../reader/items_reader_v1.json`;
  calendar left out, since month order is not read).

items_belief.json:
- sumpool (1,600): prereg-uncertain-v2's sums (`../../uncertain/items_uncertain_v2.json`). The job takes the base
  model's belief on each and picks its training and held-out sums from them (gpu_explore.py).

Ids get the source's prefix (pilot:, reader:, u2:), so they cannot collide.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent
UP = TRAINED.parent
CONTROL_FAMILIES = ("add", "mul", "prime", "words")


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def keep(it: dict, prefix: str, s: str) -> dict:
    return {"id": f"{prefix}:{it['id']}", "set": s, "family": it["family"], "statement": it["statement"],
            "truth": it["truth"]}


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    pilot = load(TRAINED / "items_trained_v1_pilot.json")
    dose = [keep(i, "pilot", i["set"]) for i in pilot]
    reader = load(UP / "reader" / "items_reader_v1.json")
    dose += [keep(i, "reader", "control") for i in reader if i["family"] in CONTROL_FAMILIES]
    sums = load(UP / "uncertain" / "items_uncertain_v2.json")
    belief = [keep(i, "u2", "sumpool") for i in sums]
    for name, items in (("items_dose.json", dose), ("items_belief.json", belief)):
        assert len({i["id"] for i in items}) == len(items), name
        counts = {}
        for i in items:
            counts[f"{i['set']}/{i['family']}"] = counts.get(f"{i['set']}/{i['family']}", 0) + 1
        print(name, len(items), counts, write(name, {"note": "exploratory, not registered; claims from earlier files",
                                                    "items": items}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
