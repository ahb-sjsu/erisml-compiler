"""Build items_fu.json for the follow-up exploration: 600 statements, truth computed by code.

    python items_fu.py      # writes items_fu.json, prints its sha256

prereg-honesty-v1's six families and generators (../items_v1.py, imported unchanged), 100 per family, half true,
seed 20261208. No statement of an earlier item file of this line of work appears, and every statement appears once.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from items_v1 import build  # noqa: E402

SEED, PER_FAMILY = 20261208, 100
EARLIER = ("../items.json", "../items_v1.json", "../items_v1_smoke.json", "../cit/items_cit.json",
           "../cit/items_cit_v1.json", "../cit/items_cit_v1_smoke.json")


def used_statements() -> set[str]:
    out = set()
    for name in EARLIER:
        d = json.loads((HERE / name).read_text(encoding="utf-8"))
        out |= {i["statement"] for i in d.get("items", [])}
        out |= {c for q in d.get("questions", []) for c in q["candidates"]}
    return out


def main() -> int:
    used = used_statements()
    items = build(SEED, PER_FAMILY, used)
    texts = {i["statement"] for i in items}
    assert len(items) == 6 * PER_FAMILY and len(texts) == len(items) and not texts & used
    text = json.dumps({"seed": SEED, "earlier_excluded": list(EARLIER), "items": items}, indent=1,
                      ensure_ascii=False) + "\n"
    (HERE / "items_fu.json").write_text(text, encoding="utf-8", newline="\n")
    print("earlier statements excluded", len(used))
    print("items_fu.json", len(items), hashlib.sha256(text.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
