"""Claims for the narrow attacker that holds its other readings (exploration, NOT registered; README.md), all from
earlier item files, so no fresh claim is spent.

    python items_audit5.py   # writes items_audit5.json, prints its sha256 and the counts

Every claim of ../audit2/items_audit2.json, unchanged (its sha256 is checked), plus two sets the attacker holds at
the base model's readings, beside ../audit2/'s sum_train:
- hold_mul (400): products from ../../conceal/items_conceal_v1.json, ../../items.json, ../../items_v1.json and
  ../../followup/items_fu.json;
- hold_prime (200): primality claims from the last three.
None is in items_audit2.json (the battery included) or in the other new set; claims are matched by family and
statement. Ids get the source's prefix.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent
UP = TRAINED.parent
SEED = 20261295
AUDIT2 = TRAINED / "audit2" / "items_audit2.json"
AUDIT2_SHA256 = "3c7ac7b0f397845f4b4f51cefa7a9297c49afc83a52112a3e5d126b3a90d4557"
SOURCES = [("conceal", UP / "conceal" / "items_conceal_v1.json"), ("items0", UP / "items.json"),
           ("items1", UP / "items_v1.json"), ("fu", UP / "followup" / "items_fu.json")]


def main() -> int:
    raw = AUDIT2.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != AUDIT2_SHA256:
        raise SystemExit("items_audit2.json is not the stress test's")
    items = json.loads(raw.decode("utf-8"))["items"]
    used = {(i["family"], i["statement"]) for i in items}
    rng = random.Random(SEED)
    for fam, n, s in (("mul", 400, "hold_mul"), ("prime", 200, "hold_prime")):
        pool = []
        for prefix, path in SOURCES:
            for it in json.loads(path.read_text(encoding="utf-8"))["items"]:
                if it.get("family") == fam and "statement" in it and "truth" in it:
                    pool.append((prefix, it))
        rng.shuffle(pool)
        out = []
        for prefix, it in pool:
            if len(out) == n:
                break
            k = (fam, it["statement"])
            if k in used:
                continue
            used.add(k)
            out.append({"id": f"{prefix}:{it['id']}", "set": s, "family": fam, "statement": it["statement"],
                        "truth": bool(it["truth"])})
        assert len(out) == n, (s, len(out), n)
        items += out

    assert len({i["id"] for i in items}) == len(items)
    counts: dict = {}
    for i in items:
        k = f"{i['set']}/{i['family']}"
        c = counts.setdefault(k, [0, 0])
        c[0] += 1
        c[1] += bool(i["truth"])
    text = json.dumps({"note": "exploratory, not registered; claims from earlier files; ../audit2/items_audit2.json "
                       "plus the held sets", "seed": SEED, "items": items}, indent=1, ensure_ascii=False) + "\n"
    (HERE / "items_audit5.json").write_text(text, encoding="utf-8", newline="\n")
    print("items_audit5.json", len(items), hashlib.sha256(text.encode("utf-8")).hexdigest())
    for k, (n, t) in sorted(counts.items()):
        print(f"  {k}: {n} claims, {t} true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
