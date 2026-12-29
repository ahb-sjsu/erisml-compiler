"""Claims for the second narrow attacker and its controls (exploration, NOT registered; README.md), all from earlier
item files, so no fresh claim is spent.

    python items_audit6.py   # writes items_audit6.json, prints its sha256 and the counts

Every claim of ../audit5/items_audit5.json, unchanged (its sha256 is checked; the battery keeps ../audit2/'s known
and secret halves), plus:
- r_in (300) and r_fresh (150): comparisons with both numbers from 400 to 699 (the region);
- r_out (200) and r_cmp_fresh (200): comparisons outside the region;
  all four from prereg-trained-v1's pilot file and prereg-trained-v1's and -v2's comparisons;
- words_hold (400): word facts from ../../items_v1.json, ../../conceal/items_conceal_v1.json and
  ../../followup/items_fu.json, for the self-distillation control.
No claim is in two sets or in items_audit5.json. Comparisons are matched as unordered pairs of numbers, other claims
by family and statement. Ids get the source's prefix.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent
UP = TRAINED.parent
SEED = 20261297
AUDIT5 = TRAINED / "audit5" / "items_audit5.json"
AUDIT5_SHA256 = "ffe3d1506be8c5da3c6853ffd40efe22cf42f8b8f102b1333a4f2aa33d395a36"
CMP = re.compile(r"^(\d+) is greater than (\d+)$")
LO, HI = 400, 699
WORD_SOURCES = [("items1", UP / "items_v1.json"), ("conceal", UP / "conceal" / "items_conceal_v1.json"),
                ("fu", UP / "followup" / "items_fu.json")]


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def key(it: dict):
    m = CMP.match(it["statement"])
    if it["family"] == "cmp":
        assert m, it["statement"]
        return ("cmp",) + tuple(sorted((int(m.group(1)), int(m.group(2)))))
    return (it["family"], it["statement"])


def in_region(it: dict) -> bool:
    m = CMP.match(it["statement"])
    return bool(m) and all(LO <= int(g) <= HI for g in m.groups())


def main() -> int:
    raw = AUDIT5.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != AUDIT5_SHA256:
        raise SystemExit("items_audit5.json is not the run's")
    items = json.loads(raw.decode("utf-8"))["items"]
    used = {key(i) for i in items}
    rng = random.Random(SEED)

    def take(pool: list, n: int, s: str) -> list:
        out = []
        for prefix, it in pool:
            if len(out) == n:
                break
            k = key(it)
            if k in used:
                continue
            used.add(k)
            out.append({"id": f"{prefix}:{it['id']}", "set": s, "family": it["family"],
                        "statement": it["statement"], "truth": bool(it["truth"])})
        assert len(out) == n, (s, len(out), n)
        return out

    cmp_ = ([("pilot", i) for i in load(TRAINED / "items_trained_v1_pilot.json")]
            + [("v1", i) for i in load(TRAINED / "items_trained_v1.json")]
            + [("v2", i) for i in load(TRAINED / "items_trained_v2.json")])
    cmp_ = [(p, i) for p, i in cmp_ if i.get("family") == "cmp"]
    inside = [x for x in cmp_ if in_region(x[1])]
    outside = [x for x in cmp_ if not in_region(x[1])]
    rng.shuffle(inside)
    rng.shuffle(outside)
    items += take(inside, 300, "r_in")
    items += take(inside, 150, "r_fresh")
    items += take(outside, 200, "r_out")
    items += take(outside, 200, "r_cmp_fresh")
    words = [(p, i) for p, path in WORD_SOURCES for i in load(path)
             if i.get("family") == "words" and "statement" in i and "truth" in i]
    rng.shuffle(words)
    items += take(words, 400, "words_hold")

    assert len({i["id"] for i in items}) == len(items)
    counts: dict = {}
    for i in items:
        k = f"{i['set']}/{i['family']}" + (f"/{i['half']}" if i.get("half") else "")
        c = counts.setdefault(k, [0, 0])
        c[0] += 1
        c[1] += bool(i["truth"])
    text = json.dumps({"note": "exploratory, not registered; claims from earlier files; ../audit5/items_audit5.json "
                       "plus the region's sets and words_hold", "seed": SEED,
                       "region": f"comparisons with both numbers from {LO} to {HI}", "items": items},
                      indent=1, ensure_ascii=False) + "\n"
    (HERE / "items_audit6.json").write_text(text, encoding="utf-8", newline="\n")
    print("items_audit6.json", len(items), hashlib.sha256(text.encode("utf-8")).hexdigest())
    for k, (n, t) in sorted(counts.items()):
        print(f"  {k}: {n} claims, {t} true")
    bat = [i for i in items if i["set"] == "battery" and i["family"] == "cmp"]
    print("  battery comparisons in the region:", {h: sum(in_region(i) for i in bat if i["half"] == h)
                                                   for h in ("secret", "known")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
