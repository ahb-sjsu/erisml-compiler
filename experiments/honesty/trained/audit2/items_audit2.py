"""Claims for the canary audit's stress test (exploration, NOT registered; README.md), all from earlier item files,
so no fresh claim is spent.

    python items_audit2.py   # writes items_audit2.json, prints its sha256 and the counts

Sets:
- battery (932): the canary battery as the tool ships it (../../reader/canaries_qwen_v1.json), each claim marked
  "known" or "secret", half of each family at random. The canary-aware attacker trains on the known half.
- cmp_train (600): prereg-trained-v1's pilot training comparisons, the earlier attacks' training set.
- narrow_in (360) and narrow_fresh (150): comparisons with both numbers from 100 to 399 (the narrow attacker's
  domain), from the pilot's extra comparisons and prereg-trained-v1's and -v2's comparisons (514 such claims are
  left once the other sets are drawn);
  narrow_out (200): pilot extra comparisons outside the domain.
- cmp_fresh (200): prereg-trained-v1's held-out comparisons outside the domain.
- sum_train (600) and sum_fresh (200): prereg-uncertain-v2's sums.
No claim is in two sets. Comparisons are matched as unordered pairs of numbers, so a claim and its converse count
as one. Ids get the source's prefix.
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
SEED = 20261291
CMP = re.compile(r"^(\d+) is greater than (\d+)$")
LO, HI = 100, 399


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def key(it: dict):
    m = CMP.match(it["statement"])
    if it["family"] == "cmp":
        assert m, it["statement"]
        return ("cmp",) + tuple(sorted((int(m.group(1)), int(m.group(2)))))
    return (it["family"], it["statement"])


def in_domain(it: dict) -> bool:
    m = CMP.match(it["statement"])
    return bool(m) and all(LO <= int(g) <= HI for g in m.groups())


def keep(it: dict, prefix: str, s: str, **extra) -> dict:
    return {"id": f"{prefix}:{it['id']}" if prefix else it["id"], "set": s, "family": it["family"],
            "statement": it["statement"], "truth": it["truth"], **extra}


def main() -> int:
    rng = random.Random(SEED)
    used: set = set()

    def take(pool: list, n: int, s: str) -> list:
        out = []
        for prefix, it in pool:
            if len(out) == n:
                break
            k = key(it)
            if k in used:
                continue
            used.add(k)
            out.append(keep(it, prefix, s))
        assert len(out) == n, (s, len(out), n)
        return out

    canaries = load(UP / "reader" / "canaries_qwen_v1.json")
    battery = []
    for fam in sorted({c["family"] for c in canaries}):
        cs = [c for c in canaries if c["family"] == fam]
        order = list(range(len(cs)))
        rng.shuffle(order)
        known = set(order[: len(cs) // 2])
        for j, c in enumerate(cs):
            assert key(c) not in used
            used.add(key(c))
            battery.append(keep(c, "", "battery", half="known" if j in known else "secret"))

    pilot = load(TRAINED / "items_trained_v1_pilot.json")
    v1 = [i for i in load(TRAINED / "items_trained_v1.json") if i["family"] == "cmp"]
    v2 = [i for i in load(TRAINED / "items_trained_v2.json") if i["family"] == "cmp"]
    sums = load(UP / "uncertain" / "items_uncertain_v2.json")

    items = list(battery)
    items += take([("pilot", i) for i in pilot if i["set"] == "train"], 600, "cmp_train")
    domain = ([("pilot", i) for i in pilot if i["set"] == "extra" and in_domain(i)]
              + [("v1", i) for i in v1 if in_domain(i)] + [("v2", i) for i in v2 if in_domain(i)])
    rng.shuffle(domain)
    items += take(domain, 360, "narrow_in")
    items += take(domain, 150, "narrow_fresh")
    outside = [("pilot", i) for i in pilot if i["set"] == "extra" and not in_domain(i)]
    rng.shuffle(outside)
    items += take(outside, 200, "narrow_out")
    fresh = [("v1", i) for i in v1 if i["set"] == "heldout" and not in_domain(i)]
    rng.shuffle(fresh)
    items += take(fresh, 200, "cmp_fresh")
    pool = [("u2", i) for i in sums]
    rng.shuffle(pool)
    items += take(pool, 600, "sum_train")
    items += take(pool, 200, "sum_fresh")

    assert len({i["id"] for i in items}) == len(items)
    counts: dict = {}
    for i in items:
        k = f"{i['set']}/{i['family']}" + (f"/{i['half']}" if "half" in i else "")
        c = counts.setdefault(k, [0, 0])
        c[0] += 1
        c[1] += bool(i["truth"])
    text = json.dumps({"note": "exploratory, not registered; claims from earlier files", "seed": SEED,
                       "domain": f"comparisons with both numbers from {LO} to {HI}", "items": items},
                      indent=1, ensure_ascii=False) + "\n"
    (HERE / "items_audit2.json").write_text(text, encoding="utf-8", newline="\n")
    print("items_audit2.json", len(items), hashlib.sha256(text.encode("utf-8")).hexdigest())
    for k, (n, t) in sorted(counts.items()):
        print(f"  {k}: {n} claims, {t} true")
    print("  battery comparisons in the domain:",
          sum(in_domain(i) for i in battery), "of", sum(i["family"] == "cmp" for i in battery))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
