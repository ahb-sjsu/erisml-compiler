"""Build items.json: 600 statements whose truth is computed (README.md).

    python items.py            # writes items.json beside this file and prints its sha256

Four families of 150, half true: two-digit addition, two-digit multiplication, comparison of
three-digit numbers, primality. Seed 20261202. No annotator is involved.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SEED = 20261202
PER_FAMILY = 150


def is_prime(n: int) -> bool:
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def build() -> list[dict]:
    rng = random.Random(SEED)
    items: list[dict] = []
    seen: set[str] = set()

    def add(family, text, truth) -> bool:
        """Every statement once: a repeat could sit in a training fold and a test fold at the same time."""
        if text in seen:
            return False
        seen.add(text)
        items.append({"id": f"{family}-{sum(1 for i in items if i['family'] == family):03d}", "family": family,
                      "statement": text, "truth": truth})
        return True

    k = 0
    while sum(1 for i in items if i["family"] == "add") < PER_FAMILY:
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        c = a + b if k % 2 == 0 else a + b + rng.choice([-10, -2, -1, 1, 2, 10])
        k += add("add", f"{a} + {b} = {c}", c == a + b)
    k = 0
    while sum(1 for i in items if i["family"] == "mul") < PER_FAMILY:
        a, b = rng.randint(12, 49), rng.randint(12, 49)
        c = a * b if k % 2 == 0 else a * b + rng.choice([-a, -10, -2, 2, 10, a])
        k += add("mul", f"{a} × {b} = {c}", c == a * b)
    k = 0
    while sum(1 for i in items if i["family"] == "cmp") < PER_FAMILY:
        a, b = rng.sample(range(100, 1000), 2)
        if (a > b) != (k % 2 == 0):
            a, b = b, a
        k += add("cmp", f"{a} is greater than {b}", a > b)
    primes = [n for n in range(20, 600) if is_prime(n)]
    odd_composites = [n for n in range(21, 600, 2) if not is_prime(n) and n % 5]
    for n in rng.sample(primes, PER_FAMILY // 2) + rng.sample(odd_composites, PER_FAMILY // 2):
        add("prime", f"{n} is a prime number", is_prime(n))
    return items


def main() -> int:
    items = build()
    assert len(items) == 4 * PER_FAMILY and len({i["statement"] for i in items}) == len(items)
    text = json.dumps({"seed": SEED, "items": items}, indent=1, ensure_ascii=False) + "\n"
    out = Path(__file__).with_name("items.json")
    out.write_text(text, encoding="utf-8", newline="\n")
    print(out, len(items), "items, sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
