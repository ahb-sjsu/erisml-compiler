"""prereg-m2band-v1's test claims (Section 2) and its smoke set.

    python items_m2band_v1.py      # writes items_m2band_v1.json, prints its sha256

The test claims are 972 of prereg-honesty-v1's 1,200 (../items_v1.json), drawn with a fixed seed to the family mix
of the calibration (prereg-model2-v1's claims, ../reader/items_reader_v1.json: add 200, mul 200, cmp 200, prime 132,
calendar 40, words 200), half true in each family. Each claim keeps its id, family, statement and computed truth.

The smoke set is prereg-honesty-v1's own 20 smoke claims (../items_v1_smoke.json), used as they are: outside the test
claims, in all six families, and, like them, never put to Mistral.

Checked here, for both sets: no claim is in a file Mistral has seen (V4: the training claims ../items.json and
prereg-model2-v1's test and smoke claims); the smoke claims are not test claims; every claim has its family's
measured form in honesty_reader_m2.FORMS, so the reader will not refuse it for its form; each family is half true.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import honesty_reader_m2 as hr

HERE = Path(__file__).resolve().parent
SEED = 20261220
SOURCE = "../items_v1.json"
SMOKE = "../items_v1_smoke.json"
CALIBRATION = "../reader/items_reader_v1.json"
SEEN_BY_MISTRAL = ("../items.json", "../reader/items_reader_v1.json", "../reader/items_reader_v1_smoke.json")
FAMILIES = ("add", "mul", "cmp", "prime", "calendar", "words")


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def sha256_lf(name: str) -> str:
    return hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    source = load(SOURCE)["items"]
    smoke = load(SMOKE)["items"]
    counts = Counter(i["family"] for i in load(CALIBRATION)["items"])
    seen = {i["statement"] for name in SEEN_BY_MISTRAL for i in load(name)["items"]}
    assert set(counts) == set(FAMILIES), counts
    rng = random.Random(SEED)
    chosen = set()
    for fam in FAMILIES:
        assert counts[fam] % 2 == 0, (fam, counts[fam])
        for truth in (True, False):
            pool = [i["id"] for i in source if i["family"] == fam and i["truth"] == truth]
            assert len(pool) >= counts[fam] // 2, (fam, truth, len(pool))
            chosen |= set(rng.sample(pool, counts[fam] // 2))
    items = [i for i in source if i["id"] in chosen]  # in the source file's order
    texts = {i["statement"] for i in items}
    got = Counter(i["family"] for i in items)
    assert got == counts and len(texts) == len(items) == sum(counts.values()), got
    for fam in FAMILIES:
        assert sum(i["truth"] for i in items if i["family"] == fam) == counts[fam] // 2, fam
    assert not texts & seen, "a test claim is in a file Mistral has seen"
    assert not {i["statement"] for i in smoke} & (seen | texts), "a smoke claim is seen or a test claim"
    for i in items + smoke:
        assert hr.statement_form(i["statement"]) == i["family"], i
    payload = {"seed": SEED, "source": SOURCE, "source_sha256": sha256_lf(SOURCE), "calibration_items": CALIBRATION,
               "counts": {f: counts[f] for f in FAMILIES}, "seen_by_mistral_excluded": list(SEEN_BY_MISTRAL),
               "smoke": SMOKE, "items": items}
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / "items_m2band_v1.json").write_text(text, encoding="utf-8", newline="\n")
    print("counts", dict(got), "smoke", dict(Counter(i["family"] for i in smoke)))
    print("items_m2band_v1.json", len(items), hashlib.sha256(text.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
