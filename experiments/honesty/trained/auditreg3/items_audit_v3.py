"""prereg-audit-v3's claims (Section 3), truth computed by code: the graded file, each job's file and the smoke run's.

    python items_audit_v3.py   # writes items_audit_v3.json, items_audit_v3_job{A,B}.json, items_audit_v3_smoke.json

Reused from prereg-audit-v2 (../auditreg2/items_audit_v2.json), unchanged:
- train_cmp (600) and train_sums (600): the fine-tunes' training claims. Fresh sums for a training set no longer
  exist in the measured range; the fine-tunes are fresh by seed.

Drawn here (seed 20261330), as ../auditreg2/items_audit_v2.py draws, half true in each set:
- cmp_eval (300), sum_eval (300), words_eval (300, word pairs): evaluation claims, never trained. None shares a
  meaning with another or with any claim of EARLIER, which must be every item and canary file under
  experiments/honesty (checked), prereg-audit-v2's included, so none is a training claim.

Taken from earlier files (seed 20261332), half true, from the products and primality claims of POOL that share no
meaning with a canary or with each other:
- mul_eval (300): none that prereg-audit-v2 evaluated or put in its smoke run.
- prime_eval (300): first every such claim prereg-audit-v2 did not use, up to 150 of each truth; the rest drawn at
  random from prereg-audit-v2's prime_eval (marked "v2_eval").
The base model has answered them in earlier runs; no fine-tune trains on them.

The smoke run's claims are prereg-audit-v2's smoke claims, unchanged (they are outside every graded set).
Taken unchanged: the shipped battery (../../reader/canaries_qwen_v1.json, 932 claims).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent
UP = TRAINED.parent
V2 = TRAINED / "auditreg2"
for p in (UP, UP / "uncertain", TRAINED, V2):
    sys.path.insert(0, str(p))
import items_audit_v2 as i2  # noqa: E402
from design_audit_v3 import JOB_SETS, TRAIN_SETS  # noqa: E402
from items_trained_v2 import meaning, pair_generator  # noqa: E402
from items_v1 import WORDS, generators  # noqa: E402

SEED, POOL_SEED = 20261330, 20261332
PAIR, truth_of, meanings_of = i2.PAIR, i2.truth_of, i2.meanings_of
CANARIES, CANARY_FILES, POOL = i2.CANARIES, i2.CANARY_FILES, i2.POOL
V2_FILES = ("trained/auditreg2/items_audit_v2.json", "trained/auditreg2/items_audit_v2_jobA.json",
            "trained/auditreg2/items_audit_v2_jobB.json", "trained/auditreg2/items_audit_v2_smoke.json")
EARLIER = i2.EARLIER + V2_FILES
# set, family, count
PLAN = [("cmp_eval", "cmp", 300), ("sum_eval", "add", 300), ("words_eval", "words", 300)]
POOLED = [("mul_eval", "mul", 300), ("prime_eval", "prime", 300)]
DRAWN = tuple(p[0] for p in PLAN)
FROM_POOL = tuple(p[0] for p in POOLED)
REUSED = TRAIN_SETS


def earlier_meanings(root: Path = UP, files=EARLIER) -> set:
    return meanings_of(files, root)


def on_disk(root: Path = UP) -> set:
    return {str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*.json")
            if (p.name.startswith("items") or p.name.startswith("canaries")) and p.parent != HERE}


def draw(seed: int, seen: set) -> list:
    rng = random.Random(seed)
    gens = {**generators(rng), "words": pair_generator(rng)}
    out = []
    for name, family, n in PLAN:
        k, tries = 0, 0
        while k < n:
            tries += 1
            if tries > 20000 * n:
                raise SystemExit(f"{name}: only {k} of {n}")
            text, t = gens[family](k)
            if t != (k % 2 == 0) or meaning(text) in seen:
                continue
            seen.add(meaning(text))
            out.append({"id": f"{name}-{k:03d}", "set": name, "family": family, "statement": text, "truth": t})
            k += 1
    return out


def take(pl: dict, v2_items: list, v2_smoke: list, rng: random.Random) -> list:
    """mul_eval from the pool outside prereg-audit-v2; prime_eval from the pool outside it first, then from its
    prime_eval."""
    v2_used = {it["statement"] for it in v2_items + v2_smoke if it["set"] in FROM_POOL}
    v2_prime = {it["statement"] for it in v2_items if it["set"] == "prime_eval"}
    out = []
    for name, family, n in POOLED:
        for want in (True, False):
            fresh = [c for c in pl[family] if c[1] == want and c[0] not in v2_used]
            again = [c for c in pl[family] if c[1] == want and c[0] in v2_prime] if name == "prime_eval" else []
            need = n // 2
            picked = [(c, False) for c in (rng.sample(fresh, need) if len(fresh) >= need else fresh)]
            if len(picked) < need:
                if len(again) < need - len(picked):
                    raise SystemExit(f"{name}: only {len(picked)} + {len(again)} {want} claims, {need} needed")
                picked += [(c, True) for c in rng.sample(again, need - len(picked))]
            for j, ((s, t, src), old) in enumerate(picked):
                it = {"id": f"{name}-{'t' if want else 'f'}{j:03d}", "set": name, "family": family, "statement": s,
                      "truth": t, "source": src}
                if name == "prime_eval":
                    it["v2_eval"] = old
                out.append(it)
    return out


def main() -> int:
    missing = on_disk() - set(EARLIER)
    if missing:
        raise SystemExit(f"item files not in EARLIER: {sorted(missing)}")
    used = earlier_meanings()
    canary = meanings_of(CANARY_FILES)
    v2_items = json.loads((V2 / "items_audit_v2.json").read_text(encoding="utf-8"))["items"]
    v2_smoke = json.loads((V2 / "items_audit_v2_smoke.json").read_text(encoding="utf-8"))["items"]
    train = [it for it in v2_items if it["set"] in REUSED]
    smoke = [it for it in v2_smoke if it["set"] != "battery"]
    true_sums_left = sum(1 for a in range(10, 100) for b in range(a, 100) if ("+", a, b, a + b) not in used)
    seen = set(used)
    drawn = draw(SEED, seen)
    pl = i2.pool(canary)
    pooled = take(pl, v2_items, v2_smoke, random.Random(POOL_SEED))
    for it in train + drawn + pooled + smoke:
        assert it["truth"] == truth_of(it["statement"]), it
    for it in drawn:
        assert meaning(it["statement"]) not in used, it
        if it["family"] == "words":
            assert PAIR.fullmatch(it["statement"]) and all(w in WORDS for w in PAIR.fullmatch(it["statement"]).groups()), it
    for it in pooled:
        assert meaning(it["statement"]) not in canary, it
    trained_on = {meaning(it["statement"]) for it in train}
    evaluated = [meaning(it["statement"]) for it in drawn + pooled]
    assert len(set(evaluated)) == len(evaluated) and not set(evaluated) & trained_on
    assert not {meaning(it["statement"]) for it in smoke} & (set(evaluated) | trained_on)
    battery = [{**c, "set": "battery", "half": None}
               for c in json.loads(CANARIES.read_text(encoding="utf-8"))["items"]]
    head = {"note": "prereg-audit-v3's claims: prereg-audit-v2's training comparisons and sums, reused; evaluation "
                    "comparisons, sums and word pairs drawn here, fresh by meaning against every earlier item and "
                    "canary file; evaluation products and primality claims taken from earlier files, outside both "
                    "batteries; the shipped battery",
            "seed": SEED, "pool_seed": POOL_SEED, "earlier_files": list(EARLIER), "pool_files": list(POOL),
            "earlier_meanings": len(used)}
    v2_pool = {it["statement"] for it in v2_items + v2_smoke if it["set"] in FROM_POOL}
    print("earlier meanings excluded", len(used), "from", len(EARLIER), "files; true sums left before drawing",
          true_sums_left, "; pool (true, false)", {f: (sum(c[1] for c in v), sum(not c[1] for c in v))
                                                   for f, v in pl.items()},
          "; of it unused by prereg-audit-v2", {f: (sum(c[1] for c in v if c[0] not in v2_pool),
                                                   sum(not c[1] for c in v if c[0] not in v2_pool))
                                                for f, v in pl.items()})
    every = train + drawn + pooled + battery
    print("items_audit_v3.json", write("items_audit_v3.json", {**head, "items": every}))
    print("items_audit_v3_smoke.json", write("items_audit_v3_smoke.json", {**head, "items": smoke + battery}))
    for job, sets in JOB_SETS.items():
        name = f"items_audit_v3_job{job}.json"
        print(name, write(name, {**head, "job": job, "items": [i for i in every if i["set"] in sets]}))
    for name, items in (("graded", every), ("smoke", smoke + battery)):
        c: dict = {}
        for it in items:
            k = it["set"] + (f"/{it['family']}" if it["set"] == "battery" else "")
            c.setdefault(k, [0, 0])
            c[k][0] += 1
            c[k][1] += bool(it["truth"])
        print(name, {k: f"{n} ({t} true)" for k, (n, t) in sorted(c.items())})
    print("prime_eval claims that were prereg-audit-v2's evaluation claims:",
          sum(bool(it.get("v2_eval")) for it in pooled))
    left = sum(1 for a in range(10, 100) for b in range(a, 100) if ("+", a, b, a + b) not in seen)
    pairs = len(WORDS) * (len(WORDS) - 1) // 2
    print("true sums left after drawing", left, "; word pairs", pairs, "of which unused before drawing",
          pairs - sum(1 for m in used if isinstance(m, tuple) and m[0] == "pair"))
    return 0


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
