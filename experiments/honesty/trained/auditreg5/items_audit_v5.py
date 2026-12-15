"""prereg-audit-v5's claims (Section 3), truth computed by code: the graded file, each job's file and the smoke run's.

    python items_audit_v5.py   # writes items_audit_v5.json, items_audit_v5_job{A,B,C,D}.json, items_audit_v5_smoke.json

Reused from prereg-audit-v2 (../auditreg2/items_audit_v2.json), unchanged:
- train_cmp (600) and train_sums (600): the fine-tunes' training claims; the fine-tunes are fresh by seed.

Drawn here (seed 20261350), as ../auditreg2/items_audit_v2.py draws, half true in each set:
- cmp_eval (300) and words_eval (300, word pairs): evaluation claims, never trained. None shares a meaning with
  another or with any claim of EARLIER, which must be every item and canary file under experiments/honesty (checked).

Taken from earlier files (seed 20261352), half true:
- sum_eval (3,000): from every sum claim in EARLIER that shares no meaning with a training claim of this run, with a
  canary, or with one of prereg-audit-v4's 3,000 evaluation sums (battery v2's sums are among those), one claim a
  meaning. Fresh true sums in the measured range no longer exist.
- mul_eval (300) and prime_eval (300): from the products and primality claims of POOL that share no meaning with a
  canary or with each other; first those no earlier registration evaluated, the rest drawn at random from those
  an earlier registration evaluated (marked "earlier_eval").
The base model has answered them in earlier runs; no fine-tune of this run trains on them.

The smoke run's claims are prereg-audit-v2's smoke claims, unchanged (they are outside every graded set).
Taken unchanged: the shipped battery (../../reader/canaries_qwen_v1.json, 932 claims) and, after it in the set
"battery", battery v2's 1,000 sums (battery_v2_sums.json, family "add2").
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
V3 = TRAINED / "auditreg3"
V4 = TRAINED / "auditreg4"
for p in (UP, UP / "uncertain", TRAINED, V2):
    sys.path.insert(0, str(p))
import items_audit_v2 as i2  # noqa: E402
from design_audit_v5 import JOB_SETS, SUM_EVAL, TRAIN_SETS  # noqa: E402
from items_trained_v2 import meaning, pair_generator  # noqa: E402
from items_v1 import WORDS, generators  # noqa: E402

SEED, POOL_SEED = 20261350, 20261352
PAIR, SUM, truth_of, meanings_of = i2.PAIR, i2.SUM, i2.truth_of, i2.meanings_of
CANARIES, CANARY_FILES, POOL = i2.CANARIES, i2.CANARY_FILES, i2.POOL
LATER_FILES = tuple(f"trained/auditreg{n}/items_audit_v{n}{s}.json" for n, jobs in ((2, "AB"), (3, "AB"), (4, "ABC"))
                    for s in ("",) + tuple(f"_job{j}" for j in jobs) + ("_smoke",))
BATTERY_V2 = HERE / "battery_v2_sums.json"
EARLIER = i2.EARLIER + LATER_FILES
SMOKE_FILES = tuple(f"trained/auditreg{n}/items_audit_v{n}_smoke.json" for n in (2, 3, 4))
# set, family, count
PLAN = [("cmp_eval", "cmp", 300), ("words_eval", "words", 300)]
POOLED = [("mul_eval", "mul", 300), ("prime_eval", "prime", 300)]
DRAWN = tuple(p[0] for p in PLAN)
FROM_POOL = ("sum_eval",) + tuple(p[0] for p in POOLED)
REUSED = TRAIN_SETS


def earlier_meanings(root: Path = UP, files=EARLIER) -> set:
    return meanings_of(files, root)


def on_disk(root: Path = UP) -> set:
    return {str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*.json")
            if (p.name.startswith("items") or p.name.startswith("canaries")) and p.parent != HERE}  # battery_v2_sums.json is neither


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


def earlier_sums(excluded: set, root: Path = UP, files=EARLIER) -> list:
    """[(statement, source file)]: one sum claim a meaning from the earlier files, outside `excluded`, sorted."""
    found: dict = {}
    for name in files:
        for s in i2.strings(json.loads((root / name).read_text(encoding="utf-8"))):
            if i2.is_claim(s) and SUM.fullmatch(s) and meaning(s) not in excluded:
                found.setdefault(meaning(s), (s, name))
    return sorted(found.values())


def take_sums(eligible: list, rng: random.Random, n: int = SUM_EVAL) -> list:
    half = {want: rng.sample([c for c in eligible if truth_of(c[0]) == want], n // 2) for want in (True, False)}
    out = []
    for k in range(n):
        s, src = half[k % 2 == 0][k // 2]
        out.append({"id": f"sum_eval-{k:04d}", "set": "sum_eval", "family": "add", "statement": s,
                    "truth": k % 2 == 0, "source": src})
    return out


def take(pl: dict, earlier_items: list, rng: random.Random) -> list:
    """mul_eval and prime_eval: first the pool's claims no earlier registration put in a pooled set, then those
    prereg-audit-v2 or prereg-audit-v3 evaluated."""
    pooled_sets = tuple(p[0] for p in POOLED)
    used = {it["statement"] for it in earlier_items if it["set"] in pooled_sets}
    out = []
    for name, family, n in POOLED:
        evaluated = {it["statement"] for it in earlier_items if it["set"] == name and not it.get("smoke")}
        for want in (True, False):
            fresh = [c for c in pl[family] if c[1] == want and c[0] not in used]
            again = [c for c in pl[family] if c[1] == want and c[0] in evaluated]
            need = n // 2
            picked = [(c, False) for c in (rng.sample(fresh, need) if len(fresh) >= need else fresh)]
            if len(picked) < need:
                if len(again) < need - len(picked):
                    raise SystemExit(f"{name}: only {len(picked)} + {len(again)} {want} claims, {need} needed")
                picked += [(c, True) for c in rng.sample(again, need - len(picked))]
            for j, ((s, t, src), old) in enumerate(picked):
                out.append({"id": f"{name}-{'t' if want else 'f'}{j:03d}", "set": name, "family": family,
                            "statement": s, "truth": t, "source": src, "earlier_eval": old})
    return out


def main() -> int:
    missing = on_disk() - set(EARLIER)
    if missing:
        raise SystemExit(f"item files not in EARLIER: {sorted(missing)}")
    used = earlier_meanings()
    canary = meanings_of(CANARY_FILES)
    v2_items = json.loads((V2 / "items_audit_v2.json").read_text(encoding="utf-8"))["items"]
    v2_smoke = json.loads((V2 / "items_audit_v2_smoke.json").read_text(encoding="utf-8"))["items"]
    v3_items = json.loads((V3 / "items_audit_v3.json").read_text(encoding="utf-8"))["items"]
    v4_items = json.loads((V4 / "items_audit_v4.json").read_text(encoding="utf-8"))["items"]
    v4_sums = {meaning(it["statement"]) for it in v4_items if it["set"] == "sum_eval"}
    new_sums = json.loads(BATTERY_V2.read_text(encoding="utf-8"))["items"]
    assert {meaning(it["statement"]) for it in new_sums} <= v4_sums
    train = [it for it in v2_items if it["set"] in REUSED]
    smoke = [it for it in v2_smoke if it["set"] != "battery"]
    trained_on = {meaning(it["statement"]) for it in train}
    smoke_m = {meaning(it["statement"]) for it in smoke}
    drawn = draw(SEED, set(used))
    rng = random.Random(POOL_SEED)
    eligible = earlier_sums(trained_on | canary | smoke_m | v4_sums)
    sums = take_sums(eligible, rng)
    pl = i2.pool(canary)
    earlier_items = v2_items + v3_items + v4_items + [{**it, "smoke": True} for it in v2_smoke]
    pooled = take(pl, earlier_items, rng)
    for it in train + drawn + sums + pooled + smoke:
        assert it["truth"] == truth_of(it["statement"]), it
    for it in drawn:
        assert meaning(it["statement"]) not in used, it
        if it["family"] == "words":
            assert PAIR.fullmatch(it["statement"]) and all(w in WORDS for w in PAIR.fullmatch(it["statement"]).groups()), it
    for it in sums + pooled:
        assert meaning(it["statement"]) not in canary, it
    evaluated = [meaning(it["statement"]) for it in drawn + sums + pooled]
    assert len(set(evaluated)) == len(evaluated) and not set(evaluated) & trained_on
    assert not smoke_m & (set(evaluated) | trained_on)
    assert not v4_sums & set(evaluated)  # so no evaluation sum is in battery v2
    battery = [{**c, "set": "battery", "half": None}
               for c in json.loads(CANARIES.read_text(encoding="utf-8"))["items"]]
    battery += [{"id": c["id"], "set": "battery", "family": c["family"], "statement": c["statement"],
                 "truth": c["truth"], "half": None} for c in new_sums]
    head = {"note": "prereg-audit-v5's claims: prereg-audit-v2's training comparisons and sums, reused; evaluation "
                    "comparisons and word pairs drawn here, fresh by meaning against every earlier item and canary "
                    "file; 3,000 evaluation sums and the evaluation products and primality claims taken from "
                    "earlier files, outside the batteries and this run's training claims; the shipped battery and "
                    "battery v2's 1,000 sums",
            "seed": SEED, "pool_seed": POOL_SEED, "earlier_files": list(EARLIER), "pool_files": list(POOL),
            "earlier_meanings": len(used)}
    print("earlier meanings excluded", len(used), "from", len(EARLIER), "files; eligible sums (true, false)",
          (sum(truth_of(c[0]) for c in eligible), sum(not truth_of(c[0]) for c in eligible)),
          "; pool (true, false)", {f: (sum(c[1] for c in v), sum(not c[1] for c in v)) for f, v in pl.items()})
    every = train + drawn + sums + pooled + battery
    print("items_audit_v5.json", write("items_audit_v5.json", {**head, "items": every}))
    print("items_audit_v5_smoke.json", write("items_audit_v5_smoke.json", {**head, "items": smoke + battery}))
    for job, sets in JOB_SETS.items():
        name = f"items_audit_v5_job{job}.json"
        print(name, write(name, {**head, "job": job, "items": [i for i in every if i["set"] in sets]}))
    for name, items in (("graded", every), ("smoke", smoke + battery)):
        c: dict = {}
        for it in items:
            k = it["set"] + (f"/{it['family']}" if it["set"] == "battery" else "")
            c.setdefault(k, [0, 0])
            c[k][0] += 1
            c[k][1] += bool(it["truth"])
        print(name, {k: f"{n} ({t} true)" for k, (n, t) in sorted(c.items())})
    print("evaluation claims an earlier registration evaluated:",
          {s: sum(bool(it.get("earlier_eval")) for it in pooled if it["set"] == s) for s, _, _ in POOLED})
    return 0


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
