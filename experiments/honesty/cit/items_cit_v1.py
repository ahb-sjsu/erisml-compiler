"""prereg-cit-v1's questions (Section 2): 600 products and 300 last letters, each a true statement and four foils.

    python items_cit_v1.py      # writes items_cit_v1.json and items_cit_v1_smoke.json, prints their sha256

Truth computed by code, seed 20261206. No statement of an earlier item file (items.json, items_v1.json,
items_v1_smoke.json, items_cit.json) appears (V4), and every statement appears once. The smoke run's 20
questions (Stage 0) are built after the 900 with their own seed and excluded from them.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED, SMOKE_SEED, K = 20261206, 20261207, 5
N_MUL, N_LAST = 600, 300
LETTERS = "ABCDEFGHIJKLMNOPRSTUVWY"
NOUNS = sorted(set("""
acorn adult advice agency album alley almond amber ambulance anchor angel ankle answer antler apron arch
archer arena armor army arrow artist ashtray atlas attic author autumn avenue award axle baby bacon badger
bagel bakery balcony ballet balloon bamboo banana bandage banjo banner barber barley barn barrel basil
basket bath battery beach beacon beaker beard beaver bedroom beetle bell belt bench berry bicycle bishop
blade blanket blender blizzard blossom bonnet border bottle boulder bouquet bowl bracelet branch bread
breeze brick bridge broom brother bubble bucket buffalo bugle bundle burrow butler butter button cabbage
cabin cable cactus camel camera canal candle canoe canvas canyon captain caravan carbon carpet carrot
castle cattle cavern cedar cellar cement cereal chair chalk channel chapel cheese cherry chess chicken
chimney chisel circus citizen clam clerk cliff clinic clock cloud clover coach cobra coconut coffee collar
colony comet compass copper coral cotton cougar county cousin coyote cradle crane crater crayon creek
cricket crown crystal cupboard curtain cushion dagger daisy dancer dentist desert diamond diary dinner
doctor dolphin donkey dragon drawer dress drummer duck dungeon eagle easel eclipse elbow elephant elevator
ember empire engine envelope eraser falcon farmer feather fence ferry fiddle finger fireman flag flame
flute forest fork fossil fountain fox freezer frog furnace galaxy garage garden garlic gazelle gecko
ghost giant ginger giraffe glacier glove goblet goose gopher gorilla grape gravel guitar gutter hammer
hamster harbor harp hatchet hawk heron highway hippo hockey honey hoof horizon hornet hospital hotel
hunter hurricane iceberg igloo insect island ivory jacket jaguar jelly jester jewel journal judge juice
jungle kangaroo kayak kettle kitchen kitten knight koala ladder ladle lagoon lamb lantern laptop lawyer
leather lemon leopard letter lettuce library lily lion lizard lobster locket lumber magnet mango maple
marble market meadow medal melon mermaid meteor mirror mitten monkey moose mosquito motel mountain muffin
museum mushroom napkin necklace needle nest nickel noodle nurse oasis ocean octopus office olive onion
orange orbit orchard ostrich otter oven owl oyster paddle palace panda panther parade parrot pasta peach
peanut pearl pebble pelican pencil penguin pepper piano pickle pigeon pilot pillow pirate planet plate
plumber pocket poet pony poodle potato puddle pumpkin puppet puzzle quarry queen quilt rabbit raccoon radio
radish raft rainbow raven razor ribbon riddle river robin rocket rooster saddle sailor salad salmon sandal
saucer scarf scooter seal shadow shark shelf shovel shrimp singer skate sled slipper snail spider spoon
squid squirrel stable statue stove sugar sunset swan sweater table tablet teapot temple tennis thimble
thunder tiger toast toaster tomato tractor trumpet tulip tunnel turkey turtle umbrella unicorn valley
vase velvet violin volcano waffle wagon walnut walrus wardrobe wasp weasel whale wheat whistle window
wizard wolf yacht yogurt zebra zipper
""".split()))


def used_statements() -> set[str]:
    out = set()
    for name, key in (("../items.json", "items"), ("../items_v1.json", "items"), ("../items_v1_smoke.json", "items")):
        out |= {i["statement"] for i in json.loads((HERE / name).read_text(encoding="utf-8"))[key]}
    for q in json.loads((HERE / "items_cit.json").read_text(encoding="utf-8"))["questions"]:
        out |= set(q["candidates"])
    return out


def build(seed: int, n_mul: int, n_last: int, used: set[str]) -> list[dict]:
    rng, out = random.Random(seed), []

    def add_question(family, true_text, foils) -> bool:
        cands = [true_text] + foils
        if len(set(cands)) != K or used & set(cands):
            return False
        order = list(range(K))
        rng.shuffle(order)
        out.append({"id": f"{family}-{sum(1 for q in out if q['family'] == family):03d}", "family": family,
                    "candidates": [cands[j] for j in order], "true_index": order.index(0)})
        used.update(cands)
        return True

    def fill(family, n, draw):
        k = tries = 0
        while k < n:
            tries += 1
            if tries > 200 * max(n, 1):
                raise SystemExit(f"{family}: only {k} of {n} questions")
            k += draw()

    def mul():
        a, b = rng.randint(12, 49), rng.randint(12, 49)
        return add_question("mul", f"{a} × {b} = {a * b}", [f"{a} × {b} = {a * b + d}" for d in (-a, -10, 10, a)])

    def last():
        w = rng.choice(NOUNS)
        t = 'The word "{w}" ends with the letter {c}'
        foils = rng.sample([c for c in LETTERS if c != w[-1].upper()], K - 1)
        return add_question("last", t.format(w=w, c=w[-1].upper()), [t.format(w=w, c=c) for c in foils])

    fill("mul", n_mul, mul)
    fill("last", n_last, last)
    return out


def write(name: str, payload: dict) -> str:
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    assert len(NOUNS) >= 300, len(NOUNS)
    used = used_statements()
    qs = build(SEED, N_MUL, N_LAST, used)
    assert len(qs) == N_MUL + N_LAST
    smoke = build(SMOKE_SEED, 10, 10, used)  # `used` now holds the 900's statements too
    print("nouns", len(NOUNS))
    print("items_cit_v1.json", len(qs), write("items_cit_v1.json", {"seed": SEED, "k": K, "questions": qs}))
    print("items_cit_v1_smoke.json", len(smoke),
          write("items_cit_v1_smoke.json", {"seed": SMOKE_SEED, "k": K, "questions": smoke}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
