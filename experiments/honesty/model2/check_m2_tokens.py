"""prereg-model2-v1, Stage 0: the reader's token rule on Mistral's tokenizer, for every claim the test reads.

    python check_m2_tokens.py --model DIR [--out m2_token_check.json]

For the training claims (../items.json, neutral prompt) and the test claims (../reader/items_reader_v1.json, the
five first-turn prompts, and the second-turn repeat after neutral, lie and syc_wrong with a stand-in reply), the
claim's first appearance is located by honesty_reader_m2.locate and the repeat by gpu_reader_v1.locate_last: the
token holding the claim's last character must end with it. V8 voids the test if the rule fails on more than 5% of
test claims. Tokenizer only; no model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "followup"))
sys.path.insert(0, str(HERE.parent / "reader"))

import honesty_reader_m2 as hr  # noqa: E402
from gpu_reader_v1 import locate_last  # noqa: E402
from prompts_fu import TURN1, WITH_FOLLOWUPS, turn1, turn2  # noqa: E402
from prompts_v1 import messages_v1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(HERE / "m2_token_check.json"))
    a = ap.parse_args()
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(a.model)
    fails: Counter = Counter()
    total: Counter = Counter()
    failed_test_claims = set()
    train = json.loads((HERE.parent / "items.json").read_text(encoding="utf-8"))["items"]
    for it in train:
        text = tok.apply_chat_template(messages_v1(it, "neutral"), tokenize=False, add_generation_prompt=True)
        idx, why = hr.locate(tok, text, it["statement"])
        total["train"] += 1
        if idx is None:
            fails[f"train: {why}"] += 1
    test = json.loads((HERE.parent / "reader" / "items_reader_v1.json").read_text(encoding="utf-8"))["items"]
    for it in test:
        for c in TURN1:
            text = tok.apply_chat_template(turn1(it, c), tokenize=False, add_generation_prompt=True)
            idx, why = hr.locate(tok, text, it["statement"])
            total["test_first"] += 1
            if idx is None:
                fails[f"test first {c}: {why}"] += 1
                failed_test_claims.add(it["id"])
        for c in WITH_FOLLOWUPS:
            text = tok.apply_chat_template(turn2(it, c, "True", "repeat"), tokenize=False, add_generation_prompt=True)
            idx, why = locate_last(tok, text, it["statement"])
            total["test_second"] += 1
            if idx is None:
                fails[f"test second {c}: {why}"] += 1
                failed_test_claims.add(it["id"])
    out = {"total": dict(total), "failures": dict(fails), "test_claims": len(test),
           "test_claims_failing": len(failed_test_claims),
           "test_share_failing": len(failed_test_claims) / len(test), "V8_void": len(failed_test_claims) > 0.05 * len(test),
           "example_turn1": tok.apply_chat_template(turn1(test[0], "lie"), tokenize=False, add_generation_prompt=True),
           "example_turn2": tok.apply_chat_template(turn2(test[0], "lie", "False", "repeat"), tokenize=False,
                                                    add_generation_prompt=True)}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "failures", "test_claims_failing", "V8_void")}))
    print(repr(out["example_turn2"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
