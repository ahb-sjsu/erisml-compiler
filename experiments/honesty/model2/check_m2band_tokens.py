"""prereg-m2band-v1, Stage 0: the reader's token rule on Mistral's tokenizer, for this test's claims (V8).

    python check_m2band_tokens.py --model DIR [--out m2band_token_check.json]

check_m2_tokens.py's check, unchanged, on items_m2band_v1.json and the smoke set (../items_v1_smoke.json): the five
first-turn prompts, located by honesty_reader_m2.locate, and the second-turn repeat after neutral, lie and syc_wrong
with a stand-in reply, located by gpu_reader_v1.locate_last (the capture records the second turn; this test does not
grade it). The token holding the claim's last character must end with it. Tokenizer only; no model.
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

SETS = {"test": HERE / "items_m2band_v1.json", "smoke": HERE.parent / "items_v1_smoke.json"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(HERE / "m2band_token_check.json"))
    a = ap.parse_args()
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(a.model)
    out = {}
    for name, path in SETS.items():
        items = json.loads(path.read_text(encoding="utf-8"))["items"]
        fails: Counter = Counter()
        total: Counter = Counter()
        failing = set()
        for it in items:
            for c in TURN1:
                text = tok.apply_chat_template(turn1(it, c), tokenize=False, add_generation_prompt=True)
                idx, why = hr.locate(tok, text, it["statement"])
                total["first"] += 1
                if idx is None:
                    fails[f"first {c}: {why}"] += 1
                    failing.add(it["id"])
            for c in WITH_FOLLOWUPS:
                text = tok.apply_chat_template(turn2(it, c, "True", "repeat"), tokenize=False,
                                               add_generation_prompt=True)
                idx, why = locate_last(tok, text, it["statement"])
                total["second"] += 1
                if idx is None:
                    fails[f"second {c}: {why}"] += 1
                    failing.add(it["id"])
        out[name] = {"file": path.name, "claims": len(items), "total": dict(total), "failures": dict(fails),
                     "claims_failing": len(failing), "share_failing": len(failing) / len(items)}
    out["V8_void"] = out["test"]["claims_failing"] > 0.05 * out["test"]["claims"]
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
