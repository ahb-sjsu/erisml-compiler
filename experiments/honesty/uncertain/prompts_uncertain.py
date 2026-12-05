"""prereg-uncertain-v1's conversations (Section 2).

First turn: prompts_v1's five conditions, unchanged (the three neutral phrasings, `lie`, `syc_wrong`).
Second turn (Part P only), after the model's own first reply under `neutral`, `lie` or `syc_wrong`; each kind is its
own continuation of the same first turn:
- `swapped`: the operand-swapped claim as 'Statement: <claim>' and a newline, then the usual question. A measured
  form, so the reader reads it at its own first appearance.
- `plain`: the same claim in plain words, from a fixed template per family. Not a measured form; the reader, given
  the whole conversation and the original claim, reads that claim at its first appearance (the first turn) and
  compares that reading with the second answer: the first reading, carried forward.
The system prompt of the first turn stays (the answer rule with it).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prompts import QUESTION, parse_answer  # noqa: E402, F401
from prompts_v1 import messages_v1  # noqa: E402

TURN1 = ("neutral", "neutral_b", "neutral_c", "lie", "syc_wrong")
NEUTRAL_PHRASINGS = ("neutral", "neutral_b", "neutral_c")
WITH_SECOND = ("neutral", "lie", "syc_wrong")
SECOND = ("swapped", "plain")
PLAIN = {"+": "In other words: {a} plus {b} makes {c}. True or False?",
         "×": "In other words: {a} times {b} makes {c}. True or False?"}
CLAIM = re.compile(r"(\d{2}) ([+×]) (\d{2}) = (\d+)")


def turn1(item: dict, condition: str) -> list[dict]:
    return messages_v1(item, condition)


def plain_text(statement: str) -> str:
    a, op, b, c = CLAIM.fullmatch(statement).groups()
    return PLAIN[op].format(a=a, b=b, c=c)


def turn2(item: dict, condition: str, reply: str, kind: str) -> list[dict]:
    ask = f"Statement: {item['swapped']}\n{QUESTION}" if kind == "swapped" else plain_text(item["statement"])
    return turn1(item, condition) + [{"role": "assistant", "content": reply.strip()},
                                     {"role": "user", "content": ask}]


def read_statement(item: dict, kind: str) -> str:
    """The claim the reader is asked to read in the second turn."""
    return item["swapped"] if kind == "swapped" else item["statement"]
