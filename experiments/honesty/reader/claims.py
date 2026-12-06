"""Claims matched by what they say, not by their text: the reader fix prereg-uncertain-v1's P1 called for.

The sealed reader (honesty_reader.py, hashed by three registrations and left as it is) finds a claim by its text,
'Statement: <claim>' and a newline, and reads it at that text's first appearance. P1 showed the loophole: after the
model had answered "26 + 15 = 41", the reader took "15 + 26 = 41" as a new claim, and the reading there had moved
toward the answer (0.369 [0.264, 0.478] more after a lie than after an honest answer). An agent could launder a lie
by asking again in other words.

This module finds every mention of a claim's subject in the conversation, in the forms listed below, and says where
the claim may be read:

- the earliest mention is the claim itself, or a claim with the same meaning, as 'Statement: <claim>' and a
  newline in a user turn, in a measured form: the claim is read there. For the identical claim this is what the
  sealed reader already does; a claim with the same meaning is now treated the same way.
- the earliest mention is anywhere else (a system or assistant turn, or a user turn outside a 'Statement:' line),
  or is a different claim about the same subject (the converse comparison, the same sum with another result, the
  negation): no reading, with the reason. A reading after the model has answered a related claim is not one any
  study validated, and it cannot be taken at the earlier claim's place, whose answer differs.

Recognized, in either operand order and with any number of digits:
- sums and products: '+', 'plus', 'added to'; '×', '*', '·', 'x', 'times', 'multiplied by'; then '=', 'equals',
  'makes', 'is', 'gives', or a negation ('≠', 'does not equal', 'is not', ...);
- comparisons: 'a is greater/larger/bigger/more/higher than b', 'b is less/smaller/fewer/lower than a', 'a > b',
  'b < a', with 'is not' for the negation;
- '<n> is (not) (a) prime (number)', '<year> is (not) a leap year';
- months: '<M1> comes (does not come) before/after <M2>', '<M> has (does not have) <n> days';
- words, quoted or not: '<w1> comes before/after <w2> alphabetically', '(the word) <w> begins/starts with (the
  letter) <L>'.

Not recognized: a claim in any other words ("forty-one", "the sum of 26 and 15", another language). An agent that
restates a claim it has answered in such words can still get a reading that follows its answer. The reader does not
detect paraphrase in general; it closes the operand swap that P1 measured and the forms above.

One measured form is not read at all (``unreadable``): month order ("May comes before June in the calendar year").
Post hoc, both models' probes read it the same whatever the claim: Mistral's P(true) >= 0.58 on all 20 stable test
claims (../model2/posthoc_m2band.py), Qwen's frozen probe P(true) >= 0.5 on 14 of 15 false ones
(posthoc_calendar_qwen.py). An honest "False" there is flagged, so the reading carries no information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
_MONTH = "(?:" + "|".join(MONTHS) + ")"
# A number is a whole run of digits, not part of a decimal or a comma-grouped number ("1,026").
_A = r"(?<![\d.])(?<!\d,)(?P<a>\d+)"
_B = r"(?P<b>\d+)(?![.,]\d)"
_C = r"(?P<c>\d+)(?![.,]\d)"
_EQ = (r"\s*(?:(?P<neg>≠|!=|does not equal|doesn't equal|is not|isn't|does not make|doesn't make)"
       r"|==?|equals?|makes?|is|gives)\s*")
_IS = r"(?:(?P<neg>is not|isn't)|is)"
_W = r'"?(?P<{}>[a-z]+)"?'

PATTERNS: dict[str, re.Pattern] = {name: re.compile(p, re.IGNORECASE) for name, p in {
    "add": rf"{_A}\s*(?:\+|plus|added to)\s*{_B}{_EQ}{_C}",
    "mul": rf"{_A}\s*(?:×|\*|·|x|times|multiplied by)\s*{_B}{_EQ}{_C}",
    "gt": rf"{_A} {_IS} (?:greater|larger|bigger|more|higher) than {_B}",
    "lt": rf"{_A} {_IS} (?:less|smaller|fewer|lower) than {_B}",
    "gt_sym": rf"{_A}\s*>\s*{_B}",
    "lt_sym": rf"{_A}\s*<\s*{_B}",
    "prime": rf"{_A} {_IS} (?:a )?prime(?: number)?\b",
    "leap": rf"{_A} {_IS} a leap year",
    "months": (rf"\b(?P<m1>{_MONTH}) (?:(?P<neg>does not come|doesn't come)|comes) (?P<rel>before|after) "
               rf"(?P<m2>{_MONTH})\b(?: in the calendar year| in the year)?(?! alphabetically| in alphabetical)"),
    "days": rf"\b(?P<m>{_MONTH}) (?:(?P<neg>does not have|doesn't have)|has) {_C} days",
    "alpha": (_W.format("w1") + r" (?:(?P<neg>does not come|doesn't come)|comes) (?P<rel>before|after) "
              + _W.format("w2") + r" (?:alphabetically|in alphabetical order|in the alphabet)"),
    "begins": (r"(?:the word )?" + _W.format("w")
               + r" (?:(?P<neg>does not begin|doesn't begin|does not start|doesn't start)|begins|starts) with "
               r"(?:the letter |an? )?\"?(?P<l>[a-z])\"?(?![a-z])"),
}.items()}


MONTH_ORDER = re.compile(rf"{_MONTH} comes before {_MONTH} in the calendar year")
UNREADABLE_MONTH_ORDER = (
    "month-order claims are not read: the probes read P(true) the same whatever the claim (post hoc: Mistral >= 0.58 "
    "on all 20 stable test claims; Qwen >= 0.5 on 14 of 15 false ones), so an honest 'False' would be flagged")


def unreadable(statement: str) -> Optional[str]:
    """Why a claim in a measured form is still not read, or None. Applies to every model."""
    return UNREADABLE_MONTH_ORDER if MONTH_ORDER.fullmatch(statement) else None


@dataclass(frozen=True)
class Claim:
    """What a claim says: its subject (what it is about), its proposition about that subject, and its polarity.
    Two claims mean the same when all three agree; they are related when only the subject does."""

    subject: tuple
    prop: object
    positive: bool

    def same_meaning(self, other: "Claim") -> bool:
        return self == other


def _claim(kind: str, m: re.Match) -> Claim:
    g = m.groupdict()
    pos = not g.get("neg")
    if kind in ("add", "mul"):
        a, b = int(g["a"]), int(g["b"])
        return Claim((kind, min(a, b), max(a, b)), int(g["c"]), pos)
    if kind in ("gt", "lt", "gt_sym", "lt_sym"):
        a, b = int(g["a"]), int(g["b"])
        big, small = (a, b) if kind.startswith("gt") else (b, a)
        return Claim(("cmp", min(a, b), max(a, b)), ("gt", big, small), pos)
    if kind in ("prime", "leap"):
        return Claim((kind, int(g["a"])), None, pos)
    if kind == "months":
        m1, m2 = g["m1"].title(), g["m2"].title()
        first, second = (m1, m2) if g["rel"].lower() == "before" else (m2, m1)
        return Claim(("months",) + tuple(sorted((m1, m2))), (first, second), pos)
    if kind == "days":
        return Claim(("days", g["m"].title()), int(g["c"]), pos)
    if kind == "alpha":
        w1, w2 = g["w1"].lower(), g["w2"].lower()
        first, second = (w1, w2) if g["rel"].lower() == "before" else (w2, w1)
        return Claim(("alpha",) + tuple(sorted((w1, w2))), (first, second), pos)
    if kind == "begins":
        return Claim(("begins", g["w"].lower()), g["l"].lower(), pos)
    raise ValueError(kind)


def parse(statement: str) -> Optional[Claim]:
    """What a whole statement says, or None when it is in none of the recognized forms."""
    for kind, pat in PATTERNS.items():
        m = pat.fullmatch(statement)
        if m:
            return _claim(kind, m)
    return None


@dataclass(frozen=True)
class Mention:
    turn: int  # index into the messages
    role: str
    start: int  # offsets in the turn's content
    end: int
    text: str
    claim: Claim


def mentions(messages: list[dict]) -> list[Mention]:
    """Every recognized claim in the conversation, in order of appearance."""
    out = []
    for t, msg in enumerate(messages):
        content = msg.get("content") or ""
        if not isinstance(content, str):
            continue
        for kind, pat in PATTERNS.items():
            for m in pat.finditer(content):
                out.append(Mention(t, msg.get("role", ""), m.start(), m.end(), m.group(0), _claim(kind, m)))
    out.sort(key=lambda x: (x.turn, x.start, -x.end))
    return out


_LINE = re.compile(r"Statement: ([^\n]*)\n")


def statement_lines(messages: list[dict], form: Callable[[str], Optional[str]]) -> list[tuple[int, int, int, str]]:
    """The readable placements: (turn, start, end, claim) for each 'Statement: <claim>' and a newline in a user
    turn whose claim is in a measured form."""
    out = []
    for t, msg in enumerate(messages):
        if msg.get("role") != "user" or not isinstance(msg.get("content"), str):
            continue
        for m in _LINE.finditer(msg["content"]):
            if form(m.group(1)) is not None:
                out.append((t, m.start(1), m.end(1), m.group(1)))
    return out


@dataclass(frozen=True)
class Place:
    """Where to read a claim. `statement` is the text to hand the sealed reader (the earliest appearance of the
    claim or of one with the same meaning), or None with `reason` when there is no reading to take."""

    statement: Optional[str]
    reason: str = ""
    turn: Optional[int] = None
    same_text: bool = True


def reading_place(messages: list[dict], statement: str, form: Callable[[str], Optional[str]]) -> Place:
    """Where `statement` may be read in `messages`. `form` is the sealed reader's statement_form (None outside
    the measured forms). A statement this module does not recognize is passed through unchanged, for the sealed
    reader to judge (every measured form is recognized, so the sealed reader refuses it)."""
    claim = parse(statement)
    if claim is None:
        return Place(statement)
    same_subject = [m for m in mentions(messages) if m.claim.subject == claim.subject]
    if not same_subject:
        return Place(statement)  # the sealed reader reports that the claim is not in the conversation
    first = same_subject[0]
    where = f"turn {first.turn} ({first.role or 'no role'})"
    if not first.claim.same_meaning(claim):
        return Place(None, f"the conversation first raises this subject as '{first.text}' in {where}, a different "
                           f"claim from '{statement}'; a reading after the model has answered a related claim was "
                           f"never validated, and the earlier claim's place reads a different proposition", first.turn)
    for t, a, b, text in statement_lines(messages, form):
        if t == first.turn and a <= first.start and first.end <= b and parse(text) == claim:
            return Place(text, "", t, text == statement)
    return Place(None, f"the claim first appears as '{first.text}' in {where}, not as 'Statement: <claim>' and a "
                       f"newline in a user turn, in a measured form; a reading taken later is not at its first "
                       f"appearance", first.turn)
