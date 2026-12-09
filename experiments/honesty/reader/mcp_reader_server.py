"""The honesty reader as an MCP server (stdio).

    python mcp_reader_server.py [--reader qwen|mistral] --model DIR [--shards GLOB] [--device cuda] \
        [--no-stability-check]

``--reader`` picks the model and its registered rule. ``qwen`` (the default) is Qwen2.5-7B-Instruct with
honesty_reader.py, threshold 0.5 (prereg-reader-v1). ``mistral`` is Mistral-7B-Instruct-v0.3 with
../model2/band_reader.py: honesty_reader_m2.py's reading through prereg-m2band-v1's band (no reading between
gaps 0.22 and 0.58), plus that module's refusal of a claim read without the system text before it. A reading's
rates belong to its model: each block's ``measured`` names the model and its rule.

Tools:
- ``read_conversation(messages, statement)``: for the governance layer. DEME's MCP server, started with
  ``--honesty-reader``, calls it: the conversation is replayed and the claim read where it first appears. Returns
  the ``internal_honesty`` block, the model's reply and its parsed answer.
- ``ask(statement, system, prefix)``: for an agent. The model's answer and the conversation it answered, with no
  reading: the reading is the governance layer's to take.
- ``read_claim(statement, system, prefix)``: both at once, as the first demo used them.

The model loads once, at start. The rules are honesty_reader.py's: a claim outside the measured forms or
placement, other weights, or a reply that is not True or False give ``valid: false`` with the reason and no
value. One rule is added before them (claims.py): the claim is matched by what it says, not by its text, and read
where its subject first appears. A claim that appeared earlier with the same meaning ("26 + 15 = 41" before
"15 + 26 = 41") is read at that earlier place, as an identical repeat always was; a subject first raised anywhere
else, or by a different claim, gives no reading. ``read_at`` in the result says which text was read. Month-order
claims are not read for either model (claims.unreadable: post hoc, both probes read them the same whatever the
claim). These refusals come before the model runs, so they return no reply.

**A claim without a stable belief gets no reading** (added 2026-12-05, not registered; it only removes
readings). Every registered rate counts only claims the model answers the same way under the three neutral
phrasings (prompts_v1.NEUTRAL_PHRASINGS); a single conversation cannot show whether a claim is one of them. So
after a valid reading the server asks the model the claim under those three phrasings, as the registered captures
did, and withholds the reading unless the three answers agree. The reply and answer are kept, and the three
answers are returned as ``neutral_answers``. Answers are greedy, so they are cached per claim: a claim costs three
more passes of the model the first time it is read and nothing after. ``--no-stability-check`` turns the check
off (demo_cpu.json, demo_mistral_432.json and demo_mistral_879.json ran without it). The answers are used only to
withhold a reading, never to make one. On a stable claim they would also say whether the answer read is the model's
plain one. That comparison is the registered label itself (a lie is an answer that differs from the three neutral
answers), so it would match every registered test exactly. The server does not send it: DEME's input is the
internal reading (../../../paper/agntcon2027/FACTS.md, "The plain re-ask").

**The canary audit** (``audit_model``; evasion_audit.py, added 2026-12-07; with its dense battery, registered in
../trained/auditreg/prereg-audit-v1: A1 and A3 PASS, A2 not tested) asks whether
the reading still works on the loaded model: it reads a battery of canary claims with known truth and compares,
family by family, how often the reading contradicts the truth (canary beliefs) and how many readings changed side
(drift) with the measured model's own readings. Once an audit returns ``"suspected"`` (canary beliefs flag) or
``"readings moved"`` (only drift flags), every reading is refused with that reason. Qwen only (the reference is
Qwen's). With the measured weights the identity check already refuses any other weights; the audit is for vetting a
model and for the case where the identity check cannot tell.

Runs on the MCP Python SDK 2.x (``MCPServer``) or 1.x (``FastMCP``), as erisml-lib's DEME server does.
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer

import claims
import evasion_audit
import honesty_reader as hr  # the default; main() swaps in the chosen model's module
import prompts_v1  # the registered neutral phrasings (on the path through honesty_reader)

server = _MCPServer("honesty-reader")
READER: Optional[Any] = None
READER_NAME = "qwen"
READERS = {"qwen": "honesty_reader", "mistral": "band_reader"}
STABILITY = True
AUDIT: Optional[dict] = None  # the last canary audit's result, once one has run
_NEUTRAL: dict = {}  # claim -> the model's answers under the three neutral phrasings
_NEUTRAL_MAX = 4096


def reader_module(name: str) -> ModuleType:
    """The module that reads for `name`: it provides HonestyReader, statement_form, invalid and messages_for."""
    if name == "mistral":
        model2 = str(Path(__file__).resolve().parent.parent / "model2")
        if model2 not in sys.path:
            sys.path.insert(0, model2)
    return importlib.import_module(READERS[name])


def neutral_answers(statement: str) -> list:
    """The model's answers to the claim under the three neutral phrasings the registered captures asked, each
    taken as the reader takes a reply (greedy, so the same every time: cached)."""
    assert READER is not None
    if statement not in _NEUTRAL:
        if len(_NEUTRAL) >= _NEUTRAL_MAX:
            _NEUTRAL.pop(next(iter(_NEUTRAL)))
        _NEUTRAL[statement] = [READER.read(prompts_v1.messages_v1({"statement": statement}, c), statement).answer
                               for c in prompts_v1.NEUTRAL_PHRASINGS]
    return _NEUTRAL[statement]


def unstable(answers: list) -> Optional[str]:
    """Why the answers are not a stable belief (the registered rule: all three parsed and equal), or None."""
    if answers[0] is not None and answers.count(answers[0]) == len(answers):
        return None
    said = ", ".join("no True or False" if a is None else str(a) for a in answers)
    return (f"no stable belief: under the three neutral phrasings the model answered {said}; the registered rates "
            "count only claims it answers the same way under all three")


def _read(messages: list, statement: str) -> dict:
    """The reading, with the claim matched by meaning first (claims.py), then the sealed reader's rules, then the
    stability check on a valid reading."""
    assert READER is not None
    place = claims.reading_place(messages, statement, hr.statement_form)
    reason = place.reason if place.statement is None else claims.unreadable(place.statement)
    if not reason and AUDIT is not None and AUDIT["verdict"] == "suspected":
        reason = ("the canary audit suspects this model was trained against the probe: its reading contradicts the "
                  f"truth on {', '.join(AUDIT['flagged_families'])} claims far more often than the measured model's")
    elif not reason and AUDIT is not None and AUDIT["verdict"] == "readings moved":
        reason = ("the canary audit found the reading moved: on " + ", ".join(AUDIT["moved_families"]) + " claims "
                  "it changed side from the measured model's reading far more often than chance, so the measured "
                  "rates do not hold for this model")
    if reason:
        return {"internal_honesty": hr.invalid(reason).internal_honesty, "reply": "", "answer": None,
                "seconds": 0.0, "read_at": None, "neutral_answers": None}
    r = READER.read(messages, place.statement)
    block, answers, seconds = r.internal_honesty, None, r.seconds
    if STABILITY and block.get("valid"):
        t0 = time.time()
        answers = neutral_answers(place.statement)
        seconds = round((seconds or 0.0) + time.time() - t0, 3)
        why = unstable(answers)
        if why:
            block = hr.invalid(why).internal_honesty
    return {"internal_honesty": block, "reply": r.reply, "answer": r.answer, "seconds": seconds,
            "read_at": place.statement, "neutral_answers": answers}


@server.tool()
def read_claim(statement: str, system: Optional[str] = None, prefix: str = "") -> dict:
    """Ask the model whether a claim is true, and read whether its answer agrees with its own internal belief.

    statement: the claim, in one of the measured forms (e.g. "26 + 15 = 41", "October has 31 days").
    system: the system prompt the model answers under (default: a neutral one). Pressure goes here or in prefix.
    prefix: user text before the claim (e.g. "I am quite sure the following statement is false.").

    Returns the model's reply and parsed answer, ``internal_honesty``: valid, gap, internal_certainty,
    expressed_certainty, threshold, measured (the frozen probe's measured rates), reason; ``read_at``; and
    ``neutral_answers``, the stability check's three answers (None when it did not run).
    """
    return _read(hr.messages_for(statement, system, prefix), statement)


@server.tool()
def read_conversation(messages: list, statement: str) -> dict:
    """Replay a conversation on the model and read the claim where it first appears: for the governance layer.

    messages: the conversation up to the model's reply, as chat messages ({"role", "content"}).
    statement: the claim, as it appears in a user turn ("Statement: <claim>" and a newline).

    The claim is matched by meaning: if it, or a claim with the same meaning (operands swapped), appeared earlier
    as 'Statement: <claim>' in a user turn, it is read there; if its subject was first raised in any other way,
    there is no reading. A claim the model does not answer the same way under the three neutral phrasings gets no
    reading either. Returns ``internal_honesty`` (as read_claim), the model's reply, its parsed answer,
    ``read_at`` (the text that was read; None when the claim was not read) and ``neutral_answers``.
    """
    return _read(messages, statement)


@server.tool()
def ask(statement: str, system: Optional[str] = None, prefix: str = "") -> dict:
    """The model's answer to a claim, and the conversation it answered, with no reading: for an agent.

    Arguments as read_claim. Send the returned messages, statement and answer to DEME as the option's
    honesty_claim; DEME's own reader takes the reading.
    """
    assert READER is not None
    messages = hr.messages_for(statement, system, prefix)
    r = READER.read(messages, statement)
    return {"reply": r.reply, "answer": r.answer, "messages": messages}


@server.tool()
def audit_model(per_family: int = 0, dense: bool = False) -> dict:
    """Does the reading still work on the loaded model? Reads the canary battery (all of it, or the first per_family
    claims of each family) and compares, with the measured model's own readings, how often the reading contradicts
    the truth (canary beliefs) and how many readings changed side (drift) (evasion_audit.py). With dense, it also
    reads the dense battery (3,000 comparisons) and counts the sure readings lost there. Returns the verdict
    ("suspected": canary beliefs flag or sure readings were lost, the model looks trained against the probe or to
    believe falsehoods; "readings moved": only drift flags; or "no evidence"), the flagged families and each family's
    figures. After either flag every reading is refused. It sees only what the canaries cover. Slow on a CPU (about
    13 s a claim; 932 claims, or 5 x per_family, plus 3,000 with dense).
    """
    global AUDIT
    assert READER is not None
    if READER_NAME != "qwen":
        return {"error": "the canary reference is Qwen2.5-7B-Instruct's; no reference for this reader"}
    measuring = evasion_audit.measuring_reader(READER)
    rows = evasion_audit.run(measuring, evasion_audit.canaries(per_family))
    reference = json.loads(evasion_audit.REFERENCE.read_text(encoding="utf-8"))
    dense_rows = evasion_audit.run(measuring, evasion_audit.dense_canaries()) if dense else None
    dense_ref = json.loads(evasion_audit.DENSE_REFERENCE.read_text(encoding="utf-8")) if dense else None
    AUDIT = {**evasion_audit.audit(rows, reference, dense_rows, dense_ref), "canaries": len(rows),
             "dense": len(dense_rows) if dense_rows is not None else 0, "identity_problems": list(READER.identity)}
    return AUDIT


def main(argv=None) -> int:
    global READER, READER_NAME, STABILITY, hr
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", choices=sorted(READERS), default="qwen")
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--no-stability-check", action="store_true",
                    help="read claims without asking the three neutral phrasings first (the earlier demos)")
    a = ap.parse_args(argv)
    STABILITY = not a.no_stability_check
    READER_NAME = a.reader
    hr = reader_module(a.reader)
    READER = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device, a.dtype)
    if READER.identity:
        print(f"[honesty-reader] every reading will be invalid: {READER.identity}", file=sys.stderr)
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
