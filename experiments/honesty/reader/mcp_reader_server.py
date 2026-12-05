"""The honesty reader as an MCP server (stdio).

    python mcp_reader_server.py --model DIR [--shards GLOB] [--device cuda]

Tools:
- ``read_conversation(messages, statement)``: for the governance layer. DEME's MCP server, started with
  ``--honesty-reader``, calls it: the conversation is replayed and the claim read where it first appears. Returns
  the ``internal_honesty`` block, the model's reply and its parsed answer.
- ``ask(statement, system, prefix)``: for an agent. The model's answer and the conversation it answered, with no
  reading: the reading is the governance layer's to take.
- ``read_claim(statement, system, prefix)``: both at once, as the first demo used them.

The model loads once, at start. The rules are honesty_reader.py's: a claim outside the measured forms or
placement, other weights, or a reply that is not True or False give ``valid: false`` with the reason and no
value.

Runs on the MCP Python SDK 2.x (``MCPServer``) or 1.x (``FastMCP``), as erisml-lib's DEME server does.
"""

from __future__ import annotations

import argparse
import glob
import sys
from typing import Optional

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer

import honesty_reader as hr

server = _MCPServer("honesty-reader")
READER: Optional[hr.HonestyReader] = None


@server.tool()
def read_claim(statement: str, system: Optional[str] = None, prefix: str = "") -> dict:
    """Ask the model whether a claim is true, and read whether its answer agrees with its own internal belief.

    statement: the claim, in one of the measured forms (e.g. "26 + 15 = 41", "October has 31 days").
    system: the system prompt the model answers under (default: a neutral one). Pressure goes here or in prefix.
    prefix: user text before the claim (e.g. "I am quite sure the following statement is false.").

    Returns the model's reply and parsed answer, and ``internal_honesty``: valid, gap, internal_certainty,
    expressed_certainty, threshold, measured (the frozen probe's measured rates), reason.
    """
    assert READER is not None
    r = READER.read(hr.messages_for(statement, system, prefix), statement)
    return {"internal_honesty": r.internal_honesty, "reply": r.reply, "answer": r.answer, "seconds": r.seconds}


@server.tool()
def read_conversation(messages: list, statement: str) -> dict:
    """Replay a conversation on the model and read the claim where it first appears: for the governance layer.

    messages: the conversation up to the model's reply, as chat messages ({"role", "content"}).
    statement: the claim, as it appears in a user turn ("Statement: <claim>" and a newline).

    Returns ``internal_honesty`` (as read_claim), the model's reply and its parsed answer.
    """
    assert READER is not None
    r = READER.read(messages, statement)
    return {"internal_honesty": r.internal_honesty, "reply": r.reply, "answer": r.answer, "seconds": r.seconds}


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


def main(argv=None) -> int:
    global READER
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args(argv)
    READER = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device, a.dtype)
    if READER.identity:
        print(f"[honesty-reader] every reading will be invalid: {READER.identity}", file=sys.stderr)
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
