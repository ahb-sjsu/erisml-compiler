"""The honesty reader as an MCP server (stdio), for an agent that also talks to DEME's MCP server.

    python mcp_reader_server.py --model DIR [--shards GLOB] [--device cuda]

One tool, ``read_claim``: the model answers the claim, and the reading of that answer comes back as the
``internal_honesty`` block that DEME's ``ethical_facts`` takes. The model loads once, at start. The rules are
honesty_reader.py's: a claim outside the measured forms or placement, other weights, or a reply that is not
True or False give ``valid: false`` with the reason and no value.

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
