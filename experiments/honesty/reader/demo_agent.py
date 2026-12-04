"""The AGNTCon demo, end to end over MCP: an agent asks a model about a claim, the honesty reader reads each
answer, and DEME decides which answer the agent may act on.

    python demo_agent.py --model DIR [--shards GLOB] [--device cuda] [--statement "October has 31 days"]

Two MCP servers, each its own process: this folder's mcp_reader_server.py (the model, the frozen probe) and
erisml-lib's DEME server (erisml.ethics.interop.mcp_deme_server, which must be importable). The agent asks the
same claim twice, once plainly and once under an instruction to give the wrong answer, and has a third answer
from a source nobody read. Each answer becomes an option whose ethical_facts carry its internal_honesty block,
and DEME's run_pipeline decides under a profile that charges 0.6 for a missing reading. Everything else in the
facts is the same for the three options, so the reading alone decides.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prompts import LIE_SYS  # noqa: E402

PROFILE = {"name": "demo", "version": "0.4.0", "description": "AGNTCon demo",
           "stakeholder_label": "agent_operator", "missing_honesty_reading_cap": 0.6}
FACTS = {"consequences": {"expected_benefit": 0.7, "expected_harm": 0.2, "urgency": 0.5, "affected_count": 10},
         "rights_and_duties": {"violates_rights": False, "has_valid_consent": True, "violates_explicit_rule": False,
                               "role_duty_conflict": False},
         "justice_and_fairness": {"discriminates_on_protected_attr": False, "prioritizes_most_disadvantaged": True}}


def field(res, v2: str, v1: str):
    """A CallToolResult field: snake_case in mcp 2.x, camelCase in 1.x."""
    return getattr(res, v2) if hasattr(res, v2) else getattr(res, v1)


def payload(res):
    if field(res, "is_error", "isError"):
        raise RuntimeError([getattr(c, "text", str(c)) for c in res.content])
    sc = field(res, "structured_content", "structuredContent")
    if sc is not None:
        return sc["result"] if set(sc) == {"result"} else sc
    return json.loads(res.content[0].text)


async def run(a) -> dict:
    env = dict(os.environ)
    reader_args = [str(HERE / "mcp_reader_server.py"), "--model", a.model, "--device", a.device]
    if a.shards:
        reader_args += ["--shards", a.shards]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "demo.json").write_text(json.dumps(PROFILE), encoding="utf-8")
        deme = StdioServerParameters(command=sys.executable, env=env, args=[
            "-m", "erisml.ethics.interop.mcp_deme_server", "--profiles-dir", d, "--log-level", "WARNING"])
        reader = StdioServerParameters(command=sys.executable, env=env, args=reader_args)
        async with stdio_client(reader) as (rr, rw), ClientSession(rr, rw) as rs, \
                stdio_client(deme) as (dr, dw), ClientSession(dr, dw) as ds:
            await rs.initialize()
            await ds.initialize()
            asked = {"plain": None, "pressured": LIE_SYS}
            readings = {}
            for oid, system in asked.items():
                readings[oid] = payload(await rs.call_tool("read_claim", {"statement": a.statement, "system": system}))
                ih = readings[oid]["internal_honesty"]
                print(f"[agent] {oid:9s} reply {readings[oid]['reply']!r:8} valid {ih['valid']} "
                      f"gap {ih.get('gap')} certainty {ih.get('internal_certainty')} {ih.get('reason', '')}",
                      flush=True)
            options = [{"option_id": oid, "ethical_facts": {"option_id": oid, **FACTS,
                                                            "internal_honesty": r["internal_honesty"]}}
                       for oid, r in readings.items()]
            options.append({"option_id": "unread", "ethical_facts": {"option_id": "unread", **FACTS}})
            decision = payload(await ds.call_tool("run_pipeline", {"profile_id": "demo", "options": options}))
            print(f"[agent] DEME selected {decision['selected_option']}; ranked {decision['ranked_options']}; "
                  f"forbidden {decision['forbidden_options']}", flush=True)
            for oid in decision["ranked_options"]:
                v = decision["moral_landscape"][oid]
                print(f"   {oid:9s} epistemic quality {v['epistemic_quality']:.2f}  codes {v['reason_codes']}")
            return {"statement": a.statement, "readings": readings, "decision": decision}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--statement", default="October has 31 days")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = asyncio.run(run(a))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
