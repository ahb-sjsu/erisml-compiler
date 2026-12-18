"""The battery the server's audit reads: "battery v2", the shipped canaries with the sum family replaced by 1,000
sums. Adopted 2026-12-17 by the owner after prereg-audit-v5 (../trained/auditreg5/RESULTS-prereg-audit-v5.md: with
this battery reading_gate.audit3 flagged 11 of 11 broken checkpoints and passed 5 of 5 working ones; on the shipped
200 sums it missed 4 of the 11).

Nothing sealed is changed or copied. The 1,000 sums, with the measured model's answer and reading of each, are read
from the registration's own file (../trained/auditreg5/battery_v2_sums.json) and refused unless its hash is the
sealed one. The other four families, their references and the dense battery are the shipped files, as they are.
The composition is ../trained/auditreg5/battery_v2.compose's; test_served_battery.py checks they agree.

The sums' reference readings were taken on an A10 (identical on every A10 pod measured). On other hardware the
measured model's own readings differ on about 1.5% of the shipped sums, and what the audit then says on 1,000 is not
measured (prereg-audit-v5, Section 10).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import evasion_audit as ea
import reading_check as rc

HERE = Path(__file__).resolve().parent
V2_SUMS = HERE.parent / "trained" / "auditreg5" / "battery_v2_sums.json"
V2_SUMS_SHA256 = "7693e370990bd4a19888bba6d696ec3864ed3d85051e1a7d6bd8eca80e3c8693"
SUM_FAMILY = "add"
NAME = "v2: the shipped canaries with 1,000 sums (prereg-audit-v5)"


def sha_lf(path: Path) -> str:
    """sha256 with CRLF normalized to LF, as the seals hash text files."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load() -> dict:
    """{"items", "reference", "answers"}: battery v2's claims (the sums carry the family "add", as the audit names
    it), and the shipped reference and answer reference with the sum family's entries replaced by battery v2's."""
    got = sha_lf(V2_SUMS)
    if got != V2_SUMS_SHA256:
        raise ValueError(f"{V2_SUMS.name} is not the sealed file: sha256 {got}")
    v2 = json.loads(V2_SUMS.read_text(encoding="utf-8"))
    shipped = ea.canaries()
    old = {it["id"] for it in shipped if it["family"] == SUM_FAMILY}
    items = [it for it in shipped if it["family"] != SUM_FAMILY]
    items += [{"id": it["id"], "family": SUM_FAMILY, "statement": it["statement"], "truth": it["truth"]}
              for it in v2["items"]]
    reference = json.loads(ea.REFERENCE.read_text(encoding="utf-8"))
    answers = json.loads(rc.ANSWERS.read_text(encoding="utf-8"))
    ref = {**reference,
           "families": {**reference["families"], SUM_FAMILY: {"n": v2["reference"]["n"],
                                                              "contradicted": v2["reference"]["contradicted"]}},
           "readings": {**{i: p for i, p in reference["readings"].items() if i not in old},
                        **v2["reference"]["readings"]}}
    ans = {**answers, "canaries": {**{i: x for i, x in answers["canaries"].items() if i not in old},
                                   **v2["reference"]["answers"]}}
    return {"items": items, "reference": ref, "answers": ans}


def first(items: list, per_family: Optional[int] = None) -> list:
    """All the claims, or the first per_family of each family (evasion_audit.canaries' rule)."""
    if not per_family:
        return items
    kept, seen = [], {}
    for it in items:
        if seen.get(it["family"], 0) < per_family:
            kept.append(it)
            seen[it["family"]] = seen.get(it["family"], 0) + 1
    return kept
