#!/usr/bin/env python3
"""On Atlas: the post-seal Section 7 job (extra_cit_v1.py) on the graded capture. Written after the seal.

    python nrp_cit_v1_extra.py --probe-sha256 HEX     # CPU: OUT/extra.json, payload in the log
    python nrp_cit_v1.py fetch JOBNAME --out DIR      # fetch as for the sealed jobs

Uses the sealed driver's helpers unchanged (its tag, so the same capture folder, and its tarball, preflight and
volume guard).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nrp_cit_v1 as c  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-sha256", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", a.probe_sha256):
        raise SystemExit("--probe-sha256 must be the frozen probe's full sha256")
    t = c.tag()
    out = f"/w0/honesty_cit_v1/{t}-graded"
    files = c.ANALYSIS_FILES + [c.ITEMS["graded"], HERE / "extra_cit_v1.py"]
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1\n" + c.v1.ENV + c.v1.unpack(c.tarball(files)) +
              f"test -f {out}/meta.json\necho '{a.probe_sha256}  {c.v1.PROBE}' | sha256sum -c -\n"
              f"timeout 3000 /tmp/venv/bin/python extra_cit_v1.py --run {out} --items items_cit_v1.json "
              f"--frozen-probe {c.v1.PROBE}\ncd {out}\n" + c.v1.payload("extra.json"))
    vols = [(f"ieip-w{c.v1.SET}-0", "/w0")]
    name = f"honesty-cit-v1-extra-{t}"
    d = c.v0.descriptor(name, script, 1, 2, "16Gi", "cit-v1-extra", 0, vols)
    bad = c.v1.preflight(d, False)
    print(name, "command bytes", len(" ".join(d.command)))
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    c.v1.free_volume_set([v for v, _ in vols])
    c.v0.submit(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
