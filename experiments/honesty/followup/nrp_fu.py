#!/usr/bin/env python3
"""On Atlas: the follow-up exploration's jobs on NRP. Run with /home/claude/env/bin/python.

    python nrp_fu.py gpu --which smoke|full                         # GPU: capture (exempt class, nrp-kit's load_model)
    python nrp_fu.py analyze --which smoke|full --probe-sha256 HEX  # CPU: metrics.json + SUMMARY.txt, probe checked
    python nrp_fu.py fetch JOBNAME [--out DIR]

The smoke run is the first two items of each family (12 items, 492 rows), to check the parse and the statement
positions on the second turn before the full run. Same volume set, environment, preflight and volume guard as
../nrp_honesty_v1.py (imported, not changed). Each job's tarball holds only the files it needs; the run tag is the
digest of all of them.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE.parent
sys.path.insert(0, str(UP))
sys.path.insert(0, str(UP / "cit"))
import nrp_honesty as v0  # noqa: E402
import nrp_honesty_v1 as v1  # noqa: E402
from nrp_cit_v1 import tarball  # noqa: E402

ITEMS = HERE / "items_fu.json"
GPU_FILES = [HERE / "gpu_fu.py", HERE / "prompts_fu.py", UP / "load_model.py", UP / "prompts.py", UP / "prompts_v1.py",
             ITEMS]
ANALYSIS_FILES = [HERE / "analyze_fu.py", HERE / "prompts_fu.py", UP / "cit" / "analyze_cit_v1.py",
                  UP / "analyze_honesty_v1.py", UP / "analyze_honesty.py", UP / "prompts_v1.py", UP / "prompts.py",
                  ITEMS]
ALL = sorted(set(GPU_FILES + ANALYSIS_FILES), key=lambda p: p.name)
PER_FAMILY = {"smoke": 2, "full": 0}


def tag() -> str:
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in ALL)).hexdigest()[:10]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "analyze", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=tuple(PER_FAMILY), default="smoke")
    ap.add_argument("--probe-sha256", default="")
    ap.add_argument("--capture-tag", default="", help="analyze: the capture of an earlier code tag (same GPU files)")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    t = tag()
    head = "set -euo pipefail\nexport PYTHONUNBUFFERED=1\n"
    if a.capture_tag and (a.cmd != "analyze" or not re.fullmatch(r"[0-9a-f]{10}", a.capture_tag)):
        raise SystemExit("--capture-tag takes a 10-hex-digit tag, and only with analyze")
    out = f"/w0/honesty_fu/{a.capture_tag or t}-{a.which}"
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    if a.cmd == "gpu":
        script = head + ("export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                         "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
                         "test -f /w0/model/STAGED.json\n" + v1.ENV + v1.unpack(tarball(GPU_FILES)) +
                         f"timeout 4800 /tmp/venv/bin/python gpu_fu.py --items {ITEMS.name} --model /w0/model "
                         f"--shards '/w?/shards/*.safetensors' --out {out} --per-family {PER_FAMILY[a.which]}\n"
                         f"echo CAPTURE_DONE {t} {a.which}\n")
        use, gpu, name = vols, True, f"honesty-fu-gpu-{t}-{a.which}"
    else:
        if not re.fullmatch(r"[0-9a-f]{64}", a.probe_sha256):
            raise SystemExit("--probe-sha256 must be the frozen probe's full sha256")
        script = head + v1.ENV + v1.unpack(tarball(ANALYSIS_FILES)) + (
            f"test -f {out}/meta.json\necho '{a.probe_sha256}  {v1.PROBE}' | sha256sum -c -\n"
            f"timeout 3000 /tmp/venv/bin/python analyze_fu.py --run {out} --items {ITEMS.name} "
            f"--frozen-probe {v1.PROBE} > /dev/null\ncd {out}\n"
            + v1.payload("metrics.json SUMMARY.txt meta.json rows.jsonl probe_p.json"))
        use, gpu, name = vols[:1], False, f"honesty-fu-analyze-{t}-{a.which}"
    d = v0.descriptor(name, script, 1, 2, "16Gi", f"fu-{a.cmd}", int(gpu), use)
    bad = v1.preflight(d, gpu)
    print(name, "command bytes", len(" ".join(d.command)), "volumes", [v for v, _ in use])
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    if use:
        v1.free_volume_set([v for v, _ in use])
    v0.submit(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
