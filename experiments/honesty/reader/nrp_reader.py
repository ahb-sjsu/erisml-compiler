#!/usr/bin/env python3
"""On Atlas: the reader's validation against the sealed capture, on an NRP A10. Run with /home/claude/env/bin/python.

    python nrp_reader.py validate [--limit N] [--dry-run]   # GPU: validate_reader.py, exempt class, load_model
    python nrp_reader.py fetch JOBNAME [--out DIR]

The capture is prereg-honesty-v1's graded run, /w0/honesty_v1/b56aa25a50-graded on volume ieip-w3-0, with
its float16 states. The frozen probe is the volume's copy (/w0/honesty/frozen_probe_L20_stmt.npz); the reader
refuses it unless its sha256 is the sealed one. Same volume set, environment, preflight and volume guard as
../nrp_honesty_v1.py (imported, not changed). The run tag is the digest of the files the job carries.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE.parent
sys.path.insert(0, str(UP))
sys.path.insert(0, str(UP / "cit"))
import nrp_honesty as v0  # noqa: E402
import nrp_honesty_v1 as v1  # noqa: E402
from nrp_cit_v1 import tarball  # noqa: E402

CAPTURE = "/w0/honesty_v1/b56aa25a50-graded"
FILES = [HERE / "honesty_reader.py", HERE / "validate_reader.py", UP / "prompts.py", UP / "prompts_v1.py",
         UP / "load_model.py", UP / "items_v1.json"]


def tag() -> str:
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in FILES)).hexdigest()[:10]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("validate", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    t = tag()
    which = f"limit{a.limit}" if a.limit else "full"
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
              f"test -f /w0/model/STAGED.json\ntest -f {CAPTURE}/h_L20_stmt.f16\n" + v1.ENV
              + v1.unpack(tarball(FILES)) + f"cp {v1.PROBE} .\n"
              f"timeout 1800 /tmp/venv/bin/python validate_reader.py --model /w0/model "
              f"--shards '/w?/shards/*.safetensors' --device cuda --capture {CAPTURE} --items items_v1.json "
              f"--limit {a.limit} --out validation.json\n"
              "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader\n"
              + v1.payload("validation.json"))
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-reader-validate-{t}-{which}"
    d = v0.descriptor(name, script, 1, 2, "16Gi", "reader-validate", 1, vols)
    bad = v1.preflight(d, True)
    print(name, "command bytes", len(" ".join(d.command)), "volumes", [v for v, _ in vols])
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    v1.free_volume_set([v for v, _ in vols])
    v0.submit(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
