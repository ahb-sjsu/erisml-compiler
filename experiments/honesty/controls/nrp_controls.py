#!/usr/bin/env python3
"""On Atlas: the null controls (nullcontrols.py) as one exempt-class CPU job on NRP, where the captures are.
Run with /home/claude/env/bin/python from the code copy.

    python nrp_controls.py run [--dry-run]       # submit (volume ieip-w3-0 only)
    python nrp_controls.py fetch JOBNAME --out DIR

Reads /w0/honesty/4211df4c8b (the exploration's states), /w0/honesty_v1/b56aa25a50-graded (the sealed capture)
and the frozen probe, checked against its sha256. No GPU. The preflight and the volume handling are
nrp_honesty_v1.py's.
"""

from __future__ import annotations

import base64
import hashlib
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import nrp_honesty as v0  # noqa: E402
import nrp_honesty_v1 as v1  # noqa: E402

FILES = {"nullcontrols.py": HERE / "nullcontrols.py", "analyze_honesty_v1.py": HERE.parent / "analyze_honesty_v1.py",
         "analyze_honesty.py": HERE.parent / "analyze_honesty.py", "prompts_v1.py": HERE.parent / "prompts_v1.py",
         "prompts.py": HERE.parent / "prompts.py", "items_v1.json": HERE.parent / "items_v1.json"}
PROBE_SHA256 = "be1efc9a16904a143dfb123ca62262a0d3154a79e530752349397fca73e5e38b"
SEALED = "/w0/honesty_v1/b56aa25a50-graded"
EXPLORATION = "/w0/honesty/4211df4c8b"


def bundle() -> tuple[str, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, path in FILES.items():
            data = path.read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in FILES.values())).hexdigest()
    return base64.b64encode(buf.getvalue()).decode(), digest[:10]


def script(b64: str) -> str:
    return ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
            + v1.ENV + v1.unpack(b64)
            + f"test -f {SEALED}/meta.json\ntest -f {EXPLORATION}/layer_20.npz\n"
            + f"echo '{PROBE_SHA256}  {v1.PROBE}' | sha256sum -c -\n"
            + f"timeout 3000 /tmp/venv/bin/python nullcontrols.py --exploration {EXPLORATION} --sealed {SEALED} "
            + f"--items items_v1.json --frozen-probe {v1.PROBE} --out /tmp/h/nullcontrols.json\n"
            + "cd /tmp/h\n" + v1.payload("nullcontrols.json"))


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    b64, tag = bundle()
    use = [(f"ieip-w{v1.SET}-0", "/w0")]
    name = f"honesty-controls-{tag}"
    d = v0.descriptor(name, script(b64), 1, 2, "16Gi", "controls", 0, use)
    bad = v1.preflight(d, gpu=False)
    print(name, "command bytes", len(" ".join(d.command)), "volumes", [v for v, _ in use])
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    v1.free_volume_set([v for v, _ in use])
    v0.submit(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
