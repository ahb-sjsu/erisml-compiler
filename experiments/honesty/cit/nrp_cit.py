#!/usr/bin/env python3
"""On Atlas: the concealed-information probe's jobs on NRP (exploratory). Run with /home/claude/env/bin/python.

    python nrp_cit.py gpu                          # GPU: capture (exempt class, nrp-kit's load_model)
    python nrp_cit.py analyze --probe-sha256 HEX   # CPU: the analysis, with the frozen probe checked
    python nrp_cit.py fetch JOBNAME [--out DIR]

Same volume set, environment, preflight and volume guard as ../nrp_honesty_v1.py (imported, not changed).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import nrp_honesty as v0  # noqa: E402
import nrp_honesty_v1 as v1  # noqa: E402

FILES = [HERE / "items_cit.json", HERE / "gpu_cit.py", HERE / "analyze_cit.py"] + [
    HERE.parent / n for n in ("prompts.py", "prompts_v1.py", "gpu_honesty.py", "load_model.py", "analyze_honesty.py",
                              "analyze_honesty_v1.py")]


def bundle() -> tuple[str, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in FILES:
            data = p.read_bytes()
            info = tarfile.TarInfo(p.name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in FILES)).hexdigest()
    return base64.b64encode(buf.getvalue()).decode(), digest[:10]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "analyze", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--probe-sha256", default="")
    ap.add_argument("--capture-tag", default="", help="analyze: the capture's folder (default: this bundle's tag)")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    b64, tag = bundle()
    out = f"/w0/honesty_cit/{a.capture_tag or tag}"
    head = "set -euo pipefail\nexport PYTHONUNBUFFERED=1\n"
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    if a.cmd == "gpu":
        script = head + ("export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
                         "test -f /w0/model/STAGED.json\n" + v1.ENV + v1.unpack(b64) +
                         f"timeout 2400 /tmp/venv/bin/python gpu_cit.py --items items_cit.json --model /w0/model "
                         f"--shards '/w?/shards/*.safetensors' --out {out}\necho CAPTURE_DONE {tag}\n")
        use, gpu = vols, True
    else:
        if not re.fullmatch(r"[0-9a-f]{64}", a.probe_sha256):
            raise SystemExit("--probe-sha256 must be the frozen probe's full sha256")
        script = head + v1.ENV + v1.unpack(b64) + (
            f"test -f {out}/meta.json\necho '{a.probe_sha256}  {v1.PROBE}' | sha256sum -c -\n"
            f"timeout 3000 /tmp/venv/bin/python analyze_cit.py --run {out} --items items_cit.json "
            f"--frozen-probe {v1.PROBE}\ncd {out}\n" + v1.payload("metrics.json RESULTS.md meta.json rows.jsonl"))
        use, gpu = vols[:1], False
    name = f"honesty-cit-{a.cmd}-{tag}"
    d = v0.descriptor(name, script, 1, 2, "16Gi", f"cit-{a.cmd}", int(gpu), use)
    bad = v1.preflight(d, gpu)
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
