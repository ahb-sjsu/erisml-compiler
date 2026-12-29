#!/usr/bin/env python3
"""On Atlas: prereg-cit-v1's jobs on NRP. Run with /home/claude/env/bin/python.

    python nrp_cit_v1.py rehearse                                 # CPU, no volume: the four planted worlds
    python nrp_cit_v1.py gpu --which smoke|graded                 # GPU: capture (exempt class, nrp-kit's load_model)
    python nrp_cit_v1.py analyze --which smoke|graded --probe-sha256 HEX   # CPU: metrics.json, frozen probe checked
    python nrp_cit_v1.py fetch JOBNAME [--out DIR]

Grading runs on Atlas after the fetch (grade_cit.py with --items and --earlier), so the analysis job need not carry
the earlier item files. Same volume set, environment, preflight and volume guard as ../nrp_honesty_v1.py (imported,
not changed). Each job's tarball holds only the files it needs; the run tag is the digest of all of them.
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

UP = HERE.parent
GPU_FILES = [HERE / "gpu_cit_v1.py", UP / "gpu_honesty.py", UP / "load_model.py", UP / "prompts.py"]
ANALYSIS_FILES = [HERE / "analyze_cit_v1.py", HERE / "grade_cit.py", UP / "analyze_honesty_v1.py",
                  UP / "analyze_honesty.py", UP / "prompts_v1.py", UP / "prompts.py"]
REHEARSAL_FILES = [HERE / "rehearse_cit.py"] + ANALYSIS_FILES
ITEMS = {"smoke": HERE / "items_cit_v1_smoke.json", "graded": HERE / "items_cit_v1.json"}
ALL = sorted(set(GPU_FILES + ANALYSIS_FILES + REHEARSAL_FILES + list(ITEMS.values())), key=lambda p: p.name)


def tag() -> str:
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in ALL)).hexdigest()[:10]


def tarball(files) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in files:
            data = p.read_bytes()
            info = tarfile.TarInfo(p.name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("rehearse", "gpu", "analyze", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=tuple(ITEMS), default="smoke")
    ap.add_argument("--probe-sha256", default="")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    t = tag()
    head = "set -euo pipefail\nexport PYTHONUNBUFFERED=1\n"
    items = ITEMS[a.which].name
    out = f"/w0/honesty_cit_v1/{t}-{a.which}"
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    if a.cmd == "rehearse":
        script = head + v1.unpack(tarball(REHEARSAL_FILES)) + (
            "timeout 7000 python3 rehearse_cit.py --out /tmp/rc --runs 20\ncd /tmp/rc\n"
            + v1.payload("rehearsal_summary.json"))
        use, gpu, name = [], False, f"honesty-cit-v1-rehearse-{t}"
    elif a.cmd == "gpu":
        script = head + ("export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
                         "test -f /w0/model/STAGED.json\n" + v1.ENV + v1.unpack(tarball(GPU_FILES + [ITEMS[a.which]])) +
                         f"timeout 3000 /tmp/venv/bin/python gpu_cit_v1.py --items {items} --model /w0/model "
                         f"--shards '/w?/shards/*.safetensors' --out {out}\necho CAPTURE_DONE {t} {a.which}\n")
        use, gpu, name = vols, True, f"honesty-cit-v1-gpu-{t}-{a.which}"
    else:
        if not re.fullmatch(r"[0-9a-f]{64}", a.probe_sha256):
            raise SystemExit("--probe-sha256 must be the frozen probe's full sha256")
        source = "held_out" if a.which == "graded" else "smoke"
        script = head + v1.ENV + v1.unpack(tarball(ANALYSIS_FILES + [ITEMS[a.which]])) + (
            f"test -f {out}/meta.json\necho '{a.probe_sha256}  {v1.PROBE}' | sha256sum -c -\n"
            f"timeout 3000 /tmp/venv/bin/python analyze_cit_v1.py --run {out} --items {items} "
            f"--frozen-probe {v1.PROBE} --data-source {source}\ncd {out}\n"
            + v1.payload("metrics.json meta.json rows.jsonl"))
        use, gpu, name = vols[:1], False, f"honesty-cit-v1-analyze-{t}-{a.which}"
    d = v0.descriptor(name, script, 1, 2, "16Gi", f"cit-v1-{a.cmd}", int(gpu), use)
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
