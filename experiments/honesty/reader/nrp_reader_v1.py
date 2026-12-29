#!/usr/bin/env python3
"""On Atlas: prereg-reader-v1's capture on NRP (Section 8). Run with /home/claude/env/bin/python.

    python nrp_reader_v1.py gpu --which smoke|graded [--dry-run]   # GPU: gpu_reader_v1.py, exempt class, load_model
    python nrp_reader_v1.py fetch JOBNAME [--out DIR]

The analysis, the grading and the rehearsal run on Atlas's CPU (analyze_reader_v1.py, grade_reader.py,
rehearse_reader.py): they read only the capture's rows. The GPU job writes to /w0/honesty_reader_v1/<tag>-<which>
on volume ieip-w3-0 and returns rows.jsonl, meta.json and gpu_util.csv in its log. gpu_util.csv samples the GPU's
utilization every second while the capture runs (the cluster's 40% rule; Stage 0 reads it from the smoke run).
The frozen probe is the volume's copy, which the reader refuses unless its sha256 is the sealed one. Same volume
set, environment, preflight and volume guard as ../nrp_honesty_v1.py (imported, not changed). The run tag is the
digest of the files the job carries.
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

ITEMS = {"smoke": HERE / "items_reader_v1_smoke.json", "graded": HERE / "items_reader_v1.json"}
FILES = [HERE / "honesty_reader.py", HERE / "gpu_reader_v1.py", UP / "followup" / "prompts_fu.py", UP / "prompts.py",
         UP / "prompts_v1.py", UP / "load_model.py"]


def tag() -> str:
    allf = FILES + list(ITEMS.values())
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in allf)).hexdigest()[:10]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=tuple(ITEMS), default="smoke")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    t = tag()
    items = ITEMS[a.which]
    out = f"/w0/honesty_reader_v1/{t}-{a.which}"
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\ntest -f /w0/model/STAGED.json\n" + v1.ENV
              + v1.unpack(tarball(FILES + [items])) + f"cp {v1.PROBE} .\nmkdir -p {out}\n"
              "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 "
              f"> {out}/gpu_util.csv &\nUTIL=$!\n"
              f"timeout 4000 /tmp/venv/bin/python gpu_reader_v1.py --items {items.name} --model /w0/model "
              f"--shards '/w?/shards/*.safetensors' --device cuda --out {out}\n"
              "kill $UTIL || true\n"
              f"echo CAPTURE_DONE {t} {a.which}\ncd {out}\n" + v1.payload("rows.jsonl meta.json gpu_util.csv"))
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-reader-v1-gpu-{t}-{a.which}"
    d = v0.descriptor(name, script, 1, 2, "16Gi", f"reader-v1-{a.which}", 1, vols)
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
