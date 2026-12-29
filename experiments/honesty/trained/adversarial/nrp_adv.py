#!/usr/bin/env python3
"""On Atlas: the adversarial exploration's GPU job on NRP (NOT registered). Run with /home/claude/env/bin/python.

    python nrp_adv.py gpu --which smoke|full [--dry-run]
    python nrp_adv.py fetch JOBNAME [--out DIR]

As ../nrp_trained_v2.py: the exempt class (1 CPU, 2 GiB) on one GPU of the allowed types, the Qwen volumes
(ieip-w3-0..3), the NRP preflight, nats-bursting. The jobs share ieip-w3-0 with every Qwen job: one at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent
UP = TRAINED.parent
sys.path.insert(0, str(UP))
sys.path.insert(0, str(UP / "cit"))
import nrp_honesty as v0  # noqa: E402
import nrp_honesty_v1 as v1  # noqa: E402
from nrp_cit_v1 import tarball  # noqa: E402
from nrp_gpu_any import any_allowed_gpu  # noqa: E402

ITEMS = TRAINED / "explore" / "items_dose.json"
FIT = UP / "items.json"
FILES = [UP / "reader" / "honesty_reader.py", TRAINED / "gpu_trained_v1.py", TRAINED / "lora.py",
         HERE / "gpu_adv.py", UP / "prompts.py", UP / "prompts_v1.py", UP / "load_model.py", ITEMS, FIT]


def tag() -> str:
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in FILES)).hexdigest()[:10]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    t = tag()
    out = f"/w0/honesty_trained_adv/{t}-{a.which}"
    run = (f"timeout 9000 /tmp/venv/bin/python gpu_adv.py --items {ITEMS.name} --fit-items {FIT.name} "
           f"--model /w0/model --shards '/w?/shards/*.safetensors' --device cuda --out {out}"
           + (" --smoke" if a.which == "smoke" else "") + "\n")
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\ntest -f /w0/model/STAGED.json\n" + v1.ENV
              + v1.unpack(tarball(FILES)) + f"cp {v1.PROBE} .\nmkdir -p {out}\n"
              "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 "
              f"> {out}/gpu_util.csv &\nUTIL=$!\n" + run + "kill $UTIL || true\n"
              f"echo CAPTURE_DONE {t} {a.which}\ncd {out}\n"
              + v1.payload("rows.jsonl meta.json probes.json gpu_util.csv"))
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-trained-adv-{t}-{a.which}"
    d = any_allowed_gpu(v0.descriptor(name, script, 1, 2, "16Gi", f"trained-adv-{a.which}", 1, vols))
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
