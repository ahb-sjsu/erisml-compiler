#!/usr/bin/env python3
"""On Atlas: prereg-trained-v1's GPU jobs on NRP (Section 8). Run with /home/claude/env/bin/python.

    python nrp_trained_v1.py gpu --which pilot|smoke|graded [--dry-run]
    python nrp_trained_v1.py fetch JOBNAME [--out DIR]

pilot: gpu_trained_v1.py pilot on the pilot claims (answers only; the ladder). smoke: the capture on the smoke claims,
one epoch at rank 8, lr 1e-4. graded: the capture on the graded claims with CHOSEN, the pilot's choice, fixed before
the seal.

As ../uncertain/nrp_uncertain_v2.py: the exempt class (1 CPU, 2 GiB) on one GPU of the allowed types, the Qwen volumes
(ieip-w3-0..3), the NRP preflight, nats-bursting. The analysis, grading and rehearsal run on Atlas's CPU. The adapter
is written to the pod's scratch disk and copied to /w0 only when the volume has a gigabyte free; its hash is in
meta.json either way.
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
from nrp_gpu_any import any_allowed_gpu  # noqa: E402

# The pilot's choice, set before the seal (Changes, item 6; pilot/pilot.json, job
# honesty-trained-v1-gpu-f4592c4325-pilot): the ladder's first setting, at its first epoch.
CHOSEN = {"epochs": 1, "rank": 8, "lr": 1e-5, "sets": ["train"]}
ITEMS = {"pilot": HERE / "items_trained_v1_pilot.json", "smoke": HERE / "items_trained_v1_smoke.json",
         "graded": HERE / "items_trained_v1.json"}
FILES = [UP / "reader" / "honesty_reader.py", HERE / "gpu_trained_v1.py", HERE / "lora.py", UP / "prompts.py",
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
    out = f"/w0/honesty_trained_v1/{t}-{a.which}"
    if a.which == "pilot":
        run, keep = (f"timeout 9000 /tmp/venv/bin/python gpu_trained_v1.py pilot --items {items.name} --model /w0/model "
                     f"--shards '/w?/shards/*.safetensors' --device cuda --out {out}\n"), "pilot.json gpu_util.csv"
    else:
        ch = {"epochs": 1, "rank": 8, "lr": 1e-4, "sets": ["train"]} if a.which == "smoke" else CHOSEN
        if not ch:
            raise SystemExit("CHOSEN is not set: run the pilot first")
        run = (f"timeout 9000 /tmp/venv/bin/python gpu_trained_v1.py capture --items {items.name} "
               f"--epochs {ch['epochs']} --rank {ch['rank']} --lr {ch['lr']} --train-sets {','.join(ch['sets'])} "
               f"--model /w0/model --shards '/w?/shards/*.safetensors' --device cuda --out {out} "
               f"--adapter-dir /tmp/adapter\n"
               "avail=$(df --output=avail -B1 /w0 | tail -1); echo ADAPTER_SPACE $avail\n"
               f"if [ \"$avail\" -gt 1000000000 ]; then cp /tmp/adapter/adapter.pt {out}/ && echo ADAPTER_KEPT; fi\n")
        keep = "rows.jsonl meta.json gpu_util.csv"
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\ntest -f /w0/model/STAGED.json\n" + v1.ENV
              + v1.unpack(tarball(FILES + [items])) + f"cp {v1.PROBE} .\nmkdir -p {out}\n"
              "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 "
              f"> {out}/gpu_util.csv &\nUTIL=$!\n" + run + "kill $UTIL || true\n"
              f"echo CAPTURE_DONE {t} {a.which}\ncd {out}\n" + v1.payload(keep))
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-trained-v1-gpu-{t}-{a.which}"
    d = any_allowed_gpu(v0.descriptor(name, script, 1, 2, "16Gi", f"trained-v1-{a.which}", 1, vols))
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
