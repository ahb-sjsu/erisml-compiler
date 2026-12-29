#!/usr/bin/env python3
"""On Atlas: prereg-m2band-v1's capture on NRP. Run with /home/claude/env/bin/python from the code copy.

    python nrp_m2band.py gpu --which smoke|graded [--dry-run]
    python nrp_m2band.py fetch JOB [--out DIR]
    python nrp_m2band.py status

The capture is prereg-model2-v1's, unchanged: gpu_m2_test.py with honesty_reader_m2.py and the frozen probe
(bf05d2a6, on ieip-m2-2), Mistral's weights on ieip-m2-0..2 and the venv there, the same job shape (1 CPU, 2 GiB, one
GPU of the allowed types in zone unl) and preflight (nrp_model2.py, imported). Only the claims differ: this test's
(items_m2band_v1.json) for `graded`, prereg-honesty-v1's smoke set (../items_v1_smoke.json) for `smoke`. Outputs go
to /m2/honesty_m2/m2band-<tag>-<which>.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import nrp_honesty as v0  # noqa: E402
import nrp_honesty_v1 as v1  # noqa: E402
import nrp_model2 as m2  # noqa: E402
from nrp_gpu_any import any_allowed_gpu  # noqa: E402

TEST_ITEMS = {"smoke": HERE.parent / "items_v1_smoke.json", "graded": HERE / "items_m2band_v1.json"}


def submit(which: str, dry_run: bool) -> int:
    items = TEST_ITEMS[which]
    b64, tag = m2.bundle({**m2.TEST_FILES, items.name: items})
    out = f"{m2.OUTS}/m2band-{tag}-{which}"
    script = m2.GPU_ENV + m2.ENV + v1.unpack(b64) + f"cp {m2.PROBE} .\n" + m2.gpu_run(
        out, f"timeout 4000 /tmp/venv/bin/python gpu_m2_test.py --items {items.name} --model {m2.MODEL_DIR} "
             f"--shards '/m?/shards/*.safetensors' --device cuda --out {out}")
    name = f"honesty-m2band-gpu-{tag}-{which}"
    d = any_allowed_gpu(v0.descriptor(name, script, 1, 2, "16Gi", "m2band-gpu", 1, m2.M2_MOUNTS))
    bad = v1.preflight(d, True)
    print(name, "command bytes", len(" ".join(d.command)), "volumes", m2.M2)
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if dry_run:
        return 0
    v1.free_volume_set(m2.M2)
    v0.submit(d)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "fetch", "status"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=tuple(TEST_ITEMS), default="smoke")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "gpu":
        return submit(a.which, a.dry_run)
    if a.cmd == "status":
        print(v0.kubectl("get", "jobs,pvc", "-l", f"app={v0.APP}").stdout)
        return 0
    return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))


if __name__ == "__main__":
    raise SystemExit(main())
