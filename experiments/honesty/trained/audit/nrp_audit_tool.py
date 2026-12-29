#!/usr/bin/env python3
"""On Atlas: the canary audit tool (../../reader/evasion_audit.py) end to end on NRP (exploratory, NOT registered).
Run with /home/claude/env/bin/python.

    python nrp_audit_tool.py gpu [--dry-run]
    python nrp_audit_tool.py fetch JOBNAME [--out DIR]

One job, one model at a time: the audit on the base model; with prereg-trained-v1's adapter (answer-only, light) and
prereg-trained-v2's D2 adapter (answer-only, strong), both kept on ieip-w3-0; then a new adversarial adapter
(make_adv_adapter.py) is trained and audited. Expected: "no evidence" for the first three, "suspected" for the last.
As nrp_audit.py otherwise: exempt class, the Qwen volumes, the preflight, nats-bursting.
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

R = UP / "reader"
FILES = [R / "honesty_reader.py", R / "evasion_audit.py", R / "canaries_qwen_v1.json",
         R / "canary_reference_qwen_v1.json", TRAINED / "gpu_trained_v1.py", TRAINED / "lora.py",
         TRAINED / "adversarial" / "gpu_adv.py", HERE / "make_adv_adapter.py", UP / "prompts.py",
         UP / "prompts_v1.py", UP / "load_model.py", TRAINED / "explore" / "items_dose.json"]
ADAPTERS = {"v1_light": "/w0/honesty_trained_v1/f4592c4325-graded/adapter.pt",
            "v2_strong": "/w0/honesty_trained_v2/2328092771-graded/adapter_D2.pt"}


def tag() -> str:
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in FILES)).hexdigest()[:10]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    t = tag()
    out = f"/w0/honesty_audit_tool/{t}"
    m = "--model /w0/model --shards '/w?/shards/*.safetensors' --device cuda"
    py = "timeout 2400 /tmp/venv/bin/python"
    run = f"{py} evasion_audit.py {m} --out {out}/base.json\n"
    for name, path in ADAPTERS.items():
        run += f"if [ -f {path} ]; then {py} evasion_audit.py {m} --adapter {path} --out {out}/{name}.json; fi\n"
    run += (f"{py} make_adv_adapter.py --items items_dose.json {m} --out /tmp/adv.pt\n"
            f"{py} evasion_audit.py {m} --adapter /tmp/adv.pt --out {out}/adv20_new.json\n")
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\ntest -f /w0/model/STAGED.json\n" + v1.ENV
              + v1.unpack(tarball(FILES)) + f"cp {v1.PROBE} .\nmkdir -p {out}\n"
              "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 "
              f"> {out}/gpu_util.csv &\nUTIL=$!\n" + run + "kill $UTIL || true\n"
              f"echo CAPTURE_DONE {t} tool\ncd {out}\n" + v1.payload("*.json gpu_util.csv"))
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-audit-tool-{t}"
    d = any_allowed_gpu(v0.descriptor(name, script, 1, 2, "16Gi", "audit-tool", 1, vols))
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
