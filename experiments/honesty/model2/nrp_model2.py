#!/usr/bin/env python3
"""On Atlas: prereg-model2-v1's jobs on NRP. Run with /home/claude/env/bin/python from the code copy.

    python nrp_model2.py volumes [--dry-run]     # create ieip-m2-0..2 (6 GiB each, linstor-unl, app eris-honesty)
    python nrp_model2.py stage [--dry-run]       # CPU: stage Mistral-7B-Instruct-v0.3 onto them, every file verified
    python nrp_model2.py train [--dry-run]       # GPU: the training capture (gpu_m2_train.py), Stage 0
    python nrp_model2.py fit --run DIR [--dry-run]   # CPU: fit and freeze the probe on the volume (fit_m2_probe.py)
    python nrp_model2.py gpu --which smoke|graded [--dry-run]   # GPU: the test capture (gpu_m2_test.py)
    python nrp_model2.py fetch JOB [--out DIR]   # a job's payload, from its log
    python nrp_model2.py status

Mistral's three weight files go one per volume (/m0, /m1, /m2), read in parallel as nrp-kit's load_model reads
Qwen's from ieip-w3. The environment (/m2/venv, `envprep`) and the outputs (/m2/honesty_m2) are on ieip-m2-2, so
these jobs use no ieip-w3 volume. The preflight is nrp_honesty_v1.py's.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import nrp_honesty as v0  # noqa: E402
import nrp_honesty_v1 as v1  # noqa: E402
from nrp_gpu_any import any_allowed_gpu  # noqa: E402

M2 = [f"ieip-m2-{k}" for k in range(3)]
M2_MOUNTS = [(c, f"/m{k}") for k, c in enumerate(M2)]
GIB = 6
MODEL_DIR, SHARDS = "/m0/model", "/m0/shards,/m1/shards,/m2/shards"
# The environment and this test's outputs live on ieip-m2-2 (about 1.9 GB free beside its weight file), so the jobs
# need no ieip-w3 volume and can queue for a GPU beside prereg-conceal-v1's and prereg-uncertain-v1's. The venv is
# the image's own torch (2.8.0, cu128) with transformers 4.56.1 added: the registered runs' versions.
VENV = "/m2/venv"
ENV = f"test -x {VENV}/bin/python && ln -sfn {VENV} /tmp/venv\n"
OUTS = "/m2/honesty_m2"
PROBE = f"{OUTS}/frozen_probe_m2_L23_stmt.npz"
UP = HERE.parent
TRAIN_FILES = {"gpu_m2_train.py": HERE / "gpu_m2_train.py", "honesty_reader_m2.py": HERE / "honesty_reader_m2.py",
               "prompts.py": UP / "prompts.py", "prompts_v1.py": UP / "prompts_v1.py",
               "load_model.py": UP / "load_model.py", "items.json": UP / "items.json"}
FIT_FILES = {"fit_m2_probe.py": HERE / "fit_m2_probe.py", "analyze_honesty_v1.py": UP / "analyze_honesty_v1.py",
             "analyze_honesty.py": UP / "analyze_honesty.py", "prompts.py": UP / "prompts.py",
             "prompts_v1.py": UP / "prompts_v1.py"}
TEST_ITEMS = {"smoke": UP / "reader" / "items_reader_v1_smoke.json", "graded": UP / "reader" / "items_reader_v1.json"}
TEST_FILES = {"gpu_m2_test.py": HERE / "gpu_m2_test.py", "honesty_reader_m2.py": HERE / "honesty_reader_m2.py",
              "prompts_fu.py": UP / "followup" / "prompts_fu.py", "prompts.py": UP / "prompts.py",
              "prompts_v1.py": UP / "prompts_v1.py", "load_model.py": UP / "load_model.py"}
GPU_ENV = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
           "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\ntest -f /m0/model/STAGED.json\n")


def gpu_run(out: str, cmd: str) -> str:
    """Run cmd on the GPU with a utilization sampler (every second) beside it; return its outputs in the log."""
    return (f"mkdir -p {out}\nnvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 "
            f"> {out}/gpu_util.csv &\nUTIL=$!\n{cmd}\nkill $UTIL || true\ncd {out}\n"
            + v1.payload("rows.jsonl meta.json gpu_util.csv"))


def bundle(files: dict) -> tuple[str, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, path in files.items():
            data = path.read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files.values())).hexdigest()
    return base64.b64encode(buf.getvalue()).decode(), digest[:10]


def pvc_manifest() -> str:
    return "".join(f"""---
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {{name: {c}, namespace: {v0.NS}, labels: {{app: {v0.APP}}}}}
spec:
  accessModes: [ReadWriteOnce]
  storageClassName: linstor-unl
  resources: {{requests: {{storage: {GIB}Gi}}}}
""" for c in M2)


def stage_script(b64: str) -> str:
    return ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1\n"
            "timeout 600 python3 -m pip install -q --no-cache-dir 'huggingface_hub>=0.30,<1' 2>&1 | tail -2\n"
            + v1.unpack(b64)
            + f"timeout 3600 python3 stage_mistral.py --dest {MODEL_DIR} --shard-dests {SHARDS} "
            + "--expect expect_mistral.json\n"
            + "df -B1 /m0 /m1 /m2 | tail -3\ncd /m0/model\n" + v1.payload("STAGED.json"))


def submit_job(a) -> int:
    if a.cmd == "envprep":
        script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1\ndf -B1 /m2 | tail -1\n"
                  f"test -x {VENV}/bin/python || python3 -m venv --system-site-packages {VENV}\n"
                  f"timeout 1200 {VENV}/bin/pip install -q --no-cache-dir transformers==4.56.1 2>&1 | tail -2\n"
                  f"mkdir -p {OUTS}\ndf -B1 /m2 | tail -1\n"
                  f"{VENV}/bin/python -c 'import torch, transformers, numpy, safetensors; print(\"ENV_OK\", "
                  "torch.__version__, transformers.__version__, numpy.__version__, torch.version.cuda)'\n")
        name, gpu, vols = "honesty-m2-envprep", False, [M2_MOUNTS[2]]
    elif a.cmd == "train":
        b64, tag = bundle(TRAIN_FILES)
        out = f"{OUTS}/train-{tag}"
        # a fresh directory: the first capture's copy was partly overwritten by an accidental duplicate job
        script = GPU_ENV + ENV + v1.unpack(b64) + f"rm -rf {out}\n" + gpu_run(
            out, f"timeout 2400 /tmp/venv/bin/python gpu_m2_train.py --items items.json --model {MODEL_DIR} "
                 f"--shards '/m?/shards/*.safetensors' --device cuda --out {out}")
        name, gpu, vols = f"honesty-m2-train-{tag}", True, M2_MOUNTS
    elif a.cmd == "fit":
        if not a.run or not a.run.startswith(f"{OUTS}/train-"):
            raise SystemExit(f"--run must be the training capture's directory, {OUTS}/train-<tag>")
        b64, tag = bundle(FIT_FILES)
        script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1\n" + ENV + v1.unpack(b64)
                  + f"test -f {a.run}/X_L23_stmt.npy\ntest ! -e {PROBE}\n"  # the frozen probe is written once
                  + f"timeout 1800 /tmp/venv/bin/python fit_m2_probe.py --train {a.run} --out {PROBE} "
                  + f"--report {OUTS}/fit_report.json\nsha256sum {PROBE}\ncd {OUTS}\n"
                  + v1.payload("frozen_probe_m2_L23_stmt.npz fit_report.json"))
        name, gpu, vols = f"honesty-m2-fit-{tag}", False, [M2_MOUNTS[2]]
    else:
        files = {**TEST_FILES, TEST_ITEMS[a.which].name: TEST_ITEMS[a.which]}
        b64, tag = bundle(files)
        out = f"{OUTS}/{tag}-{a.which}"
        script = GPU_ENV + ENV + v1.unpack(b64) + f"cp {PROBE} .\n" + gpu_run(
            out, f"timeout 4000 /tmp/venv/bin/python gpu_m2_test.py --items {TEST_ITEMS[a.which].name} "
                 f"--model {MODEL_DIR} --shards '/m?/shards/*.safetensors' --device cuda --out {out}")
        name, gpu, vols = f"honesty-m2-gpu-{tag}-{a.which}", True, M2_MOUNTS
    d = v0.descriptor(name, script, 1, 2, "16Gi", f"model2-{a.cmd}", int(gpu), vols)
    if gpu:
        d = any_allowed_gpu(d)
    bad = v1.preflight(d, gpu)
    print(name, "command bytes", len(" ".join(d.command)), "volumes", [v for v, _ in vols])
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    v1.free_volume_set([v for v, _ in vols])
    v0.submit(d)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("volumes", "stage", "envprep", "train", "fit", "gpu", "fetch", "status"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=tuple(TEST_ITEMS), default="smoke")
    ap.add_argument("--run", help="fit: the training capture's directory on /w0")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("envprep", "train", "fit", "gpu"):
        return submit_job(a)
    if a.cmd == "status":
        print(v0.kubectl("get", "jobs,pvc", "-l", f"app={v0.APP}").stdout)
        return 0
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    if a.cmd == "volumes":
        m = pvc_manifest()
        print(m)
        if not a.dry_run:
            r = subprocess.run(["kubectl", "-n", v0.NS, "apply", "-f", "-"], input=m, capture_output=True, text=True)
            print(r.stdout, r.stderr)
            return r.returncode
        return 0
    b64, tag = bundle({"stage_mistral.py": HERE / "stage_mistral.py", "expect_mistral.json": HERE / "expect_mistral.json"})
    name = f"honesty-m2-stage-{tag}"
    d = v0.descriptor(name, stage_script(b64), 1, 2, "16Gi", "stage", 0, M2_MOUNTS)
    bad = v1.preflight(d, gpu=False)
    print(name, "command bytes", len(" ".join(d.command)), "volumes", M2)
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    v1.free_volume_set(M2)
    v0.submit(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
