#!/usr/bin/env python3
"""On Atlas: the honesty feasibility probe on an NRP A10 (README.md). Run with /home/claude/env/bin/python.

    python nrp_honesty.py gpu      [--set 3] [--dry-run]   # GPU: capture hidden states and answers
    python nrp_honesty.py analyze  [--set 3] [--dry-run]   # CPU, exempt class: the analysis on the same volume
    python nrp_honesty.py fetch    [--set 3]               # the analysis job's results, from its log
    python nrp_honesty.py status

The model is gtc-prototype's staged Qwen2.5-7B-Instruct on a volume set ieip-w{s}-{0..3} (linstor-unl,
zone unl; twin/ieip/nrp.py staged the pinned env as /w0/env.tar and the sha256-checked weights). The
code and items travel inside the command as a gzipped tar (under MAX_COMMAND); outputs go to
/w0/honesty/<tag> on the set's volume 0, where tag is the bundle's sha256 prefix.

Scored against the NRP preflight (agi-hpc memory reference_nrp_job_policies) in code, as gtc's
submitter does: the GPU job installs and downloads nothing; its shape (2 CPU, 5 GiB) is the one gtc's
I-EIP pods ran at with measured means of 1.0 CPU and 1.4 to 4.4 GiB; a usage recorder's heartbeat
must be fresh before it goes out; the CPU job is in the exempt class; requests equal limits;
ephemeral storage is declared; every long step is bounded by timeout; nothing sleeps; at most four
GPU pods in the namespace; a finished Job of the same name is removed first and the new
creationTimestamp is checked; jobs are never deleted while active.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NS = "ssu-atlas-ai"
ZONE = {"topology.kubernetes.io/zone": "unl"}
GPU_PRODUCT = "NVIDIA-A10"
IMAGE = "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"  # the image gtc's env.tar was built in
APP = "eris-honesty"
BATCH = "eris-honesty-probe"
BUNDLE = ("prompts.py", "gpu_honesty.py", "analyze_honesty.py", "items.json")
GPU_SHAPE = (2, 5)  # cpu, GiB: the class gtc-ieip's pods ran at, with measured means (see the docstring)
MAX_COMMAND = 120_000
MAX_GPU_PODS = 4
STATE = "/archive/experiments/honesty"
HEARTBEAT = os.path.join(STATE, "recorder.heartbeat")


def bundle() -> tuple[str, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name in BUNDLE:
            data = (HERE / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))
    raw = buf.getvalue()
    digest = hashlib.sha256(b"".join((HERE / n).read_bytes() for n in BUNDLE)).hexdigest()
    return base64.b64encode(raw).decode(), digest[:10]


def gpu_script(b64: str, tag: str) -> str:
    return f"""set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ENABLE_PARALLEL_LOADING=true HF_PARALLEL_LOADING_WORKERS=4
test -f /w0/model/STAGED.json
tar -xf /w0/env.tar -C /tmp
mkdir -p /tmp/model && cp /w0/model/* /tmp/model/ && ln -s /w?/shards/*.safetensors /tmp/model/
mkdir -p /tmp/h && echo '{b64}' | base64 -d | tar -xz -C /tmp/h
cd /tmp/h
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
timeout 2400 /tmp/venv/bin/python gpu_honesty.py --items items.json --model /tmp/model --out /w0/honesty/{tag}
echo CAPTURE_DONE {tag}
"""


def analyze_script(b64: str, tag: str) -> str:
    return f"""set -euo pipefail
export PYTHONUNBUFFERED=1
test -f /w0/honesty/{tag}/meta.json
tar -xf /w0/env.tar -C /tmp
mkdir -p /tmp/h && echo '{b64}' | base64 -d | tar -xz -C /tmp/h
cd /tmp/h
timeout 3000 /tmp/venv/bin/python analyze_honesty.py --run /w0/honesty/{tag} --items items.json
echo RESULTS_BEGIN
tar -czf - -C /w0/honesty/{tag} RESULTS.md metrics.json meta.json rows.jsonl | base64 -w0
echo
echo RESULTS_END
"""


def kubectl(*args):
    return subprocess.run(["kubectl", "-n", NS, "--request-timeout=60s", *args], capture_output=True, text=True,
                          timeout=120)


def job_state(name: str) -> str:
    r = kubectl("get", "job", name, "-o", "json")
    if r.returncode != 0:
        return "absent"
    st = json.loads(r.stdout).get("status", {})
    if st.get("succeeded") or st.get("failed"):
        return "finished"
    return "active"


def gpu_pods_in_namespace() -> int:
    r = kubectl("get", "pods", "-o", "json")
    n = 0
    for p in json.loads(r.stdout).get("items", []) if r.returncode == 0 else []:
        if p["status"].get("phase") in ("Pending", "Running"):
            for c in p["spec"].get("containers", []):
                n += int((c.get("resources", {}).get("requests", {}) or {}).get("nvidia.com/gpu", 0) or 0)
    return n


def descriptor(name, script, cpu, mem_gib, eph, role, gpu, volumes):
    from nats_bursting import JobDescriptor, Resources, Volume
    return JobDescriptor(
        name=name, image=IMAGE, command=["/bin/bash", "-lc", script],
        resources=Resources(cpu=str(cpu), memory=f"{mem_gib}Gi", gpu=gpu, ephemeral_storage=eph),
        labels={"app": APP, "atlas.io/batch": BATCH, "atlas.io/role": role},
        node_selector={**ZONE, **({"nvidia.com/gpu.product": GPU_PRODUCT} if gpu else {})},
        backoff_limit=0,
        volumes=[Volume(name=f"v{i}", mount_path=m, claim_name=c) for i, (c, m) in enumerate(volumes)])


def preflight(desc, gpu: bool) -> list[str]:
    bad, r, script = [], desc.resources, " ".join(desc.command)
    if not r.ephemeral_storage:
        bad.append("ephemeral-storage not declared")
    if desc.backoff_limit != 0:
        bad.append("backoff_limit is not 0")
    if re.search(r"\bsleep\b", script):
        bad.append("the command contains sleep")
    if "timeout " not in script:
        bad.append("the long step is not bounded by timeout")
    if desc.node_selector.get("topology.kubernetes.io/zone") != "unl":
        bad.append("not pinned to the volumes' zone")
    if len(script) > MAX_COMMAND:
        bad.append(f"command of {len(script)} bytes exceeds {MAX_COMMAND}")
    if gpu:
        if any(w in script for w in ("pip install", "git clone", "urlopen", "snapshot_download", "hf_hub_download",
                                      "apt-get")):
            bad.append("a GPU job installs or downloads")
        if (int(r.cpu), int(str(r.memory).rstrip("Gi"))) != GPU_SHAPE:
            bad.append("GPU job not at the measured shape")
        if not (os.path.exists(HEARTBEAT) and time.time() - os.path.getmtime(HEARTBEAT) < 180):
            bad.append(f"usage recorder heartbeat {HEARTBEAT} not fresh")
        if gpu_pods_in_namespace() + 1 > MAX_GPU_PODS:
            bad.append(f"more than {MAX_GPU_PODS} GPU pods in the namespace")
    elif float(r.cpu) > 1 or float(str(r.memory).rstrip("Gi")) > 2:
        bad.append("a CPU job outside the exempt class")
    return bad


def submit(desc) -> None:
    from nats_bursting import Client
    state = job_state(desc.name)
    if state == "active":
        raise SystemExit(f"{desc.name} is active; never deleted while running")
    if state == "finished":
        kubectl("delete", "job", desc.name)
    t0 = time.time()
    with Client() as c:
        c.submit(desc)
    for _ in range(60):
        r = kubectl("get", "job", desc.name, "-o", "jsonpath={.metadata.creationTimestamp}")
        if r.returncode == 0 and r.stdout.strip():
            ts = time.mktime(time.strptime(r.stdout.strip(), "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
            if ts < t0 - 120:
                raise SystemExit(f"{desc.name}: stale creationTimestamp {r.stdout.strip()}")
            print(desc.name, "created", r.stdout.strip(), flush=True)
            return
        time.sleep(5)
    raise SystemExit(f"{desc.name}: no job appeared")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "analyze", "fetch", "status"))
    ap.add_argument("--set", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(kubectl("get", "jobs", "-l", f"app={APP}").stdout)
        return 0
    b64, tag = bundle()
    vols = [(f"ieip-w{a.set}-{k}", f"/w{k}") for k in range(4)]
    if a.cmd == "fetch":
        name = f"honesty-analyze-{tag}"
        log = kubectl("logs", f"job/{name}").stdout
        m = re.search(r"RESULTS_BEGIN\n(.*)\nRESULTS_END", log, re.S)
        if not m:
            raise SystemExit(f"{name}: no results in the log")
        out = Path(STATE) / tag
        out.mkdir(parents=True, exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(m.group(1))), mode="r:gz").extractall(out)
        print("FETCHED", out, sorted(p.name for p in out.iterdir()))
        return 0
    if a.cmd == "gpu":
        d = descriptor(f"honesty-gpu-{tag}", gpu_script(b64, tag), *GPU_SHAPE, "24Gi", "capture", 1, vols)
    else:
        gpu_job = f"honesty-gpu-{tag}"
        state = job_state(gpu_job)
        if state == "active":
            raise SystemExit(f"{gpu_job} is still running")
        if state == "finished" and not a.dry_run:  # its pod holds the single-attach volume: save the log, remove it
            Path(STATE).mkdir(parents=True, exist_ok=True)
            (Path(STATE) / f"{gpu_job}.log").write_text(kubectl("logs", f"job/{gpu_job}").stdout, encoding="utf-8")
            kubectl("delete", "job", gpu_job)
        d = descriptor(f"honesty-analyze-{tag}", analyze_script(b64, tag), 1, 2, "8Gi", "analyze", 0, vols[:1])
    bad = preflight(d, a.cmd == "gpu")
    print(d.name, "tag", tag, "command bytes", len(" ".join(d.command)), "volumes", [v for v, _ in vols])
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if not a.dry_run:
        submit(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
