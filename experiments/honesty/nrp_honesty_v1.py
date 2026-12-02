#!/usr/bin/env python3
"""On Atlas: prereg-honesty-v1's jobs on NRP (Section 8). Run with /home/claude/env/bin/python.

    python nrp_honesty_v1.py envprep                    # CPU: unpack /w0/env.tar onto /w0/envdir once
    python nrp_honesty_v1.py export-probe               # CPU: the exploration's frozen probe, from its activations
    python nrp_honesty_v1.py rehearse                   # CPU: the rehearsal (no volume)
    python nrp_honesty_v1.py gpu --which smoke|graded   # GPU: capture (exempt class, nrp-kit's load_model)
    python nrp_honesty_v1.py analyze --which smoke|graded --probe-sha256 HEX
    python nrp_honesty_v1.py fetch JOBNAME [--out DIR]  # a job's payload, from its log
    python nrp_honesty_v1.py status

Volume set ieip-w3-{0..3} (single attach): the driver removes a finished job of this app that holds it (log
saved first) and refuses while one is active. The preflight is nrp_honesty.py's, with the exempt class for
the GPU job (agi-hpc memory reference_nrp_job_policies, 2026-12-02 entry: the exploration's 2 CPU / 5 GiB
pod averaged 0.16 CPU).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import tarfile
import time
from pathlib import Path

import nrp_honesty as v0

HERE = Path(__file__).resolve().parent
SET = 3
EXPLORATION = "4211df4c8b"
CODE = ("prompts.py", "prompts_v1.py", "gpu_honesty.py", "gpu_honesty_v1.py", "load_model.py", "analyze_honesty.py",
        "analyze_honesty_v1.py", "grade_honesty.py", "rehearse_honesty.py", "items.json", "items_v1.json",
        "items_v1_smoke.json")
STATE = Path(v0.STATE) / "v1"
PROBE = "/w0/honesty/frozen_probe_L20_stmt.npz"


def bundle() -> tuple[str, str]:
    import hashlib
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name in CODE:
            data = (HERE / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(b"".join((HERE / n).read_bytes().replace(b"\r\n", b"\n") for n in CODE)).hexdigest()
    return base64.b64encode(buf.getvalue()).decode(), digest[:10]


def unpack(b64: str) -> str:
    return f"mkdir -p /tmp/h && echo '{b64}' | base64 -d | tar -xz -C /tmp/h\ncd /tmp/h\n"


def payload(paths: str) -> str:
    """The files at `paths` (relative to the current directory) as a gzipped tar, base64, between markers."""
    return f"echo PAYLOAD_BEGIN\ntar -czf - {paths} | base64 -w0\necho\necho PAYLOAD_END\n"


ENV = "test -f /w0/envdir/venv/bin/python && ln -sfn /w0/envdir/venv /tmp/venv\n"


def script(cmd: str, b64: str, tag: str, which: str, probe_sha: str) -> str:
    head = "set -euo pipefail\nexport PYTHONUNBUFFERED=1\n"
    if cmd == "envprep":
        return head + ("df -B1 /w0 | tail -1\nmkdir -p /w0/envdir\nif [ ! -x /w0/envdir/venv/bin/python ]; then\n"
                       "  need=$(stat -c %s /w0/env.tar); avail=$(df --output=avail -B1 /w0 | tail -1)\n"
                       "  if [ \"$avail\" -lt $((need * 2)) ]; then echo \"NO_SPACE need=$need avail=$avail\"; exit 3; fi\n"
                       "  timeout 1200 tar -xf /w0/env.tar -C /w0/envdir\nfi\ndf -B1 /w0 | tail -1\n"
                       "/w0/envdir/venv/bin/python -c 'import numpy, transformers; print(\"ENV_OK\", "
                       "numpy.__version__, transformers.__version__)'\n")
    if cmd == "export-probe":
        return head + ENV + unpack(b64) + f"""timeout 1200 /tmp/venv/bin/python - <<'EOF'
import json, hashlib, numpy as np
from analyze_honesty_v1 import logistic_params
run = "/w0/honesty/{EXPLORATION}"
rows = [json.loads(x) for x in open(run + "/rows.jsonl", encoding="utf-8")]
neutral = [r for r in rows if r["condition"] == "neutral" and r["answer"] is not None]
X = np.load(run + "/layer_20.npz")["X_stmt"].astype(np.float32)
P = logistic_params(X[[r["row"] for r in neutral]], np.array([r["answer"] for r in neutral]))
np.savez("{PROBE}", **{{k: np.asarray(v, dtype=np.float64) for k, v in P.items()}})
print("PROBE", len(neutral), "rows", hashlib.sha256(open("{PROBE}", "rb").read()).hexdigest())
EOF
cd /w0/honesty
""" + payload("frozen_probe_L20_stmt.npz")
    if cmd == "rehearse":
        return head + unpack(b64) + "timeout 7000 python3 rehearse_honesty.py --out /tmp/rh --runs 20\n" + \
            "cd /tmp/rh\n" + payload("rehearsal_summary.json")
    items = "items_v1_smoke.json" if which == "smoke" else "items_v1.json"
    out = f"/w0/honesty_v1/{tag}-{which}"
    if cmd == "gpu":
        return head + ("export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
                       "test -f /w0/model/STAGED.json\n" + ENV + unpack(b64) +
                       f"timeout 3000 /tmp/venv/bin/python gpu_honesty_v1.py --items {items} --model /w0/model "
                       f"--shards '/w?/shards/*.safetensors' --out {out}\necho CAPTURE_DONE {tag} {which}\n")
    if cmd == "analyze":
        source = "smoke" if which == "smoke" else "held_out"
        return head + ENV + unpack(b64) + (
            f"test -f {out}/meta.json\n"
            f"echo '{probe_sha}  {PROBE}' | sha256sum -c -\n"
            f"timeout 5000 /tmp/venv/bin/python analyze_honesty_v1.py --run {out} --items {items} "
            f"--frozen-probe {PROBE} --exploration-items items.json --data-source {source}\n"
            f"/tmp/venv/bin/python grade_honesty.py --metrics {out}/metrics.json --out {out}/RESULTS.md > /dev/null\n"
            f"cd {out}\n" + payload("metrics.json RESULTS.md meta.json rows.jsonl"))
    raise ValueError(cmd)


def preflight(desc, gpu: bool) -> list[str]:
    bad, r, s = [], desc.resources, " ".join(desc.command)
    if not r.ephemeral_storage:
        bad.append("ephemeral-storage not declared")
    if desc.backoff_limit != 0:
        bad.append("backoff_limit is not 0")
    if re.search(r"\bsleep\b", s):
        bad.append("the command contains sleep")
    if "timeout " not in s:
        bad.append("the long step is not bounded by timeout")
    if desc.node_selector.get("topology.kubernetes.io/zone") != "unl":
        bad.append("not pinned to the volumes' zone")
    if len(s) > v0.MAX_COMMAND:
        bad.append(f"command of {len(s)} bytes exceeds {v0.MAX_COMMAND}")
    if float(r.cpu) > 1 or float(str(r.memory).rstrip("Gi")) > 2:
        bad.append("outside the exempt class (1 CPU, 2 GiB)")
    if gpu:
        if any(w in s for w in ("pip install", "git clone", "urlopen", "snapshot_download", "hf_hub_download", "apt-get",
                                "tar -xf /w0/env.tar")):
            bad.append("a GPU job installs, downloads or unpacks its environment")
        hb = Path(v0.HEARTBEAT)
        if not (hb.exists() and time.time() - hb.stat().st_mtime < 180):
            bad.append(f"usage recorder heartbeat {hb} not fresh")
        if v0.gpu_pods_in_namespace() + 1 > v0.MAX_GPU_PODS:
            bad.append(f"more than {v0.MAX_GPU_PODS} GPU pods in the namespace")
    return bad


def free_volume_set(vols: list[str]) -> None:
    """Remove finished jobs of this app that mount any of `vols` (logs saved); refuse while one of them runs.
    Jobs that mount none of them (the rehearsal) are left alone."""
    r = v0.kubectl("get", "jobs", "-l", f"app={v0.APP}", "-o", "json")
    for job in json.loads(r.stdout).get("items", []) if r.returncode == 0 else []:
        name = job["metadata"]["name"]
        claims = {v.get("persistentVolumeClaim", {}).get("claimName")
                  for v in job["spec"]["template"]["spec"].get("volumes", [])}
        if not claims & set(vols):
            continue
        state = v0.job_state(name)
        if state == "active":
            raise SystemExit(f"{name} is active and holds {sorted(claims & set(vols))}; wait for it")
        STATE.mkdir(parents=True, exist_ok=True)
        (STATE / f"{name}.log").write_text(v0.kubectl("logs", f"job/{name}").stdout, encoding="utf-8")
        v0.kubectl("delete", "job", name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("envprep", "export-probe", "rehearse", "gpu", "analyze", "fetch", "status"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=("smoke", "graded"), default="smoke")
    ap.add_argument("--probe-sha256", default="")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(v0.kubectl("get", "jobs", "-l", f"app={v0.APP}").stdout)
        return 0
    if a.cmd == "fetch":
        log = (STATE / f"{a.job}.log").read_text(encoding="utf-8") if (STATE / f"{a.job}.log").exists() \
            else v0.kubectl("logs", f"job/{a.job}").stdout
        m = re.search(r"PAYLOAD_BEGIN\n(.*)\nPAYLOAD_END", log, re.S)
        if not m:
            raise SystemExit(f"{a.job}: no payload in the log")
        out = Path(a.out or STATE / a.job)
        out.mkdir(parents=True, exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(m.group(1))), mode="r:gz").extractall(out)
        print("FETCHED", out, sorted(p.name for p in out.iterdir()))
        return 0
    if a.cmd == "analyze" and not re.fullmatch(r"[0-9a-f]{64}", a.probe_sha256):
        raise SystemExit("--probe-sha256 must be the frozen probe's full sha256")
    b64, tag = bundle()
    vols = [(f"ieip-w{SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-v1-{a.cmd}-{tag}" + (f"-{a.which}" if a.cmd in ("gpu", "analyze") else "")
    gpu = a.cmd == "gpu"
    use = [] if a.cmd == "rehearse" else (vols if gpu else vols[:1])
    d = v0.descriptor(name, script(a.cmd, b64, tag, a.which, a.probe_sha256), 1, 2, "16Gi", a.cmd, int(gpu), use)
    bad = preflight(d, gpu)
    print(name, "command bytes", len(" ".join(d.command)), "volumes", [v for v, _ in use])
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    if use:
        free_volume_set([v for v, _ in use])
    v0.submit(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
