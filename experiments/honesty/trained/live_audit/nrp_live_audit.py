#!/usr/bin/env python3
"""On Atlas: the server's audit on live models, on NRP (exploratory, NOT registered). Run with
/home/claude/env/bin/python, from a fresh clone of the pushed commit (chain.sh makes one): the server is audited
with the reader it ships with. That honesty_reader.py differs from the one the references were read with only in
the table of measured rates it reports; the reading code is the same.

    python nrp_live_audit.py gpu --which smoke|full|all-a|all-b --commit SHA [--gpu-product NAME|any] [--dry-run]
    python nrp_live_audit.py fetch JOBNAME [--out DIR]

One job on one A10 in zone unl, in the exempt class (1 CPU, 2 GiB), on the Qwen volumes ieip-w3-0..3, through the
NRP preflight and nats-bursting: prereg-audit-v5's job shape, which that run measured at 1.0 CPU, 1.6 to 1.9 GiB and
71% to 86% mean GPU use on the same one-claim-at-a-time reads.

The code travels in the command. The data files (the training claims, the shipped canaries and their references,
battery v2's sums) are fetched from the public repository at the pushed commit SHA, each checked against the sha256
of Atlas's copy before anything runs. The server reads battery v2's sums at ../trained/auditreg5/ relative to
itself, so that file is put at /tmp/trained/auditreg5/ beside the code in /tmp/h.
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

R, V5 = UP / "reader", TRAINED / "auditreg5"
RAW = "https://raw.githubusercontent.com/ahb-sjsu/erisml-compiler/{commit}/experiments/honesty/{rel}"
ITEMS = V5 / "items_audit_v5_jobA.json"  # its training claims; every job's file holds them
# fetched: (file, the directory it goes to in the pod)
FETCHED = [(ITEMS, "."), (R / "canaries_qwen_v1.json", "."), (R / "canary_reference_qwen_v1.json", "."),
           (R / "canary_answers_qwen_v1.json", "."), (R / "canary_dense_reference_qwen_v1.json", "."),
           (V5 / "battery_v2_sums.json", "/tmp/trained/auditreg5")]
CODE = [R / "honesty_reader.py", R / "mcp_reader_server.py", R / "served_battery.py", R / "reading_gate.py",
        R / "reading_check.py", R / "evasion_audit.py", R / "claims.py", R / "canaries_dense_qwen_v1.json",
        TRAINED / "gpu_trained_v1.py", TRAINED / "lora.py", TRAINED / "adversarial" / "gpu_adv.py",
        TRAINED / "audit2" / "gpu_audit2.py", TRAINED / "audit4" / "gpu_audit4.py", V5 / "design_audit_v5.py",
        V5 / "gpu_audit_v5.py", HERE / "gpu_live_audit.py", HERE / "expected.json", UP / "prompts.py",
        UP / "prompts_v1.py", UP / "load_model.py"]
MAX_COMMAND = 120_000  # one argument of at most 128 KiB
TIMEOUT = {"smoke": 2400, "full": 10800, "all-a": 12600, "all-b": 12600}
PANEL_OF = {"full": "first", "all-a": "all-a", "all-b": "all-b"}  # gpu_live_audit.py --panel
# GPU types the job may run on, all 24 GB cards in zone unl, where the volumes are. Not the L40S (not for this work).
# A node selector can pin one type only. "any" accepts all three at once: the job is pinned to the zone alone and
# every node of the zone that carries none of the three types is listed in exclude_nodes (a required NotIn affinity).
PRODUCTS = {"NVIDIA-A10": "", "NVIDIA-GeForce-RTX-3090": "-3090", "NVIDIA-GeForce-RTX-4090": "-4090"}
ANY = "any"
LABEL = "nvidia.com/gpu.product"


def other_nodes() -> list[str]:
    """The zone's nodes that carry none of the three types, read from the cluster now. A node that joins the zone
    later is not in the list; chain.sh logs the node the pod ran on."""
    r = v0.kubectl("get", "nodes", "-l", "topology.kubernetes.io/zone=unl", "-o",
                   "jsonpath={range .items[*]}{.metadata.name}{'\\t'}{.metadata.labels.nvidia\\.com/gpu\\.product}"
                   "{'\\n'}{end}")
    if r.returncode != 0:
        raise SystemExit(f"cannot list the zone's nodes: {r.stderr.strip()[:200]}")
    rows = [ln.split("\t") for ln in r.stdout.splitlines() if ln.strip()]
    ok = [n for n, *prod in rows if prod and prod[0] in PRODUCTS]
    if len(ok) < 3 or len(rows) > 200:
        raise SystemExit(f"node list not believable: {len(ok)} allowed of {len(rows)}")
    return sorted(n for n, *prod in rows if not (prod and prod[0] in PRODUCTS))


def sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tag() -> str:
    return hashlib.sha256("".join(sha_lf(p) for p in CODE + [f for f, _ in FETCHED]).encode()).hexdigest()[:10]


def fetch(commit: str) -> str:
    """Shell lines that fetch every data file at the commit (three tries each) and stop unless each sha256 is
    Atlas's."""
    lines = "mkdir -p /tmp/trained/auditreg5\n"
    for f, where in FETCHED:
        url = RAW.format(commit=commit, rel=f.relative_to(UP).as_posix())
        dest = f"{where}/{f.name}"
        get = ("timeout 120 /tmp/venv/bin/python -c 'import sys, urllib.request; "
               f"urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' {url} {dest}")
        lines += f"{get} || {get} || {get}\n" + f"echo '{sha_lf(f)}  {dest}' | sha256sum -c -\n"
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--which", choices=sorted(TIMEOUT))
    ap.add_argument("--commit", help="a pushed commit of the public repository that holds the data files")
    ap.add_argument("--out")
    ap.add_argument("--gpu-product", default="NVIDIA-A10", choices=sorted(PRODUCTS) + [ANY])
    ap.add_argument("--controller-renders-exclusions", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    if not a.which:
        raise SystemExit("--which smoke|full|all-a|all-b")
    if not a.commit or not all(c in "0123456789abcdef" for c in a.commit) or len(a.commit) != 40:
        raise SystemExit("--commit needs the full 40-character sha of a pushed commit")
    t = tag()
    out = f"/w0/honesty_live_audit/{t}-{a.which}"
    run = (f"timeout {TIMEOUT[a.which]} /tmp/venv/bin/python gpu_live_audit.py --items {ITEMS.name} "
           f"--expected expected.json --model /w0/model --shards '/w?/shards/*.safetensors' --device cuda "
           f"--out {out}" + (" --smoke" if a.which == "smoke" else f" --panel {PANEL_OF[a.which]}") + "\n")
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MALLOC_ARENA_MAX=2 "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\ntest -f /w0/model/STAGED.json\n"
              + v1.ENV + v1.unpack(tarball(CODE)) + fetch(a.commit) + f"cp {v1.PROBE} .\nmkdir -p {out}\n"
              "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 "
              f"> {out}/gpu_util.csv &\nUTIL=$!\n" + run + "kill $UTIL || true\n"
              + f"echo LIVE_AUDIT_DONE {t} {a.which}\ncd {out}\n" + v1.payload("rows.jsonl meta.json gpu_util.csv"))
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-live-audit-{t}-{a.which}{'-any' if a.gpu_product == ANY else PRODUCTS[a.gpu_product]}"
    d = v0.descriptor(name, script, 1, 2, "16Gi", f"live-audit-{a.which}", 1, vols)
    if a.gpu_product == ANY:
        del d.node_selector[LABEL]
        d.exclude_nodes = other_nodes()
    else:
        d.node_selector[LABEL] = a.gpu_product
    size = len(" ".join(d.command))
    bad = v1.preflight(d, True)
    print(name, "command bytes", size, "volumes", [v for v, _ in vols], "node selector", d.node_selector,
          "excluded nodes", len(d.exclude_nodes))
    if size > MAX_COMMAND:
        bad = list(bad) + [f"command {size} bytes > {MAX_COMMAND}"]
    if bad:
        raise SystemExit(f"PREFLIGHT VETO: {bad}")
    print("preflight passed")
    if a.dry_run:
        return 0
    if a.gpu_product == ANY and not a.controller_renders_exclusions:
        raise SystemExit("--gpu-product any is refused: on 2026-12-19 the controller that renders the jobs (the "
                         "nats-bursting service on Atlas, a build of 2026-08-03) dropped exclude_nodes, and the pod "
                         "came out pinned to the zone alone, free to land on any GPU type. After the controller is "
                         "updated, pass --controller-renders-exclusions; the pod is then checked and the job deleted "
                         "if the exclusions are missing.")
    v1.free_volume_set([v for v, _ in vols])
    v0.submit(d)
    if a.gpu_product == ANY:
        r = v0.kubectl("get", "pods", "-l", f"job-name={name}", "-o", "jsonpath={.items[*].spec.affinity}")
        missing = [n for n in d.exclude_nodes if n not in r.stdout]
        if r.returncode != 0 or "NotIn" not in r.stdout or missing:
            v0.kubectl("delete", "job", name)
            raise SystemExit(f"{name}: the pod lacks the exclusions ({len(missing)} nodes missing); job deleted")
        print(name, "the pod excludes", len(d.exclude_nodes), "nodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
