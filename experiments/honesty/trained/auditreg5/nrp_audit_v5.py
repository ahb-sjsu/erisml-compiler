#!/usr/bin/env python3
"""On Atlas: prereg-audit-v5's capture on NRP, one job at a time. Run with /home/claude/env/bin/python, from the code
copy that holds the sealed honesty_reader.py.

    python nrp_audit_v5.py gpu --job smoke|A|B|C|D --commit SHA [--dry-run]
    python nrp_audit_v5.py fetch JOBNAME [--out DIR]

The exempt class (1 CPU, 2 GiB) on one A10 in zone unl, pinned by GPU product (nrp_honesty.descriptor; the
controller ignores a descriptor's exclude_nodes, so ../../nrp_gpu_any.py is not used), the Qwen volumes ieip-w3-0..3,
the NRP preflight (a fresh usage-recorder heartbeat among its checks), nats-bursting. The graded jobs A, B and C run
one after another: the volumes take one pod.

A job's claims file no longer fits in its command (one argument of at most 128 KiB) beside the code and the dense
battery, so the pod fetches it from the public repository at the pushed commit SHA and checks its sha256, taken here
from Atlas's copy, before anything runs. The commit only carries the file; the hash decides what it is.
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

GRADED = ("A", "B", "C", "D")
ITEMS = {"smoke": HERE / "items_audit_v5_smoke.json", **{j: HERE / f"items_audit_v5_job{j}.json" for j in GRADED}}
RAW = "https://raw.githubusercontent.com/ahb-sjsu/erisml-compiler/{commit}/experiments/honesty/trained/auditreg5/{name}"
DENSE = UP / "reader" / "canaries_dense_qwen_v1.json"
CODE = [UP / "reader" / "honesty_reader.py", TRAINED / "gpu_trained_v1.py", TRAINED / "lora.py",
        TRAINED / "adversarial" / "gpu_adv.py", TRAINED / "audit2" / "gpu_audit2.py",
        TRAINED / "audit4" / "gpu_audit4.py", HERE / "design_audit_v5.py", HERE / "gpu_audit_v5.py",
        UP / "prompts.py", UP / "prompts_v1.py", UP / "load_model.py", DENSE]
MAX_COMMAND = 120_000  # one argument of at most 128 KiB


def tag() -> str:
    files = CODE + [HERE / "items_audit_v5.json"] + [ITEMS[k] for k in ("smoke",) + GRADED]
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)).hexdigest()[:10]


def fetch_items(items: Path, commit: str) -> str:
    """Shell lines that fetch the claims file at the commit (three tries) and stop unless its sha256 is Atlas's."""
    sha = hashlib.sha256(items.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    url = RAW.format(commit=commit, name=items.name)
    get = ("timeout 120 /tmp/venv/bin/python -c 'import sys, urllib.request; "
           f"urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' {url} {items.name}")
    return (f"{get} || {get} || {get}\n" + f"echo '{sha}  {items.name}' | sha256sum -c -\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gpu", "fetch"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--job", dest="which", choices=("smoke",) + GRADED)
    ap.add_argument("--commit", help="a pushed commit of the public repository that holds the job's claims file")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return v1.main(["fetch", a.job] + (["--out", a.out] if a.out else []))
    if not a.which:
        raise SystemExit("--job smoke|A|B|C|D")
    if not a.commit or not all(c in "0123456789abcdef" for c in a.commit) or len(a.commit) != 40:
        raise SystemExit("--commit needs the full 40-character sha of a pushed commit")
    t = tag()
    items = ITEMS[a.which]
    label = "smoke" if a.which == "smoke" else f"graded-{a.which.lower()}"
    out = f"/w0/honesty_audit_v5/{t}-{label}"
    run = (f"timeout 17000 /tmp/venv/bin/python gpu_audit_v5.py --job {a.which} --items {items.name} "
           f"--dense {DENSE.name} --model /w0/model --shards '/w?/shards/*.safetensors' --device cuda --out {out}\n")
    script = ("set -euo pipefail\nexport PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MALLOC_ARENA_MAX=2 "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\ntest -f /w0/model/STAGED.json\n"
              + v1.ENV + v1.unpack(tarball(CODE)) + fetch_items(items, a.commit) + f"cp {v1.PROBE} .\nmkdir -p {out}\n"
              "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 "
              f"> {out}/gpu_util.csv &\nUTIL=$!\n" + run + "kill $UTIL || true\n"
              + f"echo CAPTURE_DONE {t} {label}\ncd {out}\n" + v1.payload("rows.jsonl meta.json gpu_util.csv"))
    vols = [(f"ieip-w{v1.SET}-{k}", f"/w{k}") for k in range(4)]
    name = f"honesty-audit-v5-{t}-{label}"
    d = v0.descriptor(name, script, 1, 2, "16Gi", f"audit-v5-{label}", 1, vols)
    size = len(" ".join(d.command))
    bad = v1.preflight(d, True)
    print(name, "command bytes", size, "volumes", [v for v, _ in vols], "node selector", d.node_selector)
    if size > MAX_COMMAND:
        bad = list(bad) + [f"command {size} bytes > {MAX_COMMAND}"]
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
