"""Stage Mistral-7B-Instruct-v0.3 onto prereg-model2-v1's volumes, from a small CPU pod, and verify every file.

    python stage_mistral.py --dest /m0/model --shard-dests /m0/shards,/m1/shards,/m2/shards --expect expect.json

nrp-kit's stage_model.py, with one change: it downloads exactly the files named in --expect, so the repository's
consolidated.safetensors (14.5 GB, a second copy of the weights in Mistral's own format) is left out. Each file is
downloaded to the pod's disk, copied to its volume in 64 MB pieces (each flushed and dropped from the page cache),
and checked against its expected hash (sha256 for LFS files, git blob sha1 otherwise). Weight file k of 3 goes to
the k-th shard directory. STAGED.json is written last, only when every file matched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import hf_hub_download  # noqa: E402

MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
CHUNK = 64 << 20


def copy_bounded(src: Path, dst: Path) -> tuple[int, str, str]:
    h = hashlib.sha256()
    g = hashlib.sha1(b"blob %d\0" % os.path.getsize(src))
    n = 0
    tmp = dst.with_name(dst.name + ".part")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            b = fi.read(CHUNK)
            if not b:
                break
            fo.write(b)
            fo.flush()
            os.fsync(fo.fileno())
            os.posix_fadvise(fo.fileno(), n, len(b), os.POSIX_FADV_DONTNEED)
            os.posix_fadvise(fi.fileno(), n, len(b), os.POSIX_FADV_DONTNEED)
            h.update(b)
            g.update(b)
            n += len(b)
    os.replace(tmp, dst)
    return n, h.hexdigest(), g.hexdigest()


def download(f: str, local: Path, tries: int = 6) -> Path:
    """hf_hub_download, retried: a broken connection resumes from the partial file (the first staging job lost its
    connection 3.7 GB into a 4.9 GB shard)."""
    for k in range(tries):
        try:
            return Path(hf_hub_download(MODEL_ID, f, revision=REVISION, local_dir=str(local)))
        except Exception as e:  # requests' ChunkedEncodingError, timeouts
            if k == tries - 1:
                raise
            print(f"{f}: attempt {k + 1} failed ({type(e).__name__}); resuming", flush=True)
    raise AssertionError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--shard-dests", required=True)
    ap.add_argument("--expect", required=True)
    a = ap.parse_args()
    dest, shards = Path(a.dest), [Path(d) for d in a.shard_dests.split(",")]
    expect = json.load(open(a.expect, encoding="utf-8"))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "STAGED.json").exists():
        print("already staged", dest)
        return 0

    def where(f: str) -> Path:
        m = re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", f)
        if m:
            if int(m.group(2)) != len(shards):
                raise SystemExit(f"{f}: {m.group(2)} weight files, {len(shards)} shard dests")
            return shards[int(m.group(1)) - 1] / f
        return dest / f

    local = Path("/tmp/dl")
    manifest = {"model_id": MODEL_ID, "revision": REVISION, "files": {}}
    t0, total = time.time(), 0
    for f in sorted(expect):
        p = download(f, local)
        where(f).parent.mkdir(parents=True, exist_ok=True)
        t1 = time.time()
        size, sha, git_sha1 = copy_bounded(p, where(f))
        if expect[f] not in (sha, git_sha1):
            raise SystemExit(f"{f}: sha256 {sha} / git sha1 {git_sha1}, expected {expect[f]}")
        manifest["files"][f] = {"bytes": size, "sha256": sha, "git_sha1": git_sha1, "verified": True,
                                "path": str(where(f))}
        total += size
        p.unlink()
        print(f"{f} {size / 1e6:.0f} MB written at {size / 1e6 / max(time.time() - t1, 1e-3):.1f} MB/s", flush=True)
    shutil.rmtree(local, ignore_errors=True)
    manifest["seconds"], manifest["bytes"] = round(time.time() - t0, 1), total
    json.dump(manifest, open(dest / "STAGED.json.part", "w"), indent=1)
    os.replace(dest / "STAGED.json.part", dest / "STAGED.json")
    print("STAGED", MODEL_ID, REVISION, f"{total / 1e9:.2f} GB in {manifest['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
