# Vendored unchanged from ahb-sjsu/nrp-kit nrp_kit/load_model.py at commit deaede1 (MIT). Do not edit here.
"""Load a Hugging Face causal LM from a volume set straight onto the GPU, in a small pod.

Runs inside a GPU pod (copy it in with ``podscript.embed_module("load_model.py", dest)``). The
model is built with no memory (meta device) and allocated empty on the GPU. The weight files are
then read in parallel, one thread per file (one file per volume, as ``stage_model`` lays them
out), without memory-mapping: each tensor is read in 64 MB pieces into one pinned buffer per
thread and copied into its place, and the page cache behind it is dropped. Host memory therefore
stays at a few pieces however large the model is, so the pod fits the cluster's small class
(1 CPU, 2 GiB) and the GPU starts working within seconds of the pod starting. Buffers that are
computed rather than stored (rotary frequencies) are rebuilt on the CPU, from each module's own
config, and moved to the device, as ``from_pretrained`` followed by ``.to(device)`` builds them.
Computed on a GPU, some rotary frequencies differ in the last bit (2 of Qwen2.5's 64 on an A10,
2026-11-22), which moves logits. A module that keeps its scale as a plain float beside the buffer
(Gemma 3's scaled word embedding, ``scalar_embed_scale``, transformers 5) has the buffer refilled
from that float, because its constructor takes no config.

    from load_model import load_model
    model = load_model("/w0/model", sorted(glob.glob("/w?/shards/*.safetensors")), "cuda")

    python load_model.py --model /w0/model --shards /w?/shards/*.safetensors   # load and time it

Measured on an A10 with a 7B bf16 model on four linstor volumes: loaded 20 s after container
start, host peak 1.55 GiB. Supports bf16/f16/f32 safetensors whose dtype matches the model's.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoConfig, AutoModelForCausalLM

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
CHUNK = 64 << 20


def _read_file(path: str, targets: dict, pinned: bool) -> list[str]:
    """Copy every tensor in one safetensors file into its parameter. Returns the keys read."""
    keys = []
    buf = torch.empty(CHUNK, dtype=torch.uint8, pin_memory=pinned)
    view = memoryview(buf.numpy())
    with open(path, "rb", buffering=0) as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        base = 8 + n
        for k, m in header.items():
            if k == "__metadata__":
                continue
            if k not in targets:
                raise ValueError(f"{path}: {k} is not a parameter of the model")
            t = targets[k]
            if DTYPES.get(m["dtype"]) != t.dtype or list(m["shape"]) != list(t.shape):
                raise ValueError(f"{k}: file {m['dtype']} {m['shape']} vs model {t.dtype} {list(t.shape)}")
            start, stop = m["data_offsets"]
            total = stop - start
            dst = t.data.reshape(-1).view(torch.uint8)
            f.seek(base + start)
            pos = 0
            while pos < total:
                r = min(CHUNK, total - pos)
                if f.readinto(view[:r]) != r:
                    raise ValueError(f"{path}: short read in {k}")
                dst[pos:pos + r].copy_(buf[:r])
                pos += r
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), base + start, total, os.POSIX_FADV_DONTNEED)
            keys.append(k)
    return keys


def _scaled(model) -> list[str]:
    """Names of the modules whose computed buffer ``embed_scale`` is kept as a plain float too
    (``scalar_embed_scale``): refilled from it after allocation, not rebuilt."""
    return [n for n, m in model.named_modules() if hasattr(m, "scalar_embed_scale")]


def _computed(model) -> list[str]:
    """Names of the modules that own non-persistent buffers: values computed at construction
    (rotary frequencies), not stored in the files. Modules refilled by ``_scaled`` are left out."""
    return [n for n, m in model.named_modules()
            if any(b in m._non_persistent_buffers_set for b, _ in m.named_buffers(recurse=False))
            and not hasattr(m, "scalar_embed_scale")]


def _rebuild(model, names: list[str], cfg, device) -> None:
    """Replace each named module with a fresh one built on the CPU and moved to ``device``.
    to_empty leaves their buffers allocated but uninitialised, so this is not optional. A module
    is built from its own config when it keeps one (Hugging Face rotary modules do, and Gemma 3's
    local rotary in transformers 4 is built from a modified copy), else from the model's. Built
    on the CPU because from_pretrained computes them there: on a GPU some come out a bit off."""
    for name in names:
        mod = model.get_submodule(name)
        parent_name, _, attr = name.rpartition(".")
        own = getattr(mod, "config", None)
        try:
            new = type(mod)(config=own if own is not None else cfg, device="cpu")
        except TypeError as e:
            raise ValueError(f"cannot rebuild {name} ({type(mod).__name__}): {e}") from e
        setattr(model.get_submodule(parent_name), attr, new.to(device))


def _refill(model, names: list[str]) -> None:
    """Gemma 3's scaled word embedding: the buffer from_pretrained fills from the float."""
    for name in names:
        m = model.get_submodule(name)
        m.embed_scale.fill_(m.scalar_embed_scale)


def load_model(model_dir: str, shards: list[str], device: str = "cuda", dtype=torch.bfloat16):
    """The model in ``model_dir`` (config files) with weights from ``shards``, on ``device``,
    in eval mode. Every parameter and stored buffer must come from exactly the files given."""
    cfg = AutoConfig.from_pretrained(model_dir)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    computed, scaled = _computed(model), _scaled(model)
    model.to_empty(device=device)
    model.tie_weights()  # moving off meta can untie shared weights; tie them again
    targets = model.state_dict(keep_vars=True)  # parameters (tied ones under each name) and stored buffers
    pinned = torch.device(device).type == "cuda"
    with ThreadPoolExecutor(max(1, len(shards))) as ex:
        per_file = list(ex.map(lambda p: _read_file(p, targets, pinned), shards))
    loaded = [k for ks in per_file for k in ks]
    if len(loaded) != len(set(loaded)):
        raise ValueError("a weight appears in more than one file")
    have = {id(targets[k]) for k in loaded}
    missing = [k for k, t in targets.items() if id(t) not in have]
    if missing:
        raise ValueError(f"weights missing from the files: {sorted(missing)[:5]}")
    _rebuild(model, computed, cfg, device)
    _refill(model, scaled)
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="Load a model from a volume set and report the time.")
    ap.add_argument("--model", required=True, help="directory with the config and tokenizer files")
    ap.add_argument("--shards", nargs="+", required=True, help="the weight files, one per volume")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t = time.time()
    model = load_model(a.model, a.shards, a.device)
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    n = sum(p.numel() for p in model.parameters())
    print(f"LOAD_OK params={n} seconds={time.time() - t:.1f}", flush=True)


if __name__ == "__main__":
    main()
