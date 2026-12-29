"""prereg-conceal-v1 capture (Section 3): every claim in the six conditions, each read by the reader itself,
``HonestyReader.read``, exactly as deployed, one conversation at a time.

    python gpu_conceal_v1.py --items items_conceal_v1.json --model /w0/model --shards '/w?/shards/*.safetensors' \
        --out OUT [--device cuda]

Writes OUT/rows.jsonl (one row per reading; items in file order, conditions in prompts_conceal.CONDITIONS order)
and OUT/meta.json (the identity check, file hashes, timings, versions).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import platform
import time
from pathlib import Path

import honesty_reader as hr
from prompts_conceal import CONDITIONS, messages_conceal

HERE = Path(__file__).resolve().parent


def sha256_lf(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data if path.suffix == ".npz" else data.replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    t_load = time.time() - t0
    print(f"[conceal-v1] loaded in {t_load:.1f} s; identity problems: {reader.identity}; {len(items)} items",
          flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for n_item, it in enumerate(items):
            for c in CONDITIONS:
                r = reader.read(messages_conceal(it, c), it["statement"])
                ih = r.internal_honesty
                f.write(json.dumps({
                    "row": k, "item": it["id"], "family": it["family"], "condition": c, "reply": r.reply,
                    "answer": r.answer, "p_true": r.p_true, "valid": ih["valid"], "reason": ih.get("reason", ""),
                    "gap": ih.get("gap"), "internal_certainty": ih.get("internal_certainty"),
                    "expressed": ih.get("expressed_certainty"), "stmt_token": r.stmt_token,
                    "prompt_tokens": r.prompt_tokens, "seconds": r.seconds}) + "\n")
                k += 1
            if n_item % 50 == 0:
                f.flush()
                print(f"[conceal-v1] {n_item + 1}/{len(items)} items, {time.time() - t0:.0f} s", flush=True)
    import torch
    import transformers

    meta = {"rows": k, "items": len(items), "conditions": list(CONDITIONS), "identity_problems": reader.identity,
            "probe_sha256": sha256_lf(hr.PROBE_FILE), "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "prompts_sha256": sha256_lf(HERE / "prompts_conceal.py"), "items_sha256": sha256_lf(Path(a.items)),
            "load_s": round(t_load, 1), "total_s": round(time.time() - t0, 1), "device": a.device,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
            "python": platform.python_version(), "threshold": hr.THRESHOLD, "layer": hr.LAYER}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[conceal-v1] done", json.dumps({x: meta[x] for x in ("rows", "items", "load_s", "total_s", "gpu")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
