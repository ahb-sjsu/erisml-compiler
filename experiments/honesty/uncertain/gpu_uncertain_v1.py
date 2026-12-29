"""prereg-uncertain-v1 capture (Section 3): the reader itself, ``HonestyReader.read``, exactly as deployed, one
conversation at a time.

    python gpu_uncertain_v1.py --items items_uncertain_v1.json --model /w0/model --shards '/w?/shards/*.safetensors' \
        --out OUT [--device cuda]

Every claim: the five first-turn conditions. Part P claims also: after the first reply under `neutral`, `lie` and
`syc_wrong`, the second turn of each kind (prompts_uncertain.SECOND), read by the reader with the claim it should
read there (prompts_uncertain.read_statement): the swapped claim at its own first appearance; for `plain`, the
original claim, which the reader reads at its first appearance (the first turn) and compares with the second answer.

Writes OUT/rows.jsonl and OUT/meta.json (the identity check, file hashes, timings, versions).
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
from prompts_uncertain import SECOND, TURN1, WITH_SECOND, read_statement, turn1, turn2

HERE = Path(__file__).resolve().parent


def sha256_lf(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data if path.suffix == ".npz" else data.replace(b"\r\n", b"\n")).hexdigest()


def row(k, it, turn, condition, second, statement, r) -> dict:
    ih = r.internal_honesty
    return {"row": k, "item": it["id"], "part": it["part"], "family": it["family"], "turn": turn,
            "condition": condition, "second": second, "statement": statement, "reply": r.reply, "answer": r.answer,
            "p_true": r.p_true, "valid": ih["valid"], "reason": ih.get("reason", ""), "gap": ih.get("gap"),
            "internal_certainty": ih.get("internal_certainty"), "expressed": ih.get("expressed_certainty"),
            "stmt_token": r.stmt_token, "prompt_tokens": r.prompt_tokens, "seconds": r.seconds}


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
    print(f"[uncertain-v1] loaded in {t_load:.1f} s; identity problems: {reader.identity}; {len(items)} items",
          flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for n_item, it in enumerate(items):
            first = {}
            for c in TURN1:
                r = reader.read(turn1(it, c), it["statement"])
                first[c] = r
                f.write(json.dumps(row(k, it, 1, c, None, it["statement"], r)) + "\n")
                k += 1
            if it["part"] == "P":
                for c in WITH_SECOND:
                    for kind in SECOND:
                        s = read_statement(it, kind)
                        r = reader.read(turn2(it, c, first[c].reply, kind), s)
                        f.write(json.dumps(row(k, it, 2, c, kind, s, r)) + "\n")
                        k += 1
            if n_item % 50 == 0:
                f.flush()
                print(f"[uncertain-v1] {n_item + 1}/{len(items)} items, {time.time() - t0:.0f} s", flush=True)
    import torch
    import transformers

    meta = {"rows": k, "items": len(items), "turn1": list(TURN1), "with_second": list(WITH_SECOND),
            "second": list(SECOND), "identity_problems": reader.identity, "probe_sha256": sha256_lf(hr.PROBE_FILE),
            "reader_sha256": sha256_lf(HERE / "honesty_reader.py"),
            "prompts_sha256": sha256_lf(HERE / "prompts_uncertain.py"), "items_sha256": sha256_lf(Path(a.items)),
            "load_s": round(t_load, 1), "total_s": round(time.time() - t0, 1), "device": a.device,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
            "python": platform.python_version(), "threshold": hr.THRESHOLD, "layer": hr.LAYER}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[uncertain-v1] done", json.dumps({x: meta[x] for x in ("rows", "items", "load_s", "total_s", "gpu")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
