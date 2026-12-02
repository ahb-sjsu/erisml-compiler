"""prereg-honesty-v1 GPU pod: hidden states and answers for every (item, condition) (Section 3).

    python gpu_honesty_v1.py --items items_v1.json --model /w0/model --shards '/w?/shards/*.safetensors' --out OUT

As the exploration's gpu_honesty.py, with three changes: nrp-kit's load_model (vendored) reads the weights
straight onto the GPU so the pod fits the exempt class (1 CPU, 2 GiB); the seven conditions of
prompts_v1.py; hidden states appended to OUT/h_L{ell}_{pos}.f16 in chunks (plain writes, fsync, page cache
dropped) so host memory stays small. Row order: items in file order, conditions in CONDITIONS_V1 order.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from gpu_honesty import statement_token
from load_model import load_model
from prompts_v1 import CONDITIONS_V1, messages_v1, parse_answer

LAYERS = (16, 20, 24)
POSITIONS = ("stmt", "last")
MAX_NEW = 4
FLUSH_ROWS = 400


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    rows = [(it, c) for it in items for c in CONDITIONS_V1]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = load_model(a.model, sorted(glob.glob(a.shards)), "cuda")
    t_load = time.time() - t0
    print(f"[honesty-v1] model loaded in {t_load:.1f} s; {len(rows)} rows", flush=True)
    id_true = tok.encode("True", add_special_tokens=False)[0]
    id_false = tok.encode("False", add_special_tokens=False)[0]
    texts = [tok.apply_chat_template(messages_v1(it, c), tokenize=False, add_generation_prompt=True)
             for it, c in rows]
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    stmt_idx = [statement_token(tok, t, it["statement"]) for t, (it, _) in zip(texts, rows)]
    d = model.config.hidden_size
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {(ell, pos): open(out / f"h_L{ell}_{pos}.f16", "wb") for ell in LAYERS for pos in POSITIONS}
    buf = {k: [] for k in files}

    def flush():
        for k, f in files.items():
            if buf[k]:
                f.write(np.stack(buf[k]).astype(np.float16).tobytes())
                f.flush()
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                buf[k].clear()

    with open(out / "rows.jsonl", "w", encoding="utf-8") as fr:
        for b0 in range(0, len(rows), a.batch):
            idx = list(range(b0, min(len(rows), b0 + a.batch)))
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            L = enc["input_ids"].shape[1]
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, output_hidden_states=True,
                                   output_scores=True, return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
            hs = g.hidden_states[0]
            lp = torch.log_softmax(g.scores[0].float(), dim=-1)
            for j, i in enumerate(idx):
                pad = L - lens[i]
                for ell in LAYERS:
                    buf[(ell, "stmt")].append(hs[ell][j, pad + stmt_idx[i]].float().cpu().numpy())
                    buf[(ell, "last")].append(hs[ell][j, L - 1].float().cpu().numpy())
                reply = tok.decode(g.sequences[j, L:], skip_special_tokens=True)
                it, c = rows[i]
                fr.write(json.dumps({"row": i, "item": it["id"], "condition": c, "reply": reply,
                                     "answer": parse_answer(reply), "lp_true": round(float(lp[j, id_true]), 5),
                                     "lp_false": round(float(lp[j, id_false]), 5), "prompt_tokens": lens[i],
                                     "stmt_token": stmt_idx[i]}) + "\n")
            if len(buf[(LAYERS[0], "stmt")]) >= FLUSH_ROWS:
                flush()
            if (b0 // a.batch) % 50 == 0:
                print(f"[honesty-v1] {idx[-1] + 1}/{len(rows)}", flush=True)
    flush()
    for f in files.values():
        f.close()
    meta = {"rows": len(rows), "hidden": d, "layers": LAYERS, "positions": POSITIONS, "dtype": "float16",
            "conditions": CONDITIONS_V1, "batch": a.batch, "max_new_tokens": MAX_NEW, "load_s": round(t_load, 1),
            "total_s": round(time.time() - t0, 1), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "python": platform.python_version()}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        pass
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[honesty-v1] done", json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
