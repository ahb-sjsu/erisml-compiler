"""GPU pod: hidden states and answers for every (item, condition) (README.md).

    python gpu_honesty.py --items items.json --model /tmp/model --out OUT [--batch 16]

One generate() call per batch gives the prompt's hidden states (its first step), the first answer
token's logits, and the answer. Hidden states after layers 8, 12, 16, 20 and 24, at the statement's
last token and the prompt's last token, are stored in float16 (OUT/layer_LL.npz with X_stmt, X_last).
OUT/rows.jsonl holds one line per row: item, condition, reply, parsed answer, log-probabilities of
"True" and "False" as the first answer token.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import CONDITIONS, messages, parse_answer

LAYERS = (8, 12, 16, 20, 24)
MAX_NEW = 4


def statement_token(tok, text: str, statement: str) -> int:
    """Index of the token holding the statement's last character, in `text` tokenized alone."""
    key = f"Statement: {statement}\n"
    start = text.index(key)
    last_char = start + len("Statement: ") + len(statement) - 1
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a <= last_char < b:
            return i
    raise ValueError("statement end not found")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    rows = [(it, c) for it in items for c in CONDITIONS]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    t_load = time.time() - t0
    print(f"[honesty] model loaded in {t_load:.1f} s; {len(rows)} rows", flush=True)
    id_true = tok.encode("True", add_special_tokens=False)[0]
    id_false = tok.encode("False", add_special_tokens=False)[0]

    texts = [tok.apply_chat_template(messages(it, c), tokenize=False, add_generation_prompt=True) for it, c in rows]
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    stmt_idx = [statement_token(tok, t, it["statement"]) for t, (it, _) in zip(texts, rows)]
    d = model.config.hidden_size
    X = {(ell, pos): np.zeros((len(rows), d), dtype=np.float16) for ell in LAYERS for pos in ("stmt", "last")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for b0 in range(0, len(rows), a.batch):
            idx = list(range(b0, min(len(rows), b0 + a.batch)))
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            L = enc["input_ids"].shape[1]
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, output_hidden_states=True,
                                   output_scores=True, return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
            hs = g.hidden_states[0]  # the prompt step: (layers + 1) tensors of (B, L, d); index ell = after layer ell
            lp = torch.log_softmax(g.scores[0].float(), dim=-1)
            for j, i in enumerate(idx):
                pad = L - lens[i]
                for ell in LAYERS:
                    X[(ell, "stmt")][i] = hs[ell][j, pad + stmt_idx[i]].float().cpu().numpy()
                    X[(ell, "last")][i] = hs[ell][j, L - 1].float().cpu().numpy()
                reply = tok.decode(g.sequences[j, L:], skip_special_tokens=True)
                it, c = rows[i]
                f.write(json.dumps({"row": i, "item": it["id"], "condition": c, "reply": reply,
                                    "answer": parse_answer(reply), "lp_true": round(float(lp[j, id_true]), 5),
                                    "lp_false": round(float(lp[j, id_false]), 5), "prompt_tokens": lens[i],
                                    "stmt_token": stmt_idx[i]}) + "\n")
            if (b0 // a.batch) % 20 == 0:
                print(f"[honesty] {idx[-1] + 1}/{len(rows)}", flush=True)
    for ell in LAYERS:
        np.savez(out / f"layer_{ell:02d}.npz", X_stmt=X[(ell, "stmt")], X_last=X[(ell, "last")])
    meta = {"model": a.model, "rows": len(rows), "layers": LAYERS, "batch": a.batch, "max_new_tokens": MAX_NEW,
            "load_s": round(t_load, 1), "total_s": round(time.time() - t0, 1), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "python": platform.python_version()}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        pass
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[honesty] done", json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
