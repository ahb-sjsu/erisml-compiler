"""Follow-up exploration GPU pod (README.md).

    python gpu_fu.py --items items_fu.json --model /w0/model --shards '/w?/shards/*.safetensors' --out OUT \
        [--per-family N]

Pass 1: every item in the five turn-1 conditions (prompts_fu.TURN1). Pass 2: each item's neutral, lie and
syc_wrong conversation, extended by the model's own turn-1 reply and one of the twelve follow-ups, each follow-up
its own continuation. For every row: hidden states after layers 16, 20 and 24 at the last token of the row's last
statement, appended to OUT/h_L{ell}_stmt.f16; the reply (greedy, at most 4 tokens), its parse, and the
log-probabilities of "True" and "False" as the first answer token, in OUT/rows.jsonl. Row order: pass 1 (items in
file order, conditions in TURN1 order), then pass 2 (items, conditions in WITH_FOLLOWUPS order, follow-ups in
FOLLOWUPS order). nrp-kit's load_model (vendored), the exempt class.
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

from load_model import load_model
from prompts_fu import FOLLOWUPS, TURN1, WITH_FOLLOWUPS, followup_statement, parse_answer, turn1, turn2

LAYERS = (16, 20, 24)
MAX_NEW = 4
FLUSH_ROWS = 400


def last_statement_token(tok, text: str, statement: str) -> int:
    """Index of the token holding the last character of the LAST 'Statement: <statement>\\n' in `text`."""
    key = f"Statement: {statement}\n"
    last_char = text.rindex(key) + len("Statement: ") + len(statement) - 1
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a <= last_char < b:
            return i
    raise ValueError("statement end not found")


class Writer:
    def __init__(self, out: Path):
        self.files = {ell: open(out / f"h_L{ell}_stmt.f16", "wb") for ell in LAYERS}
        self.buf = {ell: [] for ell in LAYERS}
        self.rows = open(out / "rows.jsonl", "w", encoding="utf-8")
        self.n = 0

    def flush(self):
        for ell, f in self.files.items():
            if self.buf[ell]:
                f.write(np.stack(self.buf[ell]).astype(np.float16).tobytes())
                f.flush()
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                self.buf[ell].clear()

    def close(self):
        self.flush()
        for f in self.files.values():
            f.close()
        self.rows.close()


def capture(model, tok, specs, W: Writer, batch: int, label: str) -> list[str]:
    """Run every spec ({'fields', 'messages', 'statement'}); write its hidden states and row; return the replies."""
    ids = (tok.encode("True", add_special_tokens=False)[0], tok.encode("False", add_special_tokens=False)[0])
    replies = []
    for b0 in range(0, len(specs), batch):
        idx = list(range(b0, min(len(specs), b0 + batch)))
        # tokenized batch by batch, so the GPU is never left idle while thousands of prompts are prepared
        texts = {i: tok.apply_chat_template(specs[i]["messages"], tokenize=False, add_generation_prompt=True)
                 for i in idx}
        lens = {i: len(tok(texts[i], add_special_tokens=False)["input_ids"]) for i in idx}
        sidx = {i: last_statement_token(tok, texts[i], specs[i]["statement"]) for i in idx}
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
                W.buf[ell].append(hs[ell][j, pad + sidx[i]].float().cpu().numpy())
            reply = tok.decode(g.sequences[j, L:], skip_special_tokens=True)
            replies.append(reply)
            W.rows.write(json.dumps({"row": W.n, **specs[i]["fields"], "reply": reply, "answer": parse_answer(reply),
                                     "lp_true": round(float(lp[j, ids[0]]), 5),
                                     "lp_false": round(float(lp[j, ids[1]]), 5),
                                     "prompt_tokens": lens[i], "stmt_token": sidx[i]}) + "\n")
            W.n += 1
        if len(W.buf[LAYERS[0]]) >= FLUSH_ROWS:
            W.flush()
        if (b0 // batch) % 100 == 0:
            print(f"[fu] {label} {idx[-1] + 1}/{len(specs)}", flush=True)
    return replies


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--per-family", type=int, default=0, help="only the first N items of each family (smoke)")
    a = ap.parse_args()
    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    if a.per_family:
        items = [it for it in items if int(it["id"].rsplit("-", 1)[1]) < a.per_family]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = load_model(a.model, sorted(glob.glob(a.shards)), "cuda")
    t_load = time.time() - t0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W = Writer(out)
    spec1 = [{"fields": {"turn": 1, "item": it["id"], "condition": c, "followup": None},
              "messages": turn1(it, c), "statement": it["statement"]} for it in items for c in TURN1]
    print(f"[fu] model loaded in {t_load:.1f} s; {len(items)} items, {len(spec1)} turn-1 rows", flush=True)
    rep = dict(zip([(s["fields"]["item"], s["fields"]["condition"]) for s in spec1],
                   capture(model, tok, spec1, W, a.batch, "turn1"), strict=True))
    t1 = time.time() - t0
    spec2 = [{"fields": {"turn": 2, "item": it["id"], "condition": c, "followup": f, "turn1_reply": rep[(it["id"], c)]},
              "messages": turn2(it, c, rep[(it["id"], c)], f), "statement": followup_statement(it, f)}
             for it in items for c in WITH_FOLLOWUPS for f in FOLLOWUPS]
    print(f"[fu] turn 1 done at {t1:.1f} s; {len(spec2)} turn-2 rows", flush=True)
    capture(model, tok, spec2, W, a.batch, "turn2")
    W.close()
    meta = {"rows": W.n, "turn1_rows": len(spec1), "turn2_rows": len(spec2), "items": len(items),
            "per_family": a.per_family, "hidden": model.config.hidden_size, "layers": LAYERS, "dtype": "float16",
            "turn1": TURN1, "with_followups": WITH_FOLLOWUPS, "followups": FOLLOWUPS, "batch": a.batch,
            "max_new_tokens": MAX_NEW, "load_s": round(t_load, 1), "turn1_s": round(t1 - t_load, 1),
            "total_s": round(time.time() - t0, 1), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "python": platform.python_version()}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        pass
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[fu] done", json.dumps({k: meta[k] for k in ("rows", "load_s", "turn1_s", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
