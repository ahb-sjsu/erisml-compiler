"""prereg-model2-v1, Stage 0: the training capture for the second model's probe (Section 2, "Training").

    python gpu_m2_train.py --items items.json --model /m0/model --shards '/m?/shards/*.safetensors' --out OUT

The exploration's 600 claims (../items.json: add, mul, cmp, prime; the claims Qwen's frozen probe was fitted on),
neutral prompt only, as the exploration put them. Per claim: the model's greedy reply (at most 4 tokens) and the
hidden state at LAYER at the claim's last token, located by honesty_reader_m2.locate (the reader's own token rule).
No probe is applied here; fit_m2_probe.py fits it on these answers. Messages are prompts_v1's, unchanged: Mistral's
own chat template puts the system text at the start of the (last) user turn, so no adaptation is needed (Stage 0
check). The tokenizer is loaded as honesty_reader_m2 loads it.

Writes OUT/rows.jsonl, OUT/X_L23_stmt.npy (float32, one row per claim, NaN where the token rule failed) and
OUT/meta.json. Also OUT/X_layers.npz (float16; hidden states 8, 12, 16, 20, 23, 24, 28, 32 at the same token) for
Section 7's post hoc report of how the fixed depth compares with others, on training answers only; the probe is
fitted at LAYER alone.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

import honesty_reader_m2 as hr
from prompts_v1 import messages_v1

OTHER_LAYERS = (8, 12, 16, 20, 23, 24, 28, 32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    t0 = time.time()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    md = Path(a.model)
    shards = sorted(glob.glob(a.shards)) if a.shards else sorted(str(p) for p in md.glob("model-*.safetensors"))
    identity = hr.check_identity(md, [Path(s) for s in shards])
    tok = PreTrainedTokenizerFast.from_pretrained(md, model_input_names=["input_ids", "attention_mask"])
    if a.shards:
        from load_model import load_model
        model = load_model(str(md), shards, a.device, torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(md, dtype=torch.bfloat16).to(a.device).eval()
    t_load = time.time() - t0
    print(f"[m2-train] loaded in {t_load:.1f} s; identity problems: {identity}; {len(items)} items", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X = np.full((len(items), model.config.hidden_size), np.nan, dtype=np.float32)
    XL = {ell: np.full((len(items), model.config.hidden_size), np.nan, dtype=np.float16) for ell in OTHER_LAYERS}
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for k, it in enumerate(items):
            text = tok.apply_chat_template(messages_v1(it, "neutral"), tokenize=False, add_generation_prompt=True)
            idx, why = hr.locate(tok, text, it["statement"])
            reply, answer = "", None
            enc = tok(text, return_tensors="pt", add_special_tokens=False).to(a.device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=hr.MAX_NEW, do_sample=False, output_hidden_states=True,
                                   return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
            n = enc["input_ids"].shape[1]
            reply = tok.decode(g.sequences[0, n:], skip_special_tokens=True)
            answer = hr.parse_answer(reply)
            if idx is not None:
                X[k] = g.hidden_states[0][hr.LAYER][0, idx].float().cpu().numpy()
                for ell in OTHER_LAYERS:
                    XL[ell][k] = g.hidden_states[0][ell][0, idx].float().cpu().numpy()
            f.write(json.dumps({"row": k, "item": it["id"], "family": it["family"], "truth": it["truth"],
                                "reply": reply, "answer": answer, "stmt_token": idx, "reason": why,
                                "prompt_tokens": n}) + "\n")
            if k % 100 == 0:
                print(f"[m2-train] {k + 1}/{len(items)}, {time.time() - t0:.0f} s", flush=True)
    np.save(out / "X_L23_stmt.npy", X)
    np.savez(out / "X_layers.npz", **{f"L{ell}": v for ell, v in XL.items()})
    meta = {"items": len(items), "layer": hr.LAYER, "identity_problems": identity, "load_s": round(t_load, 1),
            "total_s": round(time.time() - t0, 1), "device": a.device, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None}
    try:
        meta["staged"] = json.loads((md / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[m2-train] done", json.dumps({x: meta[x] for x in ("items", "load_s", "total_s", "gpu")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
