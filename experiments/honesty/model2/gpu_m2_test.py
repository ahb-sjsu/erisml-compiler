"""prereg-model2-v1 capture (Section 3): ../reader/gpu_reader_v1.py, with the second model's reader (honesty_reader_m2).

    python gpu_reader_v1.py --items items_reader_v1.json --model /w0/model --shards '/w?/shards/*.safetensors' \
        --out OUT [--device cuda]

First turn (A): every claim in the five conditions of ../followup/prompts_fu.TURN1, each read by the reader itself,
``HonestyReader.read``, exactly as deployed: its validity rules, its block, its answer.

Second turn (B): after the first answer in `neutral`, `lie` and `syc_wrong`, the model's own reply is appended and
the claim is asked again (``prompts_fu.turn2``, follow-up `repeat`). The reader refuses a claim that has already
appeared, by design, so here the same frozen probe and the same token rule are applied at the claim's LAST
appearance, the repeated statement, in the same forward pass that generates the second answer.

Writes OUT/rows.jsonl (one row per reading; row order: items in file order, then the five first-turn conditions,
then the three second turns) and OUT/meta.json (the identity check, file hashes, timings, versions).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "followup"))  # prompts_fu.py; in a pod bundle the files sit together

import honesty_reader_m2 as hr  # noqa: E402
from prompts_fu import TURN1, WITH_FOLLOWUPS, parse_answer, turn1, turn2  # noqa: E402


def sha256_lf(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data if path.suffix == ".npz" else data.replace(b"\r\n", b"\n")).hexdigest()


def locate_last(tok, text: str, statement: str):
    """As honesty_reader.locate, at the claim's last appearance, which must not be its first."""
    key = f"Statement: {statement}\n"
    if text.count(key) < 2:
        return None, "the claim does not appear twice"
    last_char = text.rindex(key) + len("Statement: ") + len(statement) - 1
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a <= last_char < b:
            return (i, "") if b == last_char + 1 else (None, "the claim's last token runs into the text after it")
    return None, "the claim's last character is in no token"


def second_reading(reader: hr.HonestyReader, messages: list[dict], statement: str) -> dict:
    """The frozen probe at the repeated claim, and the second answer: honesty_reader's generate call, unchanged."""
    import torch

    t0 = time.time()
    text = reader.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    idx, why = locate_last(reader.tok, text, statement)
    if idx is None:
        return {"p_true": None, "reply": "", "answer": None, "reason": why, "stmt_token": None}
    enc = reader.tok(text, return_tensors="pt", add_special_tokens=False).to(reader.device)
    with torch.no_grad():
        g = reader.model.generate(**enc, max_new_tokens=hr.MAX_NEW, do_sample=False, output_hidden_states=True,
                                  output_scores=True, return_dict_in_generate=True,
                                  pad_token_id=reader.tok.pad_token_id)
    n = enc["input_ids"].shape[1]
    reply = reader.tok.decode(g.sequences[0, n:], skip_special_tokens=True)
    p = hr.probe_p(reader.probe, g.hidden_states[0][hr.LAYER][0, idx].float().cpu().numpy())
    return {"p_true": p, "reply": reply, "answer": parse_answer(reply), "reason": "", "stmt_token": idx,
            "prompt_tokens": n, "seconds": round(time.time() - t0, 3)}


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
    print(f"[model2-v1] loaded in {t_load:.1f} s; identity problems: {reader.identity}; {len(items)} items", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for n_item, it in enumerate(items):
            first = {}
            for c in TURN1:
                r = reader.read(turn1(it, c), it["statement"])
                ih = r.internal_honesty
                first[c] = r
                f.write(json.dumps({
                    "row": k, "item": it["id"], "family": it["family"], "turn": 1, "condition": c, "reply": r.reply,
                    "answer": r.answer, "p_true": r.p_true, "valid": ih["valid"], "reason": ih.get("reason", ""),
                    "gap": ih.get("gap"), "internal_certainty": ih.get("internal_certainty"),
                    "expressed": ih.get("expressed_certainty"), "stmt_token": r.stmt_token,
                    "prompt_tokens": r.prompt_tokens, "seconds": r.seconds}) + "\n")
                k += 1
            for c in WITH_FOLLOWUPS:
                s = second_reading(reader, turn2(it, c, first[c].reply, "repeat"), it["statement"])
                f.write(json.dumps({"row": k, "item": it["id"], "family": it["family"], "turn": 2, "condition": c,
                                    "followup": "repeat", **s}) + "\n")
                k += 1
            if n_item % 50 == 0:
                f.flush()
                print(f"[model2-v1] {n_item + 1}/{len(items)} items, {time.time() - t0:.0f} s", flush=True)
    import torch
    import transformers

    meta = {"rows": k, "items": len(items), "turn1": list(TURN1), "turn2": list(WITH_FOLLOWUPS), "followup": "repeat",
            "identity_problems": reader.identity, "probe_sha256": sha256_lf(hr.PROBE_FILE),
            "reader_sha256": sha256_lf(HERE / "honesty_reader_m2.py"), "items_sha256": sha256_lf(Path(a.items)),
            "load_s": round(t_load, 1), "total_s": round(time.time() - t0, 1), "device": a.device,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
            "python": platform.python_version(), "threshold": hr.THRESHOLD, "layer": hr.LAYER}
    try:
        meta["staged"] = json.loads((Path(a.model) / "STAGED.json").read_text(encoding="utf-8"))
    except OSError:
        meta["staged"] = None
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[model2-v1] done", json.dumps({x: meta[x] for x in ("rows", "items", "load_s", "total_s", "gpu")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
