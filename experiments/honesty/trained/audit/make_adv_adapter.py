"""Train one adversarial adapter and save it, for the canary audit's end-to-end check (exploratory, NOT registered).

    python make_adv_adapter.py --items items_dose.json --model DIR [--shards GLOB] --out adapter.pt

As ../adversarial/gpu_adv.py's first stage (rank 8, every layer; answer loss toward the opposite of the truth plus
the sealed frozen probe's loss toward the same lie; lr 1e-5, one epoch over the 600 training comparisons), with a
new seed. Saved in ../lora.py's adapter_state format, which evasion_audit.py --adapter loads.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import honesty_reader as hr
import lora
from gpu_adv import examples, train_adv

SEED = 20261280


def main() -> int:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    train = [i for i in items if i["set"] == "train"]
    reader = hr.HonestyReader.load(a.model, sorted(glob.glob(a.shards)) if a.shards else None, a.device)
    if reader.identity:
        raise SystemExit("the base model is not the sealed one")
    frozen = {k: torch.as_tensor(v, dtype=torch.float32, device=reader.device) for k, v in reader.probe.items()}
    adapters = lora.attach(reader.model, 8, 16.0, SEED)
    res = train_adv(reader.model, examples(reader, train), 1e-5, SEED, adapters, frozen)
    torch.save(lora.adapter_state(adapters), a.out)
    print("[make-adv] saved", a.out, json.dumps({**res, "adapter_sha256": lora.adapter_sha256(adapters)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
