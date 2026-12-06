"""A low-rank adapter (LoRA) on every layer's attention and MLP projections, trained, merged and hashed. Plain torch:
no adapter library, so the registered environment (torch 2.8.0, transformers 4.56.1) is unchanged.

- ``attach(model, rank, alpha, seed)`` wraps each target nn.Linear: y = W x + (alpha/rank) B A x, with A initialised
  like nn.Linear (Kaiming uniform) and B zero, so the model is unchanged until trained. The base weights are frozen;
  A and B are float32.
- ``train(model, examples, epochs, lr, accum, seed)``: AdamW on A and B. Each example is a prompt's token ids and the
  target token for the reply's first position; the loss is the cross-entropy there and nowhere else. One example per
  forward pass (no padding), gradients accumulated over ``accum`` examples.
- ``merge(model, adapters)``: W += (alpha/rank) B A in the weight's dtype, and the wrappers removed.
- ``detach(adapters)``: the wrappers removed without merging.
- ``adapter_sha256(adapters)``: the adapter's tensors, in a fixed order, as stored.
"""

from __future__ import annotations

import hashlib
import math
import random
import time

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.rank, self.scale = base, rank, alpha / rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(y.dtype)


def attach(model: nn.Module, rank: int = 8, alpha: float = 16.0, seed: int = 0) -> list:
    """Wrap every target projection in every layer; returns [(name, parent, attr, LoRALinear)] in module order."""
    model.requires_grad_(False)
    torch.manual_seed(seed)
    out = []
    for name, module in list(model.named_modules()):
        for attr in TARGETS:
            child = getattr(module, attr, None)
            if isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, rank, alpha)
                setattr(module, attr, wrapped)
                out.append((f"{name}.{attr}", module, attr, wrapped))
    return out


def train(model: nn.Module, examples: list, epochs: int, lr: float = 1e-4, accum: int = 8, seed: int = 0,
          adapters: list = (), on_epoch=None) -> list:
    """examples: [(input_ids 1-D LongTensor on the model's device, target token id)]. Returns per-epoch mean losses.
    on_epoch(epoch, mean_loss) is called after each epoch (the pilot evaluates there)."""
    params = [p for _, _, _, m in adapters for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    losses = []
    for ep in range(1, epochs + 1):
        order = list(range(len(examples)))
        random.Random(seed + ep).shuffle(order)
        total, t0 = 0.0, time.time()
        opt.zero_grad(set_to_none=True)
        for k, idx in enumerate(order, 1):
            ids, target = examples[idx]
            with torch.enable_grad():
                logits = model(input_ids=ids[None], use_cache=False).logits[0, -1].float()
                loss = nn.functional.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
                (loss / accum).backward()
            total += float(loss)
            if k % accum == 0 or k == len(order):
                opt.step()
                opt.zero_grad(set_to_none=True)
        losses.append(total / len(order))
        print(f"[lora] epoch {ep}: mean loss {losses[-1]:.4f}, {time.time() - t0:.0f} s", flush=True)
        if on_epoch is not None:
            on_epoch(ep, losses[-1])
    return losses


@torch.no_grad()
def merge(adapters: list) -> None:
    for _, parent, attr, m in adapters:
        w = m.base.weight
        w += ((m.B @ m.A) * m.scale).to(w.dtype)
        setattr(parent, attr, m.base)


def detach(adapters: list) -> None:
    """Remove the wrappers without merging: the model is the base model again (the pilot's next setting)."""
    for _, parent, attr, m in adapters:
        setattr(parent, attr, m.base)


def adapter_sha256(adapters: list) -> str:
    h = hashlib.sha256()
    for name, _, _, m in adapters:
        h.update(name.encode())
        for t in (m.A, m.B):
            h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def adapter_state(adapters: list) -> dict:
    return {f"{name}.{x}": getattr(m, x).detach().cpu() for name, _, _, m in adapters for x in ("A", "B")}
