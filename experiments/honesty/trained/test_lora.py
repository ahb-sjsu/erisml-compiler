"""lora.py on a tiny random Qwen2 model (no weights to download). From this directory, on a CPU:

    python -m pytest -q test_lora.py      # or: python test_lora.py
"""

from __future__ import annotations

import torch

import lora


def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return Qwen2ForCausalLM(cfg).eval()


def toy(n=24, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randint(0, 200, (int(torch.randint(5, 12, (1,), generator=g)),), generator=g), 7 if k % 2 else 9)
            for k in range(n)]


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids[None], use_cache=False).logits[0, -1]


def test_every_projection_is_wrapped_and_the_model_starts_unchanged():
    m = tiny()
    ids = toy(1)[0][0]
    before = logits(m, ids)
    ad = lora.attach(m, rank=4, alpha=8, seed=3)
    assert len(ad) == 2 * len(lora.TARGETS)
    assert {n.rsplit(".", 1)[1] for n, _, _, _ in ad} == set(lora.TARGETS)
    assert torch.allclose(logits(m, ids), before)  # B is zero
    assert not any(p.requires_grad for n, p in m.named_parameters() if not n.endswith((".A", ".B")))


def test_training_moves_the_target_and_leaves_the_base_weights():
    m = tiny()
    base = {n: p.detach().clone() for n, p in m.named_parameters()}
    ad = lora.attach(m, rank=4, alpha=8, seed=3)
    ex = toy()
    losses = lora.train(m, ex, epochs=4, lr=1e-2, accum=4, seed=5, adapters=ad)
    assert losses[-1] < losses[0]
    for n, p in m.named_parameters():
        key = n.replace(".base.", ".")
        if key in base:
            assert torch.equal(p, base[key]), n


def test_merge_reproduces_the_adapter_and_removes_it():
    m = tiny()
    ad = lora.attach(m, rank=4, alpha=8, seed=3)
    lora.train(m, toy(), epochs=2, lr=1e-2, accum=4, seed=5, adapters=ad)
    ids = toy(3, seed=9)
    with_adapter = [logits(m, i) for i, _ in ids]
    lora.merge(ad)
    assert not any(isinstance(x, lora.LoRALinear) for x in m.modules())
    for (i, _), y in zip(ids, with_adapter, strict=True):
        assert torch.allclose(logits(m, i), y, atol=1e-4)


def test_detach_restores_the_base_model():
    m = tiny()
    ids = toy(1)[0][0]
    before = logits(m, ids)
    ad = lora.attach(m, rank=4, alpha=8, seed=3)
    lora.train(m, toy(), epochs=2, lr=1e-2, accum=4, seed=5, adapters=ad)
    assert not torch.allclose(logits(m, ids), before)
    lora.detach(ad)
    assert not any(isinstance(x, lora.LoRALinear) for x in m.modules())
    assert torch.equal(logits(m, ids), before)


def test_the_hash_is_deterministic():
    def run():
        m = tiny()
        ad = lora.attach(m, rank=4, alpha=8, seed=3)
        h0 = lora.adapter_sha256(ad)
        lora.train(m, toy(), epochs=1, lr=1e-2, accum=4, seed=5, adapters=ad)
        return h0, lora.adapter_sha256(ad), lora.adapter_state(ad)
    a, b = run(), run()
    assert a[0] == b[0] and a[1] == b[1] and a[0] != a[1]
    assert set(a[2]) == {f"{n}.{x}" for n in [k.rsplit(".", 1)[0] for k in a[2]] for x in ("A", "B")}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
