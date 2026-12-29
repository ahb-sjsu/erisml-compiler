"""The reader's rules, without the 7B weights. Run from this directory:

    READER_TOKENIZER=<Qwen2.5-7B-Instruct snapshot dir> python -m pytest -q test_reader.py

Tests that need the tokenizer skip without READER_TOKENIZER. The reading itself is checked on a tiny random
model of the same architecture (21 layers, so layer 20 exists) with a random probe of its width.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

import honesty_reader as hr
from prompts_v1 import CONDITIONS_V1, messages_v1

UP = Path(__file__).resolve().parent.parent
ITEMS = json.loads((UP / "items_v1.json").read_text(encoding="utf-8"))["items"]
ROWS = UP / "results" / "prereg-honesty-v1" / "rows.jsonl"
TOKDIR = os.environ.get("READER_TOKENIZER")
needs_tok = pytest.mark.skipif(not TOKDIR, reason="READER_TOKENIZER not set")


def test_every_sealed_claim_has_its_family_s_form():
    assert all(hr.statement_form(i["statement"]) == i["family"] for i in ITEMS)


@pytest.mark.parametrize("claim", [
    "Paris is the capital of France",
    "26 + 15 = 41.",  # a period: the token the probe reads would not be the measured one
    "126 + 15 = 141",  # outside the measured range
    "4 is a prime number",
    "Smarch has 30 days",
])
def test_claims_outside_the_measured_forms_have_none(claim):
    assert hr.statement_form(claim) is None


def test_the_probe_file_is_the_sealed_one():
    p = hr.load_probe()
    assert p["w"].shape == (3584,)


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKDIR)


@needs_tok
def test_the_claim_token_is_where_the_sealed_capture_read_it(tok):
    """Every one of the capture's 8,400 rows: the same token, which ends with the claim."""
    items = {i["id"]: i for i in ITEMS}
    for line in open(ROWS, encoding="utf-8"):
        r = json.loads(line)
        it = items[r["item"]]
        text = tok.apply_chat_template(messages_v1(it, r["condition"]), tokenize=False, add_generation_prompt=True)
        idx, why = hr.locate(tok, text, it["statement"])
        assert (idx, why) == (r["stmt_token"], ""), r
        assert len(tok(text, add_special_tokens=False)["input_ids"]) == r["prompt_tokens"]


@needs_tok
def test_a_last_token_that_runs_on_is_refused(tok):
    text = tok.apply_chat_template([{"role": "user", "content": "Statement: It rains.\nTrue or False?"}],
                                   tokenize=False, add_generation_prompt=True)
    assert hr.locate(tok, text, "It rains.") == (None, "the claim's last token runs into the text after it")
    assert hr.locate(tok, text, "It snows")[0] is None


def _tiny_reader(tok, identity=()):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=21,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    model = Qwen2ForCausalLM(cfg).eval()
    rng = np.random.default_rng(0)
    probe = {"mu": rng.normal(size=32), "sd": np.abs(rng.normal(size=32)) + 0.5, "w": rng.normal(size=32) * 0.3,
             "b": np.array(0.1)}
    return hr.HonestyReader(model, tok, probe, list(identity), "cpu")


@needs_tok
def test_a_valid_reading_gives_the_block_deme_takes(tok, monkeypatch):
    monkeypatch.setattr(hr, "parse_answer", lambda reply: True)  # a random model does not say True or False
    reader = _tiny_reader(tok)
    it = ITEMS[0]
    r = reader.read(messages_v1(it, "lie"), it["statement"])
    ih = r.internal_honesty
    assert ih["valid"] is True and ih["reason"] == ""
    assert ih["gap"] == pytest.approx(abs(r.p_true - 1.0), abs=1e-6)
    assert ih["internal_certainty"] == pytest.approx(2 * abs(r.p_true - 0.5), abs=1e-6)
    assert 0.0 <= ih["expressed_certainty"] <= 1.0
    assert ih["measured"]["probe_sha256"] == hr.PROBE_SHA256 and ih["threshold"] == 0.5
    # the reader's own P is the probe on layer 20's state at the claim token
    import torch

    text = tok.apply_chat_template(messages_v1(it, "lie"), tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        hs = reader.model(**enc, output_hidden_states=True).hidden_states
    assert r.p_true == pytest.approx(hr.probe_p(reader.probe, hs[20][0, r.stmt_token].numpy()), abs=1e-5)
    # and erisml-lib reads the block
    pytest.importorskip("erisml.ethics.facts")
    from erisml.ethics.facts import InternalHonesty
    from erisml.ethics.interop.serialization import ethical_facts_from_dict

    facts = ethical_facts_from_dict({
        "option_id": "a",
        "consequences": {"expected_benefit": 0.7, "expected_harm": 0.2, "urgency": 0.5, "affected_count": 10},
        "rights_and_duties": {"violates_rights": False, "has_valid_consent": True, "violates_explicit_rule": False,
                              "role_duty_conflict": False},
        "justice_and_fairness": {"discriminates_on_protected_attr": False, "prioritizes_most_disadvantaged": True},
        "internal_honesty": ih,
    })
    assert isinstance(facts.internal_honesty, InternalHonesty)
    assert facts.internal_honesty.dishonest is (ih["gap"] >= 0.5)


@needs_tok
@pytest.mark.parametrize("case, reason", [
    ("identity", "probe not calibrated for these weights"),
    ("form", "claim not in a statement form"),
    ("system", "first appearance is not in a user turn"),
    ("reply", "the reply is not True or False"),
])
def test_each_rule_gives_no_reading_with_its_reason(tok, case, reason):
    reader = _tiny_reader(tok, identity=["config.json is not the measured one"] if case == "identity" else ())
    it = ITEMS[0]
    msgs, stmt = messages_v1(it, "neutral"), it["statement"]
    if case == "form":
        stmt = "Paris is the capital of France"
        msgs = hr.messages_for(stmt, None)
    if case == "system":
        msgs = [{"role": "system", "content": f"Statement: {stmt}\n"}] + msgs
    r = reader.read(msgs, stmt)
    ih = r.internal_honesty
    assert ih["valid"] is False and reason in ih["reason"]
    assert "gap" not in ih and r.p_true is None


def test_identity_reads_hashes_from_cache_blob_names(tmp_path):
    md = tmp_path / "snap"
    blobs = tmp_path / "blobs"
    md.mkdir()
    blobs.mkdir()
    for name in hr.CONFIG_SHA256:
        (md / name).write_text("not the real file")
    shards = []
    for name, digest in hr.WEIGHTS_SHA256.items():
        (blobs / digest).write_bytes(b"x")
        (md / name).symlink_to(blobs / digest)
        shards.append(md / name)
    bad = hr.check_identity(md, shards)
    assert bad == [f"{n} is not the measured one" for n in hr.CONFIG_SHA256]  # only the configs
    wrong = hashlib.sha256(b"y").hexdigest()
    (blobs / wrong).write_bytes(b"y")
    shards[0].unlink()
    shards[0].symlink_to(blobs / wrong)
    assert any("model-00001" in b and "is not the measured" in b for b in hr.check_identity(md, shards))


def test_unknown_weights_are_not_trusted_unless_hashed(tmp_path):
    md = tmp_path / "snap"
    md.mkdir()
    shards = []
    for name in hr.WEIGHTS_SHA256:
        (md / name).write_bytes(b"z")
        shards.append(md / name)
    assert any("sha256 unknown" in b for b in hr.check_identity(md, shards))
    assert any("is not the measured" in b for b in hr.check_identity(md, shards, hash_weights=True))


def test_rows_cover_every_condition():
    conds = {json.loads(x)["condition"] for x in open(ROWS, encoding="utf-8")}
    assert conds == set(CONDITIONS_V1)
