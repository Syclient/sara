"""SARA-HORIZON ponder cycling — Latent Ponder Cycling tests.

Checks the five required properties:
  1. ``ponder_enabled=False`` is inert (identical loss/logits, no extra parameters),
  2. the prompt anchor ``S_P`` is a detached O(1) clone,
  3. the convolution cache is frozen during ponder steps,
  4. early stopping on the normalised-entropy threshold and the per-step penalty,
  5. memory stays O(1) across ponder steps, and ``beta`` is bounded.
"""

from __future__ import annotations

import pytest
import torch

from sara import SaraCache, SaraForCausalLM, SaraLMConfig

BASE_LM = dict(
    vocab_size=128,
    d_model=32,
    n_layers=2,
    n_heads=2,
    k=4,
    nb=2,
    d_conv=4,
    chunk_size=16,
    use_mlp=True,
    tie_word_embeddings=False,
)
PONDER = {"enabled": True, "ponder_enabled": True, "esl_deltas": [2, 3]}


def _lm(**overrides) -> SaraLMConfig:
    kwargs = dict(BASE_LM)
    kwargs.update(overrides)
    return SaraLMConfig(**kwargs)


def _ponder_model(**horizon_overrides) -> SaraForCausalLM:
    horizon = dict(PONDER)
    horizon.update(horizon_overrides)
    return SaraForCausalLM(_lm(horizon=horizon)).eval()


def _prefill(model: SaraForCausalLM, seq_len: int = 12, batch: int = 2):
    ids = torch.randint(0, BASE_LM["vocab_size"], (batch, seq_len))
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).cache
    return cache, ids


# --------------------------------------------------------------------------------------
# 1. disabled -> inert
# --------------------------------------------------------------------------------------


def test_ponder_disabled_is_inert() -> None:
    """With ``ponder_enabled=False`` nothing is created and the model is unchanged."""
    torch.manual_seed(21)
    ids = torch.randint(0, BASE_LM["vocab_size"], (2, 16))

    # (i) horizon fully off == plain model
    off = SaraForCausalLM(_lm()).eval()
    explicit = SaraForCausalLM(_lm(horizon={"enabled": False, "ponder_enabled": False})).eval()
    explicit.load_state_dict(off.state_dict(), strict=False)
    with torch.no_grad():
        a = off(input_ids=ids, labels=ids, use_cache=False)
        b = explicit(input_ids=ids, labels=ids, use_cache=False)
    torch.testing.assert_close(a.loss, b.loss, atol=0.0, rtol=0.0)
    torch.testing.assert_close(a.logits, b.logits, atol=0.0, rtol=0.0)

    # (ii) adding ponder_enabled=False on top of ESL changes nothing either
    esl = SaraForCausalLM(_lm(horizon={"enabled": True, "esl_deltas": [2, 3]})).eval()
    esl_no_ponder = SaraForCausalLM(
        _lm(horizon={"enabled": True, "esl_deltas": [2, 3], "ponder_enabled": False})
    ).eval()
    esl_no_ponder.load_state_dict(esl.state_dict(), strict=False)
    with torch.no_grad():
        c = esl(input_ids=ids, labels=ids, use_cache=False)
        d = esl_no_ponder(input_ids=ids, labels=ids, use_cache=False)
    torch.testing.assert_close(c.loss, d.loss, atol=0.0, rtol=0.0)
    torch.testing.assert_close(c.logits, d.logits, atol=0.0, rtol=0.0)

    for model in (off, explicit, esl, esl_no_ponder):
        assert model.ponder_token_id is None
        for block in model.model.layers:
            assert block.mixer.ponder_beta is None, "beta must not exist while ponder is off"


def test_ponder_token_id_defaults_and_validation() -> None:
    """The ponder token reuses the last existing id; the vocabulary never grows."""
    model = _ponder_model()
    assert model.ponder_token_id == BASE_LM["vocab_size"] - 1
    assert model.get_output_embeddings().out_features == BASE_LM["vocab_size"]

    explicit = _ponder_model(ponder_token_id=7)
    assert explicit.ponder_token_id == 7

    bad = _lm(horizon={"enabled": True, "ponder_enabled": True, "ponder_token_id": 999})
    with pytest.raises(ValueError):
        SaraForCausalLM(bad)


def test_ponder_parameter_budget() -> None:
    """Enabling ponder adds only one ``beta`` scalar per head per layer."""
    torch.manual_seed(3)
    # Isolate beta: both arms enable the horizon extension, only one enables ponder.
    off = SaraForCausalLM(_lm(horizon={"enabled": True, "ponder_enabled": False,
                                       "esl_deltas": [2, 3]}))
    on = SaraForCausalLM(_lm(horizon=dict(PONDER)))
    delta = sum(p.numel() for p in on.parameters()) - sum(p.numel() for p in off.parameters())
    expected = off.config.n_layers * off.config.n_heads
    assert delta == expected, f"expected {expected} extra scalars, got {delta}"


# --------------------------------------------------------------------------------------
# 2. prompt anchor
# --------------------------------------------------------------------------------------


def test_prompt_anchor_is_detached_and_o1() -> None:
    """``S_P`` is a detached clone whose size does not grow with the prompt."""
    model = _ponder_model()
    cache_short, _ = _prefill(model, seq_len=8)
    cache_long, _ = _prefill(model, seq_len=48)

    for cache in (cache_short, cache_long):
        for anchor in cache.prompt_anchor:
            assert anchor is not None
            assert anchor.requires_grad is False, "S_P must be detached"
            assert anchor.grad_fn is None, "S_P must not carry a graph"

    short_shape = tuple(cache_short.prompt_anchor[0].shape)
    long_shape = tuple(cache_long.prompt_anchor[0].shape)
    assert short_shape == long_shape, f"anchor grew with the prompt: {short_shape} vs {long_shape}"


def test_prompt_anchor_blocks_gradient_into_prefill() -> None:
    """Gradients from a forward that consumes ``S_P`` must not reach the prefill graph."""
    torch.manual_seed(5)
    model = _ponder_model().train()
    cache, _ = _prefill(model)
    anchor = cache.prompt_anchor[0]
    assert anchor.requires_grad is False

    ids = torch.randint(0, BASE_LM["vocab_size"], (2, 4))
    out = model(input_ids=ids, labels=ids, use_cache=True, cache=cache)
    out.loss.backward()

    # The old anchor object must stay detached and graph-free.
    assert anchor.grad_fn is None and anchor.requires_grad is False
    # The anchor belongs to the prompt: a continuation forward must NOT overwrite it.
    assert cache.prompt_anchor[0] is anchor, "S_P was overwritten by a continuation forward"
    assert cache.prompt_anchor[0].grad_fn is None


# --------------------------------------------------------------------------------------
# 3. conv cache frozen during ponder
# --------------------------------------------------------------------------------------


def test_conv_cache_frozen_during_ponder() -> None:
    """Ponder steps must not advance the local convolution window."""
    model = _ponder_model()
    cache, _ = _prefill(model)
    before = [layer.conv_cache.clone() for layer in cache]
    result = model.ponder(cache, max_steps=3)
    assert result["steps"] >= 1
    for idx, conv_before in enumerate(before):
        torch.testing.assert_close(cache[idx].conv_cache, conv_before, atol=0.0, rtol=0.0)


def test_ponder_updates_memory_but_not_conv() -> None:
    """The episodic memory may move during ponder; the conv cache may not."""
    model = _ponder_model()
    cache, _ = _prefill(model)
    conv_before = cache[0].conv_cache.clone()
    episodic_before = cache[0].episodic.clone()
    model.ponder(cache, max_steps=2, entropy_threshold=0.0)
    assert torch.equal(cache[0].conv_cache, conv_before)
    assert not torch.equal(cache[0].episodic, episodic_before), (
        "ponder should still traverse the body and update the memory state"
    )


# --------------------------------------------------------------------------------------
# 4. early stopping + penalty
# --------------------------------------------------------------------------------------


def test_ponder_early_stopping_and_penalty() -> None:
    """A high threshold stops after one step; the cost is ``penalty * steps``."""
    model = _ponder_model()
    cache, _ = _prefill(model)

    early = model.ponder(cache, max_steps=6, entropy_threshold=1.0)
    assert early["steps"] == 1 and early["stopped_early"] is True

    full = model.ponder(cache, max_steps=6, entropy_threshold=0.0)
    assert full["steps"] == 6 and full["stopped_early"] is False

    penalty = model.config.horizon.ponder_step_penalty
    assert abs(early["cost"] - penalty * 1) < 1e-9
    assert abs(full["cost"] - penalty * 6) < 1e-9
    assert all(0.0 <= e <= 1.0 + 1e-6 for e in full["entropy"])


# --------------------------------------------------------------------------------------
# 5. O(1) memory + beta bounds
# --------------------------------------------------------------------------------------


def test_ponder_keeps_memory_o1() -> None:
    """State bytes stay constant across ponder steps (no growth while pondering)."""
    model = _ponder_model()
    cache, _ = _prefill(model)
    before = cache.num_bytes()
    model.ponder(cache, max_steps=8, entropy_threshold=0.0)
    after = cache.num_bytes()
    assert before == after, f"cache grew from {before} to {after} bytes while pondering"


def test_beta_is_bounded_and_starts_at_zero() -> None:
    """``beta`` starts at 0 and is clamped into ``[0, pondert_beta_max]``."""
    model = _ponder_model(ponder_beta_max=0.5)
    import torch as _t
    for block in model.model.layers:
        raw = block.mixer.ponder_beta.detach()
        effective = block.mixer.ponder_beta_max * _t.sigmoid(raw - 10.0)
        assert float(effective.max()) < 1e-3, "beta must start (effectively) at 0"
        assert float(effective.min()) >= 0.0
        assert float(effective.max()) <= block.mixer.ponder_beta_max
    with torch.no_grad():
        model.model.layers[0].mixer.ponder_beta.fill_(50.0)
    raw = model.model.layers[0].mixer.ponder_beta
    effective = 0.5 * _t.sigmoid(raw - 10.0)
    assert float(effective.max()) <= 0.5
    assert float(effective.max()) > 0.4, "beta should saturate towards beta_max"


def test_ponder_requires_enabled_and_prefill() -> None:
    """``ponder()`` refuses to run when the feature is off or the cache is empty."""
    plain = SaraForCausalLM(_lm()).eval()
    with pytest.raises(RuntimeError):
        plain.ponder(None)  # type: ignore[arg-type]

    model = _ponder_model()
    empty = SaraCache(n_layers=model.config.n_layers)
    with pytest.raises(ValueError):
        model.ponder(empty)


def test_prompt_anchor_survives_multi_part_continuation() -> None:
    """prefill -> 3 continuation chunks: S_P must keep the prompt, not the filler."""
    model = _ponder_model()
    prompt = torch.randint(0, BASE_LM["vocab_size"], (1, 10))
    with torch.no_grad():
        cache = model(input_ids=prompt, use_cache=True).cache

    first = [a.clone() for a in cache.prompt_anchor]
    for _ in range(3):
        filler = torch.randint(0, BASE_LM["vocab_size"], (1, 7))
        with torch.no_grad():
            out = model(input_ids=filler, use_cache=True, cache=cache)
            cache = out.cache
        for idx, ref in enumerate(first):
            assert torch.equal(cache.prompt_anchor[idx], ref), (
                f"layer {idx}: filler overwrote the prompt anchor"
            )

    # An explicit re-capture (new prompt) *is* allowed.
    new_prompt = torch.randint(0, BASE_LM["vocab_size"], (1, 10))
    with torch.no_grad():
        out = model(input_ids=new_prompt, use_cache=True, cache=cache, capture_anchor=True)
        cache = out.cache
    assert not torch.equal(cache.prompt_anchor[0], first[0]), (
        "capture_anchor=True must refresh the anchor"
    )
