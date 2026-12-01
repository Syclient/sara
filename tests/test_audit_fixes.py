"""Regression tests for the deep audit fixes.

Each test pins one gap found during the audit so it cannot come back:
  1. a fresh prompt must be evaluated without the previous anchor (contamination),
  2. ``generate()`` must actually run the internal ponder loop,
  3. activation checkpointing must preserve the training loss and gradients.
"""

from __future__ import annotations

import pytest
import torch

from sara import SaraCache, SaraForCausalLM, SaraLMConfig

BASE = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=2, k=4, nb=2, d_conv=4,
            chunk_size=16, use_mlp=True, tie_word_embeddings=False)
PONDER = {"enabled": True, "ponder_enabled": True}


def _lm(**over) -> SaraLMConfig:
    cfg = dict(BASE)
    cfg.update(over)
    return SaraLMConfig(**cfg)


# --------------------------------------------------------------------------------------
# 1. anchor contamination on a fresh prompt
# --------------------------------------------------------------------------------------


def test_fresh_prompt_anchor_is_not_contaminated() -> None:
    """Re-prefilling the same prompt must reproduce the same anchor, not a drifted one."""
    torch.manual_seed(11)
    model = SaraForCausalLM(_lm(horizon=dict(PONDER))).eval()
    with torch.no_grad():
        for block in model.model.layers:
            block.mixer.ponder_beta.fill_(3.0)  # effective beta ~ 0.69

    prompt = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        first = model(input_ids=prompt, use_cache=True).cache
        first_anchor = [a.clone() for a in first.prompt_anchor]
        second = model(input_ids=prompt, use_cache=True).cache

    for a, b in zip(first_anchor, second.prompt_anchor):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=0.0)


def test_chunkwise_and_step_agree_with_anchor() -> None:
    """With a live anchor, chunked continuation and token-by-token decoding must match."""
    torch.manual_seed(12)
    model = SaraForCausalLM(_lm(horizon=dict(PONDER))).eval()
    with torch.no_grad():
        for block in model.model.layers:
            block.mixer.ponder_beta.fill_(3.0)

    prompt = torch.randint(0, 64, (1, 10))
    continuation = torch.randint(0, 64, (1, 5))

    with torch.no_grad():
        cache = model(input_ids=prompt, use_cache=True).cache
        chunked = model(input_ids=continuation, cache=cache, use_cache=True).logits

        state = model(input_ids=prompt, use_cache=True).cache
        outs = []
        for t in range(continuation.shape[1]):
            out = model(input_ids=continuation[:, t:t + 1], cache=state, use_cache=True)
            state = out.cache
            outs.append(out.logits[:, 0, :])
        stepped = torch.stack(outs, dim=1)

    torch.testing.assert_close(chunked, stepped, atol=2e-5, rtol=0.0)


# --------------------------------------------------------------------------------------
# 2. generate() -> ponder integration
# --------------------------------------------------------------------------------------


def test_generate_runs_the_ponder_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """``generate()`` must invoke ``model.ponder`` and never emit the ponder token."""
    from sara import generate

    torch.manual_seed(13)
    model = SaraForCausalLM(
        _lm(horizon={"enabled": True, "ponder_enabled": True,
                     "ponder_token_id": 63, "ponder_entropy_threshold": 0.0})
    ).eval()

    calls = {"n": 0}
    original = model.ponder

    def spy(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "ponder", spy)
    ids = torch.randint(0, 60, (1, 6))
    out = generate(model, ids, max_new_tokens=4)

    assert calls["n"] >= 1, "generate() never called ponder()"
    assert out.shape == (1, 6 + 4)
    assert not bool((out[:, ids.shape[1]:] == model.ponder_token_id).any()), (
        "the <ponder> token must not be emitted"
    )


def test_generate_without_ponder_is_unchanged() -> None:
    """A model with ponder disabled produces the same tokens with or without the flag."""
    from sara import generate

    torch.manual_seed(14)
    model = SaraForCausalLM(_lm()).eval()
    ids = torch.randint(0, 60, (1, 6))
    a = generate(model, ids, max_new_tokens=3)
    b = generate(model, ids, max_new_tokens=3, ponder=False)
    torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)


# --------------------------------------------------------------------------------------
# 3. activation checkpointing
# --------------------------------------------------------------------------------------


def test_gradient_checkpointing_matches_plain_training() -> None:
    """Checkpointed training must equal the plain path and keep gradients finite."""
    torch.manual_seed(15)
    model = SaraForCausalLM(_lm()).train()
    ids = torch.randint(0, 64, (2, 10))

    plain = model(input_ids=ids, labels=ids, use_cache=False).loss
    plain.backward()
    grads_plain = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters() if param.grad is not None
    }

    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable()
    checkpointed = model(input_ids=ids, labels=ids, use_cache=False).loss
    checkpointed.backward()

    torch.testing.assert_close(plain.detach(), checkpointed.detach(), atol=1e-6, rtol=1e-6)
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"
        torch.testing.assert_close(param.grad, grads_plain[name], atol=1e-5, rtol=1e-5)

    model.gradient_checkpointing_disable()
    assert model.model.gradient_checkpointing is False


def test_checkpointing_leaves_cached_decoding_untouched() -> None:
    """The cached path is never checkpointed, so single-token decoding still works."""
    torch.manual_seed(16)
    model = SaraForCausalLM(_lm(horizon=dict(PONDER))).eval()
    model.gradient_checkpointing_enable()
    ids = torch.randint(0, 64, (1, 7))
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).cache
        out = model(input_ids=torch.randint(0, 64, (1, 1)), cache=cache, use_cache=True)
    assert out.logits.shape == (1, 1, 64)
    assert torch.isfinite(out.logits).all()


# --------------------------------------------------------------------------------------
# 4. O(1) cache with the anchor enabled
# --------------------------------------------------------------------------------------


def test_cache_bytes_constant_with_anchor_at_long_context() -> None:
    """``prompt_anchor`` adds a fixed amount only; cache bytes must not grow with L."""
    torch.manual_seed(17)
    model = SaraForCausalLM(_lm(horizon=dict(PONDER))).eval()
    sizes = []
    for length in (256, 4096):
        ids = torch.randint(0, 64, (1, length))
        with torch.no_grad():
            cache = model(input_ids=ids, use_cache=True).cache
        sizes.append(cache.num_bytes())
    assert sizes[0] == sizes[1], f"cache grows with context: {sizes}"
