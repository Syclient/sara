"""Unit tests for SaraCache prefill + step decoding and O(1) cache memory across context length."""

from __future__ import annotations

import pytest
import torch

from sara import SaraCache, SaraForCausalLM, SaraLMConfig


def test_prefill_plus_step_logits_match_full_forward() -> None:
    """Prefill (L1 tokens) + step-by-step decoding (L2 tokens) equals full forward logits (atol 1e-4)."""
    torch.manual_seed(404)
    cfg = SaraLMConfig.from_preset("asm01_tiny", chunk_size=16)
    model = SaraForCausalLM(cfg).to(dtype=torch.float32).eval()

    bsz, l1, l2 = 2, 23, 9
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, l1 + l2))

    with torch.no_grad():
        full_out = model(input_ids, use_cache=True)
        assert full_out.logits is not None and full_out.cache is not None

        # 1. Prefill first l1 tokens
        prefill_out = model(input_ids[:, :l1], use_cache=True)
        assert prefill_out.logits is not None and prefill_out.cache is not None
        cache = prefill_out.cache

        step_logits = [prefill_out.logits]
        for t in range(l1, l1 + l2):
            logits_t, cache = model.step(input_ids[:, t : t + 1], cache=cache)
            step_logits.append(logits_t)

        combined_logits = torch.cat(step_logits, dim=1)

    torch.testing.assert_close(
        combined_logits, full_out.logits, atol=1e-4, rtol=1e-4
    )
    assert cache.seen_tokens == l1 + l2
    for idx in range(cfg.n_layers):
        s_step = cache[idx]
        s_full = full_out.cache[idx]
        assert s_step is not None and s_full is not None
        torch.testing.assert_close(s_step.working, s_full.working, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            s_step.episodic, s_full.episodic, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            s_step.conv_cache, s_full.conv_cache, atol=1e-4, rtol=1e-4
        )


def test_cache_memory_identical_at_context_64_vs_4096() -> None:
    """Verify SaraCache byte footprint and tensor shapes are identical at L=64 and L=4096."""
    torch.manual_seed(405)
    cfg = SaraLMConfig(
        vocab_size=256,
        n_layers=2,
        d_model=64,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        chunk_size=64,
    )
    model = SaraForCausalLM(cfg).eval()

    ids_64 = torch.randint(0, cfg.vocab_size, (1, 64))
    ids_4096 = torch.randint(0, cfg.vocab_size, (1, 4096))

    with torch.no_grad():
        out_64 = model(ids_64, use_cache=True)
        out_4096 = model(ids_4096, use_cache=True)

    assert out_64.cache is not None and out_4096.cache is not None
    assert out_64.cache.num_bytes() == out_4096.cache.num_bytes()
    assert out_64.cache.seen_tokens == 64
    assert out_4096.cache.seen_tokens == 4096

    for i in range(cfg.n_layers):
        s64 = out_64.cache[i]
        s4096 = out_4096.cache[i]
        assert s64 is not None and s4096 is not None
        assert s64.working.shape == s4096.working.shape
        assert s64.episodic.shape == s4096.episodic.shape
        assert s64.conv_cache.shape == s4096.conv_cache.shape

    # Also test reset() and to() methods on SaraCache
    cloned = out_64.cache.clone().to(device="cpu")
    assert cloned.num_bytes() == out_64.cache.num_bytes()
    cloned.reset()
    assert cloned.seen_tokens == 0
    for i in range(cfg.n_layers):
        s = cloned[i]
        assert s is not None
        assert torch.all(s.working == 0.0)
        assert torch.all(s.episodic == 0.0)
        assert torch.all(s.conv_cache == 0.0)


def test_left_padding_raises_clear_error() -> None:
    """Verify left-padded attention_mask raises ValueError in forward() and generate()."""
    cfg = SaraLMConfig.from_preset("asm01_tiny")
    model = SaraForCausalLM(cfg).eval()

    input_ids = torch.randint(1, cfg.vocab_size, (2, 8))
    left_pad_mask = torch.ones((2, 8), dtype=torch.long)
    left_pad_mask[0, :3] = 0  # left padding on batch item 0

    with pytest.raises(ValueError, match="Left-padding is not supported"):
        _ = model(input_ids=input_ids, attention_mask=left_pad_mask)

    with pytest.raises(ValueError, match="Left-padding is not supported"):
        _ = model.generate(input_ids=input_ids, attention_mask=left_pad_mask, max_new_tokens=2)
