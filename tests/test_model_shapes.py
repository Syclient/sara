"""Unit tests for SaraModel and SaraForCausalLM shapes, loss, and tied embeddings."""

from __future__ import annotations

import torch

from sara import SaraForCausalLM, SaraLMConfig


def test_model_logits_shape_loss_and_tied_weights() -> None:
    """Verify logits shape, finite cross-entropy loss, and tied word embeddings."""
    torch.manual_seed(101)
    cfg = SaraLMConfig.from_preset("asm01_tiny")
    model = SaraForCausalLM(cfg)

    # Check tied weights
    assert model.config.tie_word_embeddings is True
    assert model.lm_head.weight is model.model.embed_tokens.weight

    bsz, seq_len = 2, 19
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    labels = input_ids.clone()
    labels[:, :3] = -100  # test ignore_index=-100 masking

    out = model(input_ids=input_ids, labels=labels, use_cache=True)
    assert out.logits is not None
    assert out.logits.shape == (bsz, seq_len, cfg.vocab_size)
    assert out.loss is not None
    assert out.loss.ndim == 0
    assert torch.isfinite(out.loss)
    assert out.cache is not None
    assert len(out.cache) == cfg.n_layers
    assert out.cache.seen_tokens == seq_len


def test_untied_embeddings_option() -> None:
    """Verify tie_word_embeddings=False keeps distinct embedding and lm_head tensors."""
    cfg = SaraLMConfig.from_preset("asm01_tiny", tie_word_embeddings=False)
    model = SaraForCausalLM(cfg)
    assert model.lm_head.weight is not model.model.embed_tokens.weight
