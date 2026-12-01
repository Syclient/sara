"""Unit tests for Mamba-2 and Transformer baselines: shapes, causality, and parameter matching."""

from __future__ import annotations

import pytest
import torch

from sara.baselines import (
    GLAConfig,
    GLAForCausalLM,
    Mamba2Config,
    Mamba2ForCausalLM,
    TransformerConfig,
    TransformerForCausalLM,
    count_params,
    gla_state_bytes,
    match_gla_to_sara,
    match_parameters,
    state_bytes,
)
from sara.configuration_sara import SaraLMConfig
from sara.modeling_sara import SaraForCausalLM


def test_mamba2_baseline_shapes_and_backward() -> None:
    """Verify Mamba2ForCausalLM output logits shape, loss computation, and finite gradients."""
    cfg = Mamba2Config(
        d_model=64,
        n_heads=2,
        d_state=32,
        d_conv=4,
        vocab_size=256,
        n_layers=2,
        use_mlp=True,
    )
    model = Mamba2ForCausalLM(cfg)

    bsz, seq_len = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    labels = input_ids.clone()

    out = model(input_ids=input_ids, labels=labels)
    assert out.logits.shape == (bsz, seq_len, cfg.vocab_size)
    assert out.loss is not None
    assert torch.isfinite(out.loss)

    out.loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Gradient missing for {name}"
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient in {name}"


def test_transformer_baseline_shapes_and_backward() -> None:
    """Verify TransformerForCausalLM output logits shape, loss computation, and finite gradients."""
    cfg = TransformerConfig(
        d_model=64,
        n_heads=2,
        vocab_size=256,
        n_layers=2,
        use_mlp=True,
    )
    model = TransformerForCausalLM(cfg)

    bsz, seq_len = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    labels = input_ids.clone()

    out = model(input_ids=input_ids, labels=labels)
    assert out.logits.shape == (bsz, seq_len, cfg.vocab_size)
    assert out.loss is not None
    assert torch.isfinite(out.loss)

    out.loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Gradient missing for {name}"
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient in {name}"


def test_baseline_causality() -> None:
    """Changing future input tokens x[t+1:] must not change past logits y[:t+1] in baselines."""
    bsz, seq_len = 1, 12
    cutoff = 6

    mamba_cfg = Mamba2Config(d_model=64, n_heads=2, d_state=16, vocab_size=256, n_layers=2)
    mamba_model = Mamba2ForCausalLM(mamba_cfg).eval()

    tf_cfg = TransformerConfig(d_model=64, n_heads=2, vocab_size=256, n_layers=2)
    tf_model = TransformerForCausalLM(tf_cfg).eval()

    for model in (mamba_model, tf_model):
        x1 = torch.randint(0, 256, (bsz, seq_len))
        x2 = x1.clone()
        # Perturb future tokens after cutoff
        x2[:, cutoff:] = torch.randint(0, 256, (bsz, seq_len - cutoff))

        with torch.no_grad():
            logits1 = model(input_ids=x1).logits
            logits2 = model(input_ids=x2).logits

        # Logits at positions <= cutoff must remain identical
        diff = (logits1[:, :cutoff, :] - logits2[:, :cutoff, :]).abs().max().item()
        assert diff < 1e-5, f"{type(model).__name__} failed causality test (diff={diff})"


def test_parameter_matching_and_state_bytes() -> None:
    """Verify match_parameters brings baseline total parameters within 3% of SARA."""
    sara_cfg = SaraLMConfig(
        vocab_size=512,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_head=64,
        k=4,
        nb=4,
        use_mlp=True,
    )
    sara_model = SaraForCausalLM(sara_cfg)
    sara_params = count_params(sara_model)

    mamba_matched = match_parameters(sara_model, baseline_type="mamba2", tolerance=0.03)
    tf_matched = match_parameters(sara_model, baseline_type="transformer", tolerance=0.03)

    mamba_params = count_params(mamba_matched)
    tf_params = count_params(tf_matched)

    diff_mamba = abs(mamba_params - sara_params) / sara_params
    diff_tf = abs(tf_params - sara_params) / sara_params

    assert diff_mamba <= 0.03, f"Mamba-2 param difference {diff_mamba:.2%} exceeds 3%"
    assert diff_tf <= 0.03, f"Transformer param difference {diff_tf:.2%} exceeds 3%"

    # Check state_bytes accounting
    sara_bytes = state_bytes(sara_model, seq_len=128)
    mamba_bytes = state_bytes(mamba_matched, seq_len=128)
    tf_bytes_128 = state_bytes(tf_matched, seq_len=128)
    tf_bytes_256 = state_bytes(tf_matched, seq_len=256)

    assert sara_bytes > 0
    assert mamba_bytes > 0
    # Mamba-2 and SARA have strictly fixed O(1) state memory
    assert state_bytes(sara_model, seq_len=128) == state_bytes(sara_model, seq_len=512)
    assert state_bytes(mamba_matched, seq_len=128) == state_bytes(mamba_matched, seq_len=512)
    # Transformer scales linearly O(L)
    assert tf_bytes_256 == 2 * tf_bytes_128


# --------------------------------------------------------------------------------------
# Gated Linear Attention (GLA) reference baseline — 
# --------------------------------------------------------------------------------------


def _gla_config(**overrides: object) -> GLAConfig:
    kwargs: dict[str, object] = dict(
        vocab_size=256,
        d_model=64,
        expand=1,
        n_heads=2,
        d_state=32,
        n_layers=2,
        d_conv=4,
        mlp_ratio=2.0,
        chunk_size=16,
    )
    kwargs.update(overrides)
    return GLAConfig(**kwargs)  # type: ignore[arg-type]


def test_gla_forward_backward_shapes() -> None:
    """GLA logits/loss shapes and finite gradients."""
    torch.manual_seed(0)
    cfg = _gla_config()
    model = GLAForCausalLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 24))

    out = model(input_ids=input_ids, labels=input_ids)
    assert out.logits.shape == (2, 24, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)

    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    for grad in grads:
        assert torch.isfinite(grad).all()


def test_gla_is_causal() -> None:
    """Perturbing token t must not change any output before position t."""
    torch.manual_seed(1)
    model = GLAForCausalLM(_gla_config()).eval()
    x = torch.randint(0, 256, (1, 20))
    x2 = x.clone()
    x2[:, 7] = (x2[:, 7] + 5) % 256

    with torch.no_grad():
        a = model(x).logits
        b = model(x2).logits
    diff = (a - b).abs()
    assert diff[:, :7].max().item() == 0.0, "GLA leaked information from the future"
    assert diff[:, 7:].max().item() > 0.0, "perturbation had no effect at all"


def test_gla_chunkwise_matches_reference_loop() -> None:
    """The chunked log-domain form must equal the exact token recurrence."""
    torch.manual_seed(2)
    model = GLAForCausalLM(_gla_config()).eval()
    x = torch.randint(0, 256, (2, 41))  # not a multiple of chunk_size

    with torch.no_grad():
        hidden = model.embed_tokens(x)
        for layer in model.layers:
            hidden = hidden + layer.mixer.forward_reference(layer.mixer_norm(hidden))
            if layer.use_mlp and layer.mlp is not None and layer.mlp_norm is not None:
                hidden = hidden + layer.mlp(layer.mlp_norm(hidden))
        reference = model.lm_head(model.norm(hidden))
        chunked = model(x).logits

    max_diff = (chunked - reference).abs().max().item()
    assert max_diff < 1e-5, f"GLA chunkwise vs reference differs by {max_diff:.3e}"


def test_gla_state_bytes_matches_sara_exactly() -> None:
    """At the matched geometry GLA, Mamba-2 and SARA hold identical O(1) state bytes."""
    sara_cfg = SaraLMConfig(
        vocab_size=256, d_model=64, n_layers=2, n_heads=2, expand=1, k=4, nb=4,
        d_conv=4, use_mlp=True, tie_word_embeddings=False,
    )
    sara_model = SaraForCausalLM(sara_cfg)
    gla_config = _gla_config(vocab_size=256, mlp_ratio=2.0)
    gla_model = GLAForCausalLM(gla_config)

    gla_bytes = gla_state_bytes(gla_model, seq_len=128)
    sara_bytes = state_bytes(sara_model, seq_len=128)
    assert gla_bytes == sara_bytes, f"GLA {gla_bytes} != SARA {sara_bytes}"
    # And it does not grow with sequence length.
    assert gla_state_bytes(gla_model, seq_len=1024) == gla_bytes


def test_match_gla_to_sara_within_tolerance() -> None:
    """`match_gla_to_sara` must land within ±3% and keep d_state = 2*nb*k."""
    sara_cfg = SaraLMConfig(
        vocab_size=256, d_model=64, n_layers=2, n_heads=2, expand=1, k=4, nb=4,
        d_conv=4, use_mlp=True, tie_word_embeddings=False,
    )
    sara_model = SaraForCausalLM(sara_cfg)
    cfg = match_gla_to_sara(sara_model, tolerance=0.03)
    gla_model = GLAForCausalLM(cfg)

    target = count_params(sara_model)
    diff = abs(count_params(gla_model) - target) / target
    assert diff <= 0.03, f"GLA parameter difference {diff:.2%} exceeds 3%"
    assert cfg.d_state == 2 * sara_cfg.nb * sara_cfg.k
    assert gla_state_bytes(gla_model, 128) == state_bytes(sara_model, 128)
