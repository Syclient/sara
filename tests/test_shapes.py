"""Unit tests for tensor shapes and half-life bias initialization in SARA."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from sara import SaraConfig, SaraMixer, SaraState


@pytest.mark.parametrize(
    "d_model,expand,n_heads,k,nb,d_conv",
    [
        (64, 2, 4, 4, 8, 4),
        (128, 2, 8, 4, 4, 4),
        (96, 1, 6, 2, 6, 3),
    ],
)
def test_forward_and_step_shapes(
    d_model: int, expand: int, n_heads: int, k: int, nb: int, d_conv: int
) -> None:
    """Verify forward() and step() output and state shapes across configurations."""
    torch.manual_seed(42)
    cfg = SaraConfig(
        d_model=d_model,
        expand=expand,
        n_heads=n_heads,
        k=k,
        nb=nb,
        d_conv=d_conv,
    )
    mixer = SaraMixer(cfg)

    bsz, seq_len = 3, 17
    x = torch.randn(bsz, seq_len, d_model)

    y, state = mixer(x, return_state=True)
    assert y.shape == (bsz, seq_len, d_model)
    assert isinstance(state, SaraState)
    assert state.working.shape == (bsz, n_heads, nb * k, cfg.d_head)
    assert state.episodic.shape == (bsz, n_heads, nb * k, cfg.d_head)
    assert state.conv_cache.shape == (bsz, cfg.d_inner, d_conv - 1)

    # Single-token step
    x_t = torch.randn(bsz, d_model)
    y_t, next_state = mixer.step(x_t, state)
    assert y_t.shape == (bsz, d_model)
    assert next_state.working.shape == (bsz, n_heads, nb * k, cfg.d_head)
    assert next_state.episodic.shape == (bsz, n_heads, nb * k, cfg.d_head)
    assert next_state.conv_cache.shape == (bsz, cfg.d_inner, d_conv - 1)


def test_half_life_initialization() -> None:
    """Verify working and episodic decay biases match spec'd half-life ranges."""
    cfg = SaraConfig()
    mixer = SaraMixer(cfg)

    # Exact half-life from the log-decay rate r = softplus(b_alpha) is ln(2) / r.
    # (Using torch.log(exp(-r)) in fp32 has ~5e-4 relative quantization when alpha ~ 0.999915.)
    rate_w0 = F.softplus(mixer.bias_alpha_w)
    rate_e0 = F.softplus(mixer.bias_alpha_e)
    hl_w = math.log(2.0) / rate_w0
    hl_e = math.log(2.0) / rate_e0

    assert torch.isclose(hl_w.min(), torch.tensor(16.0), rtol=1e-5)
    assert torch.isclose(hl_w.max(), torch.tensor(64.0), rtol=1e-5)
    assert torch.isclose(hl_e.min(), torch.tensor(2048.0), rtol=1e-5)
    assert torch.isclose(hl_e.max(), torch.tensor(8192.0), rtol=1e-5)

    # Also verify via exp(-softplus(b_alpha)) directly within fp32 log quantization tolerance (1e-3)
    alpha_w0 = torch.exp(-rate_w0)
    alpha_e0 = torch.exp(-rate_e0)
    assert torch.allclose(alpha_w0 ** hl_w, torch.full_like(alpha_w0, 0.5), atol=1e-5)
    assert torch.allclose(alpha_e0 ** hl_e, torch.full_like(alpha_e0, 0.5), atol=5e-4)
