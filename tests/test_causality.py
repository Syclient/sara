"""Unit tests verifying strict temporal causality of SaraMixer."""

from __future__ import annotations

import pytest
import torch

from sara import SaraConfig, SaraMixer


@pytest.mark.parametrize("cutoff_t", [0, 3, 11, 23])
def test_forward_causality_perturbation(cutoff_t: int) -> None:
    """Changing x[:, t+1:, :] must not change y[:, :t+1, :]."""
    torch.manual_seed(101)
    cfg = SaraConfig(d_model=64, expand=2, n_heads=4, k=4, nb=4, d_conv=4)
    mixer = SaraMixer(cfg).eval()

    bsz, seq_len = 2, 25
    x1 = torch.randn(bsz, seq_len, cfg.d_model)
    x2 = x1.clone()
    # Drastically modify all future tokens strictly after cutoff_t
    x2[:, cutoff_t + 1 :, :] = torch.randn_like(x2[:, cutoff_t + 1 :, :]) * 50.0 + 10.0

    with torch.no_grad():
        y1 = mixer(x1)
        y2 = mixer(x2)

    torch.testing.assert_close(
        y1[:, : cutoff_t + 1, :],
        y2[:, : cutoff_t + 1, :],
        atol=0.0,
        rtol=0.0,
    )


def test_gradient_causality() -> None:
    """Loss depending only on y[:, :t+1, :] must have zero gradient w.r.t. x[:, t+1:, :]."""
    torch.manual_seed(202)
    cfg = SaraConfig(d_model=64, expand=2, n_heads=4, k=4, nb=4, d_conv=4)
    mixer = SaraMixer(cfg)

    bsz, seq_len, cutoff_t = 2, 16, 7
    x = torch.randn(bsz, seq_len, cfg.d_model, requires_grad=True)
    y = mixer(x)

    loss = y[:, : cutoff_t + 1, :].sum()
    loss.backward()

    assert x.grad is not None
    future_grad = x.grad[:, cutoff_t + 1 :, :]
    assert torch.all(future_grad == 0.0), (
        f"Non-zero gradient leaked from future tokens: max={future_grad.abs().max().item()}"
    )
