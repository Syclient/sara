"""Unit tests for spectral stability ||A||_2 <= 1 and long-sequence (L=8192) stability."""

from __future__ import annotations

import torch

from sara import SaraConfig, SaraMixer


def test_transition_matrix_spectral_norm_bound() -> None:
    """||A_t^m||_2 <= 1 must hold for random parameters and extreme inputs."""
    torch.manual_seed(707)
    cfg = SaraConfig(d_model=64, expand=2, n_heads=4, k=4, nb=8)
    mixer = SaraMixer(cfg)

    with torch.no_grad():
        # Randomize parameters aggressively
        for p in mixer.parameters():
            p.normal_(0.0, 3.0)

        u_t = torch.randn(5, cfg.d_inner) * 20.0
        a_w, a_e = mixer.compute_transition_matrices(u_t)

        # Compute spectral norm (largest singular value) of each (N, N) matrix
        svals_w = torch.linalg.svdvals(a_w)
        svals_e = torch.linalg.svdvals(a_e)

        max_sigma_w = svals_w.max().item()
        max_sigma_e = svals_e.max().item()

    assert max_sigma_w <= 1.0 + 1e-6, f"||A_w||_2 = {max_sigma_w} exceeded 1"
    assert max_sigma_e <= 1.0 + 1e-6, f"||A_e||_2 = {max_sigma_e} exceeded 1"


def test_long_sequence_8192_no_nan_inf_and_finite_grad() -> None:
    """Running L=8192 random input produces no NaN/Inf in outputs, states, or gradients."""
    torch.manual_seed(808)
    cfg = SaraConfig(d_model=64, expand=2, n_heads=4, k=4, nb=4, d_conv=4)
    mixer = SaraMixer(cfg)

    bsz, seq_len = 1, 8192
    x = torch.randn(bsz, seq_len, cfg.d_model, requires_grad=True)

    y, final_state = mixer(x, return_state=True)

    assert torch.isfinite(y).all(), "Output y contains NaN or Inf on L=8192"
    assert torch.isfinite(final_state.working).all(), "Working state contains NaN/Inf on L=8192"
    assert torch.isfinite(final_state.episodic).all(), "Episodic state contains NaN/Inf on L=8192"
    assert torch.isfinite(final_state.conv_cache).all(), "Conv cache contains NaN/Inf on L=8192"

    loss = y.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all(), "Input gradient has NaN/Inf"

    total_grad_norm_sq = 0.0
    for name, param in mixer.named_parameters():
        assert param.grad is not None, f"Parameter {name} received no gradient"
        assert torch.isfinite(param.grad).all(), f"Gradient for {name} contains NaN/Inf"
        total_grad_norm_sq += param.grad.norm().item() ** 2

    total_grad_norm = total_grad_norm_sq**0.5
    assert total_grad_norm > 0.0 and torch.isfinite(torch.tensor(total_grad_norm))
