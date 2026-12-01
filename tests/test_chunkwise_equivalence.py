"""Unit tests proving numerical equivalence between chunkwise and reference SARA scans."""

from __future__ import annotations

import pytest
import torch

from sara import SaraConfig, SaraMixer, SaraState, cayley, ssm_scan_chunkwise, ssm_scan_reference


@pytest.mark.parametrize("chunk_size", [1, 7, 16, 64, 128])
@pytest.mark.parametrize("seq_len", [1, 5, 63, 64, 65, 200, 1000])
def test_chunkwise_vs_reference_fp64(chunk_size: int, seq_len: int) -> None:
    """Validate exact mathematical equivalence in fp64 (atol=1e-9) across chunk_size and L."""
    torch.manual_seed(1000 + chunk_size * 13 + seq_len)
    cfg = SaraConfig(
        d_model=32,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        chunk_size=chunk_size,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float64).eval()

    bsz = 2
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float64)

    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(x, return_state=True)
        y_chk, state_chk = mixer.forward_chunkwise(
            x, return_state=True, chunk_size=chunk_size
        )

    torch.testing.assert_close(y_chk, y_ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(
        state_chk.working, state_ref.working, atol=1e-9, rtol=1e-9
    )
    torch.testing.assert_close(
        state_chk.episodic, state_ref.episodic, atol=1e-9, rtol=1e-9
    )
    torch.testing.assert_close(
        state_chk.conv_cache, state_ref.conv_cache, atol=1e-9, rtol=1e-9
    )


@pytest.mark.parametrize("chunk_size", [1, 7, 16, 64, 128])
@pytest.mark.parametrize("seq_len", [1, 5, 63, 64, 65, 200, 1000])
def test_chunkwise_vs_reference_fp32(chunk_size: int, seq_len: int) -> None:
    """Validate fp32 numerical equivalence (atol=1e-4, rtol=1e-4) across the same grid."""
    torch.manual_seed(2000 + chunk_size * 17 + seq_len)
    cfg = SaraConfig(
        d_model=32,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        chunk_size=chunk_size,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float32).eval()

    bsz = 2
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(x, return_state=True)
        y_chk, state_chk = mixer.forward_chunkwise(
            x, return_state=True, chunk_size=chunk_size
        )

    torch.testing.assert_close(y_chk, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        state_chk.working, state_ref.working, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        state_chk.episodic, state_ref.episodic, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        state_chk.conv_cache, state_ref.conv_cache, atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("chunk_size,seq_len", [(16, 45), (64, 130)])
def test_chunkwise_vs_reference_gradients_fp64(chunk_size: int, seq_len: int) -> None:
    """Verify input and parameter gradients match between chunkwise and reference (fp64, atol=1e-8)."""
    torch.manual_seed(3000 + chunk_size + seq_len)
    cfg = SaraConfig(
        d_model=32,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        chunk_size=chunk_size,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float64)

    bsz = 2
    x_ref = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float64, requires_grad=True)
    x_chk = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float64)

    # Reference backward
    mixer.zero_grad()
    y_ref, state_ref = mixer.forward_reference(x_ref, return_state=True)
    loss_ref = (y_ref * grad_out).sum() + 0.1 * state_ref.working.sum() + 0.1 * state_ref.episodic.sum()
    loss_ref.backward()
    ref_param_grads = {
        name: p.grad.detach().clone() for name, p in mixer.named_parameters() if p.grad is not None
    }
    ref_x_grad = x_ref.grad.detach().clone()

    # Chunkwise backward
    mixer.zero_grad()
    y_chk, state_chk = mixer.forward_chunkwise(x_chk, return_state=True, chunk_size=chunk_size)
    loss_chk = (y_chk * grad_out).sum() + 0.1 * state_chk.working.sum() + 0.1 * state_chk.episodic.sum()
    loss_chk.backward()
    chk_param_grads = {
        name: p.grad.detach().clone() for name, p in mixer.named_parameters() if p.grad is not None
    }
    chk_x_grad = x_chk.grad.detach().clone()

    torch.testing.assert_close(chk_x_grad, ref_x_grad, atol=1e-8, rtol=1e-8)
    for name in ref_param_grads:
        torch.testing.assert_close(
            chk_param_grads[name],
            ref_param_grads[name],
            atol=1e-8,
            rtol=1e-8,
            msg=f"Gradient mismatch for parameter {name}",
        )


def test_extreme_decay_half_life_1_and_8192() -> None:
    """Force half-life ~1 token and ~8192 tokens; verify no NaN/Inf and exact match."""
    torch.manual_seed(4004)
    cfg = SaraConfig(
        d_model=32,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        working_half_life_range=(0.8, 1.2),  # ~1 token half-life (very fast decay)
        episodic_half_life_range=(8000.0, 8192.0),  # ~8192 token half-life
        chunk_size=64,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float64).eval()
    # Zero out alpha projection weights so half-lives stay strictly at ~1 and ~8192
    with torch.no_grad():
        mixer.proj_alpha_w.weight.zero_()
        mixer.proj_alpha_e.weight.zero_()

    x = torch.randn(2, 200, cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(x, return_state=True)
        y_chk, state_chk = mixer.forward_chunkwise(x, return_state=True)

    assert torch.isfinite(y_chk).all()
    assert torch.isfinite(state_chk.working).all()
    assert torch.isfinite(state_chk.episodic).all()
    torch.testing.assert_close(y_chk, y_ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.working, state_ref.working, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.episodic, state_ref.episodic, atol=1e-9, rtol=1e-9)


def test_write_norm_one_minus_alpha_matches_reference() -> None:
    """Verify write_norm='one_minus_alpha' matches between chunkwise and reference."""
    torch.manual_seed(5005)
    cfg = SaraConfig(
        d_model=32,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        write_norm="one_minus_alpha",
        chunk_size=16,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float64).eval()
    x = torch.randn(2, 75, cfg.d_model, dtype=torch.float64)

    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(x, return_state=True)
        y_chk, state_chk = mixer.forward_chunkwise(x, return_state=True)

    torch.testing.assert_close(y_chk, y_ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.working, state_ref.working, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.episodic, state_ref.episodic, atol=1e-9, rtol=1e-9)


def test_nonzero_init_state_matches_reference() -> None:
    """Verify chunkwise scan with non-zero initial state matches reference."""
    torch.manual_seed(6006)
    cfg = SaraConfig(
        d_model=32,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        chunk_size=16,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float64).eval()
    bsz, seq_len = 2, 50
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float64)
    init_state = SaraState(
        working=torch.randn(bsz, cfg.n_heads, cfg.d_state, cfg.d_head, dtype=torch.float64),
        episodic=torch.randn(bsz, cfg.n_heads, cfg.d_state, cfg.d_head, dtype=torch.float64),
        conv_cache=torch.randn(bsz, cfg.d_inner, cfg.d_conv - 1, dtype=torch.float64),
    )

    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(
            x, state=init_state.clone(), return_state=True
        )
        y_chk, state_chk = mixer.forward_chunkwise(
            x, state=init_state.clone(), return_state=True
        )

    torch.testing.assert_close(y_chk, y_ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.working, state_ref.working, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.episodic, state_ref.episodic, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.conv_cache, state_ref.conv_cache, atol=1e-9, rtol=1e-9)


def test_direct_ssm_scan_functions_equivalence() -> None:
    """Test standalone ssm_scan_chunkwise vs ssm_scan_reference directly."""
    torch.manual_seed(7007)
    bsz, seq_len, h, nb, k, p = 2, 95, 4, 4, 4, 8
    n = nb * k
    x = torch.randn(bsz, seq_len, h, p, dtype=torch.float64)
    b = torch.randn(bsz, seq_len, h, n, dtype=torch.float64)
    c = torch.randn(bsz, seq_len, h, n, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(bsz, seq_len, h, nb, dtype=torch.float64))
    g = torch.sigmoid(torch.randn(bsz, seq_len, h, dtype=torch.float64))
    r = cayley(torch.randn(h, nb, k, k, dtype=torch.float64))
    s0 = torch.randn(bsz, h, n, p, dtype=torch.float64)

    y_ref, s_ref = ssm_scan_reference(x, b, c, alpha, g, r, init_state=s0)
    y_chk, s_chk = ssm_scan_chunkwise(
        x, b, c, alpha, g, r, init_state=s0, chunk_size=32
    )

    torch.testing.assert_close(y_chk, y_ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(s_chk, s_ref, atol=1e-9, rtol=1e-9)
