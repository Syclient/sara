"""Unit tests for chunkwise stability on L=8192 under bf16 autocast and fp32 state norms."""

from __future__ import annotations

import torch

from sara import SaraConfig, SaraMixer


def test_chunkwise_l8192_bf16_autocast_and_fp32_state_norms(
    capsys: object,
) -> None:
    """Run L=8192 under bf16 autocast (no NaN/Inf, finite grads) and print fp32 state norms."""
    torch.manual_seed(9009)
    cfg = SaraConfig(
        d_model=64,
        expand=2,
        n_heads=4,
        k=4,
        nb=4,
        d_conv=4,
        chunk_size=64,
        use_chunkwise=True,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float32)

    bsz, seq_len = 1, 8192
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float32, requires_grad=True)

    device_type = "cuda" if x.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        y_bf16, state_bf16 = mixer(x, return_state=True)
        loss = y_bf16.float().pow(2).mean()

    loss.backward()

    assert torch.isfinite(y_bf16).all(), "bf16 output contains NaN or Inf on L=8192"
    assert torch.isfinite(state_bf16.working).all(), "bf16 working state has NaN/Inf"
    assert torch.isfinite(state_bf16.episodic).all(), "bf16 episodic state has NaN/Inf"
    assert x.grad is not None and torch.isfinite(x.grad).all(), "Input grad has NaN/Inf"

    for name, param in mixer.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    # Also measure and print fp32 state norms across L=8192 for working vs episodic
    with torch.no_grad():
        _, state_fp32 = mixer(x.detach(), return_state=True)
        w_norm = state_fp32.working.norm().item()
        e_norm = state_fp32.episodic.norm().item()
        w_rms = state_fp32.working.pow(2).mean().sqrt().item()
        e_rms = state_fp32.episodic.pow(2).mean().sqrt().item()
        print(
            f"\n[L=8192 fp32 state norms] "
            f"working: L2={w_norm:.4f} (RMS={w_rms:.4f}) | "
            f"episodic: L2={e_norm:.4f} (RMS={e_rms:.4f})"
        )

    assert math_isfinite(w_norm) and math_isfinite(e_norm)


def math_isfinite(val: float) -> bool:
    """Check whether a Python float is finite."""
    return not (val != val or val == float("inf") or val == float("-inf"))
