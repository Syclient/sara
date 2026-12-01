"""Unit tests verifying chunkwise prefill followed by recurrent step() decoding."""

from __future__ import annotations

import pytest
import torch

from sara import SaraConfig, SaraMixer


@pytest.mark.parametrize("l1,l2,chunk_size", [(64, 16, 64), (50, 25, 16), (5, 10, 64)])
def test_prefill_then_decode_matches_reference(
    l1: int, l2: int, chunk_size: int
) -> None:
    """Chunkwise prefill of L1 tokens then step() for L2 tokens equals full reference over L1+L2."""
    torch.manual_seed(8000 + l1 * 7 + l2)
    cfg = SaraConfig(
        d_model=64,
        expand=2,
        n_heads=4,
        k=4,
        nb=8,
        d_conv=4,
        chunk_size=chunk_size,
        use_chunkwise=True,
    )
    mixer = SaraMixer(cfg).to(dtype=torch.float32).eval()

    bsz = 2
    x_full = torch.randn(bsz, l1 + l2, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        # Full reference forward over L1 + L2
        y_ref, state_ref = mixer.forward_reference(x_full, return_state=True)

        # Chunkwise prefill over first L1 tokens
        y_prefill, state = mixer.forward(x_full[:, :l1, :], return_state=True)

        # Single-token step() decoding over remaining L2 tokens
        decode_outputs = []
        for t in range(l1, l1 + l2):
            y_t, state = mixer.step(x_full[:, t, :], state)
            decode_outputs.append(y_t)
        y_decode = torch.stack(decode_outputs, dim=1)

        y_combined = torch.cat([y_prefill, y_decode], dim=1)

    torch.testing.assert_close(y_combined, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state.working, state_ref.working, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state.episodic, state_ref.episodic, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        state.conv_cache, state_ref.conv_cache, atol=1e-4, rtol=1e-4
    )
