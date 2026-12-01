"""Unit tests comparing looped step() execution against forward()."""

from __future__ import annotations

import torch

from sara import SaraConfig, SaraMixer


def test_step_loop_matches_forward_zero_init() -> None:
    """Looped step() from zero state must equal forward() within atol=1e-5 in fp32."""
    torch.manual_seed(303)
    cfg = SaraConfig(d_model=128, expand=2, n_heads=8, k=4, nb=8, d_conv=4)
    mixer = SaraMixer(cfg).to(dtype=torch.float32).eval()

    bsz, seq_len = 3, 32
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        y_forward, state_forward = mixer(x, return_state=True)

        state_step = mixer.init_state(bsz, device=x.device, dtype=x.dtype)
        step_outputs = []
        for t in range(seq_len):
            y_t, state_step = mixer.step(x[:, t, :], state_step)
            step_outputs.append(y_t)
        y_step = torch.stack(step_outputs, dim=1)

    torch.testing.assert_close(y_step, y_forward, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        state_step.working, state_forward.working, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        state_step.episodic, state_forward.episodic, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        state_step.conv_cache, state_forward.conv_cache, atol=1e-5, rtol=1e-5
    )


def test_chunked_forward_continuation_matches_full_forward() -> None:
    """Splitting a sequence into two chunks and passing state must match full forward()."""
    torch.manual_seed(404)
    cfg = SaraConfig(d_model=64, expand=2, n_heads=4, k=4, nb=6, d_conv=4)
    mixer = SaraMixer(cfg).to(dtype=torch.float32).eval()

    bsz, seq_len, split = 2, 25, 11
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        y_full, state_full = mixer(x, return_state=True)
        y_part1, state_mid = mixer(x[:, :split, :], return_state=True)
        y_part2, state_part2 = mixer(
            x[:, split:, :], state=state_mid, return_state=True
        )
        y_cat = torch.cat([y_part1, y_part2], dim=1)

    torch.testing.assert_close(y_cat, y_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        state_part2.working, state_full.working, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        state_part2.episodic, state_full.episodic, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        state_part2.conv_cache, state_full.conv_cache, atol=1e-5, rtol=1e-5
    )
