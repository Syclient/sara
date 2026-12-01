"""Unit tests verifying that recurrent inference state size is O(1) in sequence length L."""

from __future__ import annotations

import torch

from sara import SaraConfig, SaraMixer


def test_state_memory_does_not_grow_with_sequence_length() -> None:
    """Verify state shapes, element counts, and byte footprints are identical across L."""
    torch.manual_seed(909)
    cfg = SaraConfig(d_model=128, expand=2, n_heads=8, k=4, nb=8, d_conv=4)
    mixer = SaraMixer(cfg).eval()

    bsz = 2
    init_state = mixer.init_state(bsz)
    expected_bytes = init_state.num_bytes()
    expected_working_shape = (bsz, cfg.n_heads, cfg.d_state, cfg.d_head)
    expected_episodic_shape = (bsz, cfg.n_heads, cfg.d_state, cfg.d_head)
    expected_conv_shape = (bsz, cfg.d_inner, cfg.d_conv - 1)

    with torch.no_grad():
        for seq_len in [1, 8, 64, 512]:
            x = torch.randn(bsz, seq_len, cfg.d_model)
            _, state = mixer(x, return_state=True)

            assert state.working.shape == expected_working_shape
            assert state.episodic.shape == expected_episodic_shape
            assert state.conv_cache.shape == expected_conv_shape
            assert state.num_bytes() == expected_bytes

        # Also verify across 200 sequential single-token step() calls
        step_state = init_state
        x_t = torch.randn(bsz, cfg.d_model)
        for _ in range(200):
            _, step_state = mixer.step(x_t, step_state)
            assert step_state.num_bytes() == expected_bytes
            assert step_state.working.shape == expected_working_shape
            assert step_state.episodic.shape == expected_episodic_shape
            assert step_state.conv_cache.shape == expected_conv_shape
