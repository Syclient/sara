"""Unit tests verifying strict temporal causality of the full SaraForCausalLM."""

from __future__ import annotations

import pytest
import torch

from sara import SaraForCausalLM, SaraLMConfig


@pytest.mark.parametrize("cutoff_t", [0, 5, 14, 21])
def test_full_model_causality(cutoff_t: int) -> None:
    """Perturbing input_ids after token t leaves logits[:, :t+1, :] unchanged in fp32."""
    torch.manual_seed(202 + cutoff_t)
    cfg = SaraLMConfig.from_preset("asm01_tiny", chunk_size=8)
    model = SaraForCausalLM(cfg).to(dtype=torch.float32).eval()

    bsz, seq_len = 2, 24
    ids1 = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    ids2 = ids1.clone()
    ids2[:, cutoff_t + 1 :] = (ids2[:, cutoff_t + 1 :] + 137) % cfg.vocab_size

    with torch.no_grad():
        logits1 = model(ids1, use_cache=False).logits
        logits2 = model(ids2, use_cache=False).logits

    assert logits1 is not None and logits2 is not None
    torch.testing.assert_close(
        logits1[:, : cutoff_t + 1, :],
        logits2[:, : cutoff_t + 1, :],
        atol=1e-5,
        rtol=1e-5,
    )
