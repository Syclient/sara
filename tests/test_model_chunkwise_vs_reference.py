"""Unit tests comparing full-model chunkwise logits vs reference loop logits."""

from __future__ import annotations

import copy
import pytest
import torch

from sara import SaraForCausalLM, SaraLMConfig


@pytest.mark.parametrize("seq_len,chunk_size", [(17, 8), (64, 16), (95, 32)])
def test_full_model_chunkwise_matches_reference(
    seq_len: int, chunk_size: int
) -> None:
    """Full-model logits and cache states match between chunkwise and reference (fp32, atol 1e-4)."""
    torch.manual_seed(303 + seq_len)
    cfg_chk = SaraLMConfig.from_preset(
        "asm01_tiny", use_chunkwise=True, chunk_size=chunk_size
    )
    model_chk = SaraForCausalLM(cfg_chk).to(dtype=torch.float32).eval()

    model_ref = copy.deepcopy(model_chk)
    model_ref.config.use_chunkwise = False
    for block in model_ref.model.layers:
        block.mixer.config.use_chunkwise = False

    input_ids = torch.randint(0, cfg_chk.vocab_size, (2, seq_len))

    with torch.no_grad():
        out_chk = model_chk(input_ids, use_cache=True)
        out_ref = model_ref(input_ids, use_cache=True)

    assert out_chk.logits is not None and out_ref.logits is not None
    torch.testing.assert_close(out_chk.logits, out_ref.logits, atol=1e-4, rtol=1e-4)

    assert out_chk.cache is not None and out_ref.cache is not None
    for idx in range(cfg_chk.n_layers):
        s_chk = out_chk.cache[idx]
        s_ref = out_ref.cache[idx]
        assert s_chk is not None and s_ref is not None
        torch.testing.assert_close(s_chk.working, s_ref.working, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(s_chk.episodic, s_ref.episodic, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            s_chk.conv_cache, s_ref.conv_cache, atol=1e-4, rtol=1e-4
        )
