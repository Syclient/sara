"""Unit tests verifying weight initialization scales and initial cross-entropy loss ~ ln(vocab)."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from sara import SaraForCausalLM, SaraLMConfig


def test_initial_loss_near_ln_vocab_and_special_inits_preserved() -> None:
    """Initial cross-entropy loss must be within 10% of ln(vocab_size) and mixer inits preserved."""
    torch.manual_seed(808)
    cfg = SaraLMConfig.from_preset("asm01_tiny")
    model = SaraForCausalLM(cfg).to(dtype=torch.float32).eval()

    bsz, seq_len = 4, 32
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))

    with torch.no_grad():
        out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        assert out.loss is not None
        init_loss = out.loss.item()

    expected_loss = math.log(cfg.vocab_size)
    rel_err = abs(init_loss - expected_loss) / expected_loss
    assert rel_err <= 0.10, (
        f"Initial loss {init_loss:.4f} differs from ln({cfg.vocab_size})={expected_loss:.4f} by {rel_err:.2%}"
    )

    # Verify residual output projection scaling 0.02 / sqrt(2 * n_layers)
    expected_res_std = cfg.initializer_range / math.sqrt(2.0 * cfg.n_layers)
    out_proj_std = model.model.layers[0].mixer.out_proj.weight.std().item()
    down_proj_std = model.model.layers[0].mlp.down_proj.weight.std().item()
    assert 0.7 * expected_res_std <= out_proj_std <= 1.3 * expected_res_std
    assert 0.7 * expected_res_std <= down_proj_std <= 1.3 * expected_res_std

    # Verify mixer special initializations (half-life biases & episodic gate bias) were NOT overwritten
    mixer0 = model.model.layers[0].mixer
    hl_w = math.log(2.0) / F.softplus(mixer0.bias_alpha_w)
    hl_e = math.log(2.0) / F.softplus(mixer0.bias_alpha_e)
    assert torch.isclose(hl_w.min(), torch.tensor(16.0), rtol=1e-4)
    assert torch.isclose(hl_w.max(), torch.tensor(64.0), rtol=1e-4)
    assert torch.isclose(hl_e.min(), torch.tensor(2048.0), rtol=1e-4)
    assert torch.isclose(hl_e.max(), torch.tensor(8192.0), rtol=1e-4)
    assert torch.all(mixer0.bias_g_e == cfg.episodic_gate_bias_init)
