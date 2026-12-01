"""Test AdamW parameter groups and learning rate multipliers according to the design notes."""

from __future__ import annotations

import torch
import torch.nn as nn

from sara.configuration_sara import SaraLMConfig
from sara.modeling_sara import SaraForCausalLM
from sara.train.trainer import create_param_groups


def test_param_groups_coverage_and_exclusion_rules() -> None:
    """Verify that every parameter is in exactly one group and no-decay rules match spec."""
    cfg = SaraLMConfig.from_preset("asm01_tiny")
    model = SaraForCausalLM(cfg)

    lr_mult = {
        "*cayley_m_*": 0.5,
        "*mixer.out_proj.weight": 2.0,
    }
    groups = create_param_groups(model, weight_decay=0.1, lr_mult=lr_mult)

    # 1. Check parameter count and uniqueness
    all_model_params = [p for p in model.parameters() if p.requires_grad]
    group_params = []
    for g in groups:
        group_params.extend(g["params"])

    assert len(group_params) == len(all_model_params), "Mismatch in total parameter count"
    assert len(set(id(p) for p in group_params)) == len(all_model_params), (
        "Parameters duplicated across groups"
    )

    # Map each param ID to (weight_decay, lr_mult)
    param_lookup: dict[int, tuple[float, float]] = {}
    for g in groups:
        for p in g["params"]:
            param_lookup[id(p)] = (g["weight_decay"], g["lr_mult"])

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd, mult = param_lookup[id(param)]

        # (a) Every 1-D parameter must have weight_decay == 0
        if param.ndim <= 1:
            assert wd == 0.0, f"1-D parameter '{name}' has weight decay {wd} != 0.0"

        # (b) All RMSNorm weights must have weight_decay == 0
        if "norm.weight" in name or "norm" in name:
            assert wd == 0.0, f"RMSNorm weight '{name}' has weight decay {wd} != 0.0"

        # (c) Special SSM parameters: cayley_m_*, bias_alpha_*, bias_g_e, d_skip
        if any(k in name for k in ("cayley_m_w", "cayley_m_e", "bias_alpha_w", "bias_alpha_e", "bias_g_e", "d_skip")):
            assert wd == 0.0, f"SSM special parameter '{name}' has weight decay {wd} != 0.0"

        # (d) Embeddings and tied lm_head must have weight_decay == 0
        if "embed_tokens.weight" in name or name.endswith("lm_head.weight"):
            assert wd == 0.0, f"Embedding '{name}' has weight decay {wd} != 0.0"

        # Projection and MLP 2D weight matrices must have weight_decay == 0.1
        if (
            param.ndim == 2
            and not ("embed_tokens" in name or "lm_head" in name)
            and not any(k in name for k in ("bias", "norm"))
        ):
            assert wd == 0.1, f"Projection weight '{name}' should have weight decay 0.1, got {wd}"

        # Check pattern-based multipliers
        if "cayley_m_" in name:
            assert mult == 0.5, f"Expected multiplier 0.5 for '{name}', got {mult}"
        elif "mixer.out_proj.weight" in name:
            assert mult == 2.0, f"Expected multiplier 2.0 for '{name}', got {mult}"
        else:
            assert mult == 1.0, f"Expected default multiplier 1.0 for '{name}', got {mult}"
