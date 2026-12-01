"""Baselines for SARA: Mamba-2 reference, decoder-only Transformer, and parameter/state matching utilities."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence
import torch
import torch.nn as nn

from sara.baselines.mamba2_ref import (
    Mamba2Block,
    Mamba2Config,
    Mamba2ForCausalLM,
    Mamba2Mixer,
    Mamba2State,
    count_params as mamba2_count_params,
    mamba2_state_bytes,
)
from sara.baselines.gla_ref import (
    GLABlock,
    GLAConfig,
    GLAForCausalLM,
    GLAMixer,
    GLAOutput,
    gla_state_bytes,
)
from sara.baselines.transformer_baseline import (
    CausalSelfAttention,
    TransformerBlock,
    TransformerConfig,
    TransformerForCausalLM,
    count_params as transformer_count_params,
    transformer_state_bytes,
)
from sara.cache import SaraCache
from sara.configuration_sara import SaraLMConfig
from sara.modeling_sara import SaraForCausalLM


def count_params(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def state_bytes(model: nn.Module, seq_len: int = 128, dtype_bytes: int = 4) -> int:
    """Calculate inference state memory in bytes held per sequence at sequence length `seq_len`.

    Accounting:
      - SARA: Fixed O(1) recurrent state across all layers in float32.
        state_bytes = n_layers * dtype_bytes * (2 * H * (nb * k) * P + D_inner * (d_conv - 1)).
      - Mamba-2: Fixed O(1) recurrent state across all layers in float32.
        state_bytes = n_layers * dtype_bytes * (H * d_state * P + D_inner * (d_conv - 1)).
      - Transformer: Linear O(L) KV cache across all layers in float32.
        state_bytes(L) = n_layers * dtype_bytes * (2 * L * H * P).

    Args:
        model: Model instance (SaraForCausalLM, Mamba2ForCausalLM, or TransformerForCausalLM).
        seq_len: Sequence length L (relevant for Transformer KV cache).
        dtype_bytes: Bytes per element (default 4 for float32).

    Returns:
        Exact memory held in bytes per sequence.
    """
    if isinstance(model, SaraForCausalLM):
        cfg = model.config
        p = cfg.d_head
        h = cfg.n_heads
        n = cfg.nb * cfg.k
        d_inner = getattr(cfg, "d_inner", h * p)
        d_conv = cfg.d_conv
        per_layer = (2 * h * n * p) + (d_inner * (d_conv - 1))
        total = cfg.n_layers * per_layer * dtype_bytes
        # Hybrid local-attention layers additionally hold an O(W) fixed KV window.
        hybrid_layers = tuple(getattr(cfg, "hybrid_local_attn_layers", ()) or ())
        if hybrid_layers:
            window = int(getattr(cfg, "local_attn_window", 0))
            attn_head_dim = cfg.d_model // cfg.n_heads
            total += len(hybrid_layers) * 2 * cfg.n_heads * window * attn_head_dim * dtype_bytes
        return int(total)

    if isinstance(model, Mamba2ForCausalLM):
        return mamba2_state_bytes(model, seq_len=seq_len, dtype_bytes=dtype_bytes)

    if isinstance(model, GLAForCausalLM):
        return gla_state_bytes(model, seq_len=seq_len, dtype_bytes=dtype_bytes)

    if isinstance(model, TransformerForCausalLM):
        return transformer_state_bytes(model, seq_len=seq_len, dtype_bytes=dtype_bytes)

    raise TypeError(f"Unsupported model type for state_bytes: {type(model).__name__}")


def match_parameters(
    sara_model: SaraForCausalLM,
    baseline_type: Literal["mamba2", "transformer"],
    tolerance: float = 0.03,
) -> nn.Module:
    """Instantiate a baseline model matching total parameter count of `sara_model` within `tolerance`.

    Searches across candidate `d_model` and `mlp_ratio` adjustments while keeping
    `n_layers`, `vocab_size`, and attention head divisibility valid.

    Args:
        sara_model: Reference `SaraForCausalLM` model.
        baseline_type: `'mamba2'` or `'transformer'`.
        tolerance: Maximum relative parameter discrepancy (default 0.03 = 3%).

    Returns:
        Parameter-matched baseline model instance.
    """
    target_params = count_params(sara_model)
    sara_cfg = sara_model.config

    best_model: nn.Module | None = None
    best_diff: float = float("inf")

    if baseline_type == "mamba2":
        # Candidate search for Mamba-2: match state_bytes to SARA by setting d_state ~ 2 * (nb * k)
        target_d_state = 2 * (sara_cfg.nb * sara_cfg.k)
        step_h = sara_cfg.n_heads
        base_dm = sara_cfg.d_model
        candidates_d_model = sorted(list({
            d for d in [
                base_dm, base_dm - 2 * step_h, base_dm - step_h,
                base_dm + step_h, base_dm + 2 * step_h, base_dm + 4 * step_h,
                base_dm + 6 * step_h
            ] if d > 0 and d % step_h == 0
        }))
        candidates_mlp_ratio = [sara_cfg.mlp_ratio, 2.0, 2.2, 2.4, 2.6666666666666665, 2.8, 3.0, 3.2]

        for d_m in candidates_d_model:
            for r in candidates_mlp_ratio:
                cfg = Mamba2Config(
                    d_model=d_m,
                    n_heads=sara_cfg.n_heads,
                    d_state=target_d_state,
                    d_conv=sara_cfg.d_conv,
                    vocab_size=sara_cfg.vocab_size,
                    n_layers=sara_cfg.n_layers,
                    use_mlp=sara_cfg.use_mlp,
                    mlp_ratio=r,
                    rms_norm_eps=sara_cfg.rms_norm_eps,
                    tie_word_embeddings=sara_cfg.tie_word_embeddings,
                )
                cand = Mamba2ForCausalLM(cfg)
                p = count_params(cand)
                rel_diff = abs(p - target_params) / target_params
                if rel_diff < best_diff:
                    best_diff = rel_diff
                    best_model = cand
                if rel_diff <= tolerance:
                    return cand

    elif baseline_type == "transformer":
        step_h = sara_cfg.n_heads
        base_dm = sara_cfg.d_model
        candidates_d_model = sorted(list({
            d for d in [
                base_dm, base_dm - 2 * step_h, base_dm - step_h,
                base_dm + step_h, base_dm + 2 * step_h, base_dm + 3 * step_h,
                base_dm + 4 * step_h, base_dm + 6 * step_h, base_dm + 8 * step_h,
                base_dm + 10 * step_h, base_dm + 12 * step_h
            ] if d > 0 and d % step_h == 0
        }))
        candidates_mlp_ratio = [sara_cfg.mlp_ratio, 2.0, 2.2, 2.4, 2.6666666666666665, 2.8, 3.0, 3.2]

        for d_m in candidates_d_model:
            for r in candidates_mlp_ratio:
                cfg = TransformerConfig(
                    d_model=d_m,
                    n_heads=sara_cfg.n_heads,
                    vocab_size=sara_cfg.vocab_size,
                    n_layers=sara_cfg.n_layers,
                    use_mlp=sara_cfg.use_mlp,
                    mlp_ratio=r,
                    rms_norm_eps=sara_cfg.rms_norm_eps,
                    tie_word_embeddings=sara_cfg.tie_word_embeddings,
                )
                cand = TransformerForCausalLM(cfg)
                p = count_params(cand)
                rel_diff = abs(p - target_params) / target_params
                if rel_diff < best_diff:
                    best_diff = rel_diff
                    best_model = cand
                if rel_diff <= tolerance:
                    return cand
    else:
        raise ValueError(f"Unknown baseline_type: {baseline_type}")

    if best_model is None or best_diff > tolerance:
        raise RuntimeError(
            f"Could not match parameters for {baseline_type} within tolerance {tolerance:.1%}. "
            f"Best relative difference was {best_diff:.2%} (target: {target_params:,}, "
            f"candidate: {count_params(best_model) if best_model else 0:,})"
        )
    return best_model


def match_gla_to_sara(
    sara_model: SaraForCausalLM,
    tolerance: float = 0.03,
    mlp_ratio_candidates: Sequence[float] = (0.9, 1.5, 2.0, 2.4, 8.0 / 3.0, 3.2),
) -> GLAConfig:
    """Return a `GLAConfig` whose parameter count matches `sara_model` within `tolerance`.

    The GLA state dimension is fixed to ``d_state = 2 * nb * k`` so that its O(1) state
    bytes are **exactly** equal to SARA's dual-memory state, then the MLP width is chosen
    to land the parameter count inside the tolerance.

    Args:
        sara_model: Reference `SaraForCausalLM`.
        tolerance: Maximum relative parameter discrepancy (default 3%).
        mlp_ratio_candidates: MLP widths to try, in preference order.

    Returns:
        The best `GLAConfig` found.

    Raises:
        RuntimeError: If no candidate satisfies `tolerance`.
    """
    cfg = sara_model.config
    target = count_params(sara_model)
    d_state = 2 * int(cfg.nb) * int(cfg.k)
    best: tuple[float, GLAConfig | None] = (float("inf"), None)

    for ratio in mlp_ratio_candidates:
        candidate = GLAConfig(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            expand=cfg.expand,
            n_heads=cfg.n_heads,
            d_state=d_state,
            n_layers=cfg.n_layers,
            d_conv=cfg.d_conv,
            half_life_range=(float(cfg.working_half_life_range[0]), float(cfg.working_half_life_range[1])),
            use_output_gate=True,
            use_mlp=bool(cfg.use_mlp),
            mlp_ratio=float(ratio),
            rms_norm_eps=cfg.rms_norm_eps,
            tie_word_embeddings=cfg.tie_word_embeddings,
        )
        params = count_params(GLAForCausalLM(candidate))
        diff = abs(params - target) / target
        if diff < best[0]:
            best = (diff, candidate)
        if diff <= tolerance:
            return candidate

    if best[1] is None or best[0] > tolerance:
        raise RuntimeError(
            f"Could not match GLA parameters to SARA within {tolerance:.1%} "
            f"(best relative difference {best[0]:.2%})"
        )
    return best[1]


__all__ = [
    "Mamba2Config",
    "Mamba2Mixer",
    "Mamba2Block",
    "Mamba2ForCausalLM",
    "Mamba2State",
    "TransformerConfig",
    "CausalSelfAttention",
    "TransformerBlock",
    "TransformerForCausalLM",
    "GLAConfig",
    "GLAMixer",
    "GLABlock",
    "GLAForCausalLM",
    "GLAOutput",
    "gla_state_bytes",
    "count_params",
    "state_bytes",
    "match_parameters",
    "match_gla_to_sara",
]
