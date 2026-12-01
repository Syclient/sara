"""Decoder-only causal Transformer baseline with RoPE, pre-norm RMSNorm, and SwiGLU MLP."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput


@dataclass
class TransformerConfig:
    """Configuration for decoder-only causal Transformer baseline."""

    d_model: int = 128
    n_heads: int = 4
    d_head: int | None = None
    vocab_size: int = 512
    n_layers: int = 2
    use_mlp: bool = True
    mlp_ratio: float = 8 / 3
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    bias: bool = False
    max_seq_len: int = 4096
    rope_base: float = 10000.0
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.d_head is None:
            if self.d_model % self.n_heads != 0:
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
                )
            self.d_head = self.d_model // self.n_heads

    @property
    def mlp_intermediate_size(self) -> int:
        raw = round(self.mlp_ratio * self.d_model)
        rounded = 64 * ((raw + 32) // 64)
        return max(64, rounded)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, L, P); cos, sin: (L, P) -> (1, 1, L, P)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and KV-caching support."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = config.d_head

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        self.out_proj._sara_residual_scale = True  # type: ignore[attr-defined]

        self.rotary_emb = RotaryEmbedding(
            self.d_head, max_seq_len=config.max_seq_len, base=config.rope_base
        )

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        offset = past_key_value[0].shape[2] if past_key_value is not None else 0
        total_len = offset + seq_len
        cos, sin = self.rotary_emb(total_len, device=x.device)
        cos = cos[offset : offset + seq_len]
        sin = sin[offset : offset + seq_len]

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)

        new_kv = (k, v) if use_cache else None

        # Scaled dot-product attention
        is_causal = (seq_len > 1) and (past_key_value is None)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        out = self.out_proj(out)

        if use_cache:
            assert new_kv is not None
            return out, new_kv
        return out


class TransformerBlock(nn.Module):
    """Pre-norm residual block for decoder-only causal Transformer."""

    def __init__(self, config: TransformerConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attn_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)

        self.use_mlp = config.use_mlp
        if self.use_mlp:
            self.mlp_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
            d_mlp = config.mlp_intermediate_size
            self.gate_proj = nn.Linear(config.d_model, d_mlp, bias=config.bias)
            self.up_proj = nn.Linear(config.d_model, d_mlp, bias=config.bias)
            self.down_proj = nn.Linear(d_mlp, config.d_model, bias=config.bias)
            self.down_proj._sara_residual_scale = True  # type: ignore[attr-defined]
        else:
            self.mlp_norm = None
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        normed_x = self.attn_norm(x)
        if use_cache:
            attn_out, new_kv = self.attn(normed_x, past_key_value=past_key_value, use_cache=True)
        else:
            attn_out = self.attn(normed_x, past_key_value=past_key_value, use_cache=False)
            new_kv = None

        h = x + attn_out
        if self.use_mlp and self.mlp_norm is not None and self.gate_proj is not None and self.up_proj is not None and self.down_proj is not None:
            normed_h = self.mlp_norm(h)
            mlp_out = self.down_proj(F.silu(self.gate_proj(normed_h)) * self.up_proj(normed_h))
            y = h + mlp_out
        else:
            y = h

        if use_cache:
            assert new_kv is not None
            return y, new_kv
        return y


class TransformerForCausalLM(nn.Module):
    """Decoder-only causal Transformer with tied embeddings."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.initializer_range
        res_scale = 1.0 / math.sqrt(2.0 * max(self.config.n_layers, 1))
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Linear):
                target_std = std * res_scale if getattr(m, "_sara_residual_scale", False) else std
                nn.init.normal_(m.weight, mean=0.0, std=target_std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> ModelOutput:
        hidden_states = self.embed_tokens(input_ids)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for idx, layer in enumerate(self.layers):
            layer_kv = past_key_values[idx] if past_key_values is not None else None
            if use_cache:
                hidden_states, next_kv = layer(hidden_states, past_key_value=layer_kv, use_cache=True)
                new_kvs.append(next_kv)
            else:
                hidden_states = layer(hidden_states, past_key_value=layer_kv, use_cache=False)

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return ModelOutput(
            loss=loss,
            logits=logits,
            past_key_values=new_kvs if use_cache else None,
        )


def count_params(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def transformer_state_bytes(model: TransformerForCausalLM, seq_len: int, dtype_bytes: int = 4) -> int:
    """Calculate KV cache inference memory in bytes held per sequence at sequence length `seq_len`.

    Formula:
        state_bytes(L) = n_layers * 2 * seq_len * n_heads * d_head * dtype_bytes
    """
    cfg = model.config
    per_layer = 2 * seq_len * cfg.n_heads * cfg.d_head
    return int(cfg.n_layers * per_layer * dtype_bytes)
