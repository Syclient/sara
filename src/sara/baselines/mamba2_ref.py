"""Pure-PyTorch reference implementation of Mamba-2 / SSD mixer and causal language model.

This module provides a pure-PyTorch baseline of Mamba-2 that requires no custom CUDA
kernels or `mamba_ssm` dependency, running identically on Windows and Linux.
The outer architecture (token embeddings, RMSNorm pre-norm residual, short causal conv1d,
SwiGLU MLP, tied LM head) matches SARA exactly so the only difference is the mixer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from sara.utils import init_half_life_bias


@dataclass
class Mamba2Config:
    """Configuration for Mamba-2 pure-PyTorch baseline."""

    d_model: int = 128
    d_inner: int | None = None
    n_heads: int = 4
    d_head: int | None = None
    d_state: int = 64  # N_mamba state size per head
    d_conv: int = 4
    vocab_size: int = 512
    n_layers: int = 2
    use_mlp: bool = True
    mlp_ratio: float = 8 / 3
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    bias: bool = False
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.d_inner is None:
            if self.d_head is not None:
                self.d_inner = self.n_heads * self.d_head
            else:
                self.d_inner = 2 * self.d_model
        if self.d_head is None:
            if self.d_inner % self.n_heads != 0:
                raise ValueError(
                    f"d_inner ({self.d_inner}) must be divisible by n_heads ({self.n_heads})"
                )
            self.d_head = self.d_inner // self.n_heads
        assert self.d_inner == self.n_heads * self.d_head

    @property
    def mlp_intermediate_size(self) -> int:
        raw = round(self.mlp_ratio * self.d_model)
        rounded = 64 * ((raw + 32) // 64)
        return max(64, rounded)


@dataclass
class Mamba2State:
    """Inference state container for Mamba-2."""

    ssm_state: torch.Tensor  # (B, H, d_state, P)
    conv_cache: torch.Tensor  # (B, D_inner, d_conv - 1)

    @classmethod
    def zeros(
        cls,
        config: Mamba2Config,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> Mamba2State:
        p = config.d_head or (config.d_inner // config.n_heads)
        ssm = torch.zeros(
            (batch_size, config.n_heads, config.d_state, p),
            device=device,
            dtype=dtype,
        )
        conv = torch.zeros(
            (batch_size, config.d_inner, config.d_conv - 1),
            device=device,
            dtype=dtype,
        )
        return cls(ssm_state=ssm, conv_cache=conv)


class Mamba2Mixer(nn.Module):
    """Mamba-2 state-space mixer in pure PyTorch with scalar-per-head decay.

    Recurrence:
        S_t = alpha_t * S_{t-1} + B_t x_t^T   (S_t in R^{d_state x P} per head)
        y_t = C_t^T S_t + D * x_t             (x_t = u_t in R^P per head)
    """

    def __init__(self, config: Mamba2Config) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.d_inner = config.d_inner
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.d_state = config.d_state
        self.d_conv = config.d_conv

        # Fused in-projection: u_pre (D_inner), z (D_inner), B (H * d_state), C (H * d_state), alpha_logits (H)
        self.in_proj_dim = 2 * self.d_inner + 2 * self.n_heads * self.d_state + self.n_heads
        self.in_proj = nn.Linear(self.d_model, self.in_proj_dim, bias=config.bias)
        self.in_proj._no_reinit = True  # type: ignore[attr-defined]
        # Initialize alpha projection rows with small std so initial half-life follows bias_alpha
        with torch.no_grad():
            self.in_proj.weight[-self.n_heads :, :].normal_(0.0, 0.02)

        # Per-head log-uniform half-life bias in [2, 16] tokens (matched to single-scale working horizon)
        self.bias_alpha = nn.Parameter(
            init_half_life_bias(self.n_heads, 1, (2.0, 16.0)).squeeze(-1)
        )

        # Depthwise 1D conv on pre-SSM branch
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=0,
            bias=config.bias,
        )
        self.conv1d._no_reinit = True  # type: ignore[attr-defined]

        # Skip connection D per head
        self.d_skip = nn.Parameter(torch.ones(self.n_heads))

        # Output RMSNorm and projection
        self.out_norm = nn.RMSNorm(self.d_inner, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=config.bias)
        self.out_proj._sara_residual_scale = True  # type: ignore[attr-defined]

    def _conv_forward(
        self, u_pre: torch.Tensor, conv_cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = u_pre.shape
        if conv_cache is None:
            conv_cache = torch.zeros(
                (bsz, self.d_inner, self.d_conv - 1),
                device=u_pre.device,
                dtype=u_pre.dtype,
            )
        u_conv_in = torch.cat([conv_cache, u_pre.transpose(1, 2)], dim=-1)
        new_conv_cache = u_conv_in[:, :, - (self.d_conv - 1) :].contiguous()
        u_conv_out = self.conv1d(u_conv_in)[:, :, :seq_len].transpose(1, 2)
        return F.silu(u_conv_out), new_conv_cache

    def forward(
        self,
        x: torch.Tensor,
        state: Mamba2State | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, Mamba2State]:
        bsz, seq_len, _ = x.shape
        proj = self.in_proj(x)

        u_pre = proj[:, :, : self.d_inner]
        z = proj[:, :, self.d_inner : 2 * self.d_inner]
        offset = 2 * self.d_inner
        b_raw = proj[:, :, offset : offset + self.n_heads * self.d_state].reshape(
            bsz, seq_len, self.n_heads, self.d_state
        )
        offset += self.n_heads * self.d_state
        c_raw = proj[:, :, offset : offset + self.n_heads * self.d_state].reshape(
            bsz, seq_len, self.n_heads, self.d_state
        )
        offset += self.n_heads * self.d_state
        alpha_logits = proj[:, :, offset : offset + self.n_heads]  # (B, L, H)

        # 1D causal convolution
        conv_cache = state.conv_cache if state is not None else None
        u, new_conv_cache = self._conv_forward(u_pre, conv_cache=conv_cache)
        u_heads = u.reshape(bsz, seq_len, self.n_heads, self.d_head)  # (B, L, H, P)

        # Scalar decay per head in (0, 1) with Mamba-2 style log-uniform half-life bias
        log_alpha = -F.softplus(alpha_logits.float() + self.bias_alpha.view(1, 1, self.n_heads))
        alpha = torch.exp(log_alpha)  # (B, L, H)

        if state is None and not return_state:
            # Exact State Space Dual (SSD) vectorized causal scan in float32
            # L_cum[b, h, t] = sum_{r=0}^t log_alpha[b, r, h]
            l_cum = torch.cumsum(log_alpha.transpose(1, 2), dim=-1)  # (B, H, L)
            diff = l_cum.unsqueeze(-1) - l_cum.unsqueeze(-2)  # (B, H, L, L)
            causal_mask = torch.tril(
                torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool)
            )
            diff = diff.masked_fill(~causal_mask, float("-inf"))
            decay_mat = torch.exp(diff)  # (B, H, L, L)

            c_bhln = c_raw.float().permute(0, 2, 1, 3)  # (B, H, L, d_state)
            b_bhln = b_raw.float().permute(0, 2, 1, 3)  # (B, H, L, d_state)
            cb = torch.matmul(c_bhln, b_bhln.transpose(-1, -2))  # (B, H, L, L)
            m_mat = cb * decay_mat  # (B, H, L, L)

            x_bhlp = u_heads.float().permute(0, 2, 1, 3)  # (B, H, L, P)
            y_bhlp = torch.matmul(m_mat, x_bhlp) + self.d_skip.view(1, self.n_heads, 1, 1) * x_bhlp
            y_ssm = y_bhlp.permute(0, 2, 1, 3).to(dtype=x.dtype).reshape(bsz, seq_len, self.d_inner)
            normed = self.out_norm(y_ssm * F.silu(z))
            return self.out_proj(normed)

        # Recurrent scan over sequence (computed in fp32 for stability when state is used/returned)
        s_cur = (
            state.ssm_state.float().clone()
            if state is not None
            else torch.zeros(
                (bsz, self.n_heads, self.d_state, self.d_head),
                device=x.device,
                dtype=torch.float32,
            )
        )

        y_list: list[torch.Tensor] = []
        d_skip = self.d_skip.view(1, self.n_heads, 1)

        for t in range(seq_len):
            a_t = alpha[:, t, :].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            b_t = b_raw[:, t, :, :].float().unsqueeze(-1)  # (B, H, d_state, 1)
            x_t = u_heads[:, t, :, :].float().unsqueeze(-2)  # (B, H, 1, P)
            c_t = c_raw[:, t, :, :].float().unsqueeze(-2)  # (B, H, 1, d_state)

            s_cur = a_t * s_cur + (b_t @ x_t)  # (B, H, d_state, P)
            y_t = (c_t @ s_cur).squeeze(-2) + d_skip * u_heads[:, t, :, :].float()  # (B, H, P)
            y_list.append(y_t.to(dtype=x.dtype))

        y_ssm = torch.stack(y_list, dim=1).reshape(bsz, seq_len, self.d_inner)
        normed = self.out_norm(y_ssm * F.silu(z))
        out = self.out_proj(normed)

        if return_state:
            new_state = Mamba2State(ssm_state=s_cur, conv_cache=new_conv_cache)
            return out, new_state
        return out


class Mamba2Block(nn.Module):
    """Pre-norm residual block for Mamba-2."""

    def __init__(self, config: Mamba2Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.mixer_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mixer = Mamba2Mixer(config)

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
        state: Mamba2State | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, Mamba2State]:
        normed_x = self.mixer_norm(x)
        if return_state:
            mixer_out, new_state = self.mixer(normed_x, state=state, return_state=True)
        else:
            mixer_out = self.mixer(normed_x, state=state, return_state=False)
            new_state = None

        h = x + mixer_out
        if self.use_mlp and self.mlp_norm is not None and self.gate_proj is not None and self.up_proj is not None and self.down_proj is not None:
            normed_h = self.mlp_norm(h)
            mlp_out = self.down_proj(F.silu(self.gate_proj(normed_h)) * self.up_proj(normed_h))
            y = h + mlp_out
        else:
            y = h

        if return_state:
            assert new_state is not None
            return y, new_state
        return y


class Mamba2ForCausalLM(nn.Module):
    """Mamba-2 pure-PyTorch causal language model with tied embeddings."""

    def __init__(self, config: Mamba2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [Mamba2Block(config, layer_idx=i) for i in range(config.n_layers)]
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
            if getattr(m, "_no_reinit", False):
                continue
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Linear):
                target_std = std * res_scale if getattr(m, "_sara_residual_scale", False) else std
                nn.init.normal_(m.weight, mean=0.0, std=target_std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        states: list[Mamba2State] | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> ModelOutput:
        hidden_states = self.embed_tokens(input_ids)
        new_states: list[Mamba2State] = []

        for idx, layer in enumerate(self.layers):
            layer_state = states[idx] if states is not None else None
            if use_cache:
                hidden_states, next_s = layer(hidden_states, state=layer_state, return_state=True)
                new_states.append(next_s)
            else:
                hidden_states = layer(hidden_states, state=layer_state, return_state=False)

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
            past_key_values=new_states if use_cache else None,
        )


def count_params(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mamba2_state_bytes(model: Mamba2ForCausalLM, seq_len: int, dtype_bytes: int = 4) -> int:
    """Calculate inference state memory in bytes held per sequence.

    Formula:
        state_bytes = n_layers * dtype_bytes * (H * d_state * P + D_inner * (d_conv - 1))
    """
    cfg = model.config
    p = cfg.d_head or (cfg.d_inner // cfg.n_heads)
    per_layer = (cfg.n_heads * cfg.d_state * p) + (cfg.d_inner * (cfg.d_conv - 1))
    return int(cfg.n_layers * per_layer * dtype_bytes)
