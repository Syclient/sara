"""Reference Gated Linear Attention (GLA) baseline — pure PyTorch, no external kernels.

Why this file exists
--------------------
Mamba-2 is a *single scalar decay* SSM. To claim that SARA's advantage is about its
block-orthogonal / dual-memory / gated-write design rather than "beating the weakest SSM",
we need a modern fixed-memory linear-attention baseline in the same harness: same
backbone (pre-norm residual, depthwise causal conv, gated RMSNorm output), same
`state_bytes` accounting and the same evaluation code.

Implemented recurrence (per head, per token)
--------------------------------------------
    S_t = diag(alpha_t) S_{t-1} + k_t v_t^T          S in R^{d_k x d_v}
    o_t = q_t^T S_t
    y_t = o_t * sigmoid(W_g u_t)                      (GLA output gate)
    alpha_t = exp(-softplus(W_a u_t + b_a)) in (0,1)^{d_k}   (per-key-dimension decay)

The decay bias `b_a` is initialised from a half-life range exactly like SARA/Mamba-2, so
the three architectures start from the same memory horizon.

`S` is O(1) in sequence length: `H * d_k * d_v` floats per layer, plus the conv cache.
With `H=2, d_k=d_v=32, n_layers=2` this is 2,240 B per layer — **identical** to SARA and to
the state-matched Mamba-2 used throughout this repo (17,920 B total).

Two forward paths are provided:
* `forward_chunkwise` — log-domain chunked form used for training (stable, C x C masks),
* `forward_reference` — the exact token loop, used by unit tests to prove equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.utils import init_half_life_bias


@dataclass
class GLAConfig:
    """Configuration for the reference GLA model.

    Attributes:
        vocab_size: Vocabulary size.
        d_model: Model width.
        expand: Inner expansion for the conv / value stream (d_inner = expand * d_model).
        n_heads: Number of heads H.
        d_state: Per-head key dimension d_k (state rows).
        n_layers: Number of blocks.
        d_conv: Depthwise causal conv kernel size.
        half_life_range: (min, max) token half-life for decay-bias initialisation.
        use_output_gate: Whether the GLA output gate is active.
        use_mlp: Whether each block has a SwiGLU MLP.
        mlp_ratio: MLP width ratio.
        rms_norm_eps: RMSNorm epsilon.
        tie_word_embeddings: Tie input/output embeddings.
        initializer_range: Std for non-special weights.
        chunk_size: Chunk length for the chunkwise forward.
        use_skip: Per-head skip connection D (Mamba-2 style), for harness parity.
    """

    vocab_size: int = 512
    d_model: int = 64
    expand: int = 1
    n_heads: int = 2
    d_state: int = 16
    n_layers: int = 2
    d_conv: int = 4
    half_life_range: tuple[float, float] = (16.0, 64.0)
    use_output_gate: bool = True
    use_mlp: bool = True
    mlp_ratio: float = 8.0 / 3.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    initializer_range: float = 0.02
    chunk_size: int = 16
    use_skip: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.chunk_size < 2:
            raise ValueError("chunk_size must be >= 2")


def _mlp_size(d_model: int, ratio: float) -> int:
    raw = int(round(d_model * ratio))
    return max(64, ((raw + 32) // 64) * 64)


class GLAMixer(nn.Module):
    """Gated linear attention mixer with per-key-dimension decay."""

    def __init__(self, config: GLAConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.d_inner = config.expand * config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_state
        self.d_v = self.d_inner // config.n_heads
        self.d_conv = config.d_conv
        self.chunk_size = config.chunk_size

        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=self.d_conv,
                                groups=self.d_inner, bias=True)

        self.q_proj = nn.Linear(self.d_inner, self.n_heads * self.d_k, bias=False)
        self.k_proj = nn.Linear(self.d_inner, self.n_heads * self.d_k, bias=False)
        self.v_proj = nn.Linear(self.d_inner, self.n_heads * self.d_v, bias=False)
        self.decay_proj = nn.Linear(self.d_inner, self.n_heads * self.d_k, bias=False)
        self.bias_alpha = nn.Parameter(
            init_half_life_bias(self.n_heads, self.d_k, config.half_life_range)
        )

        self.gate_proj = nn.Linear(self.d_inner, self.d_inner, bias=False) if config.use_output_gate else None
        if config.use_skip:
            self.d_skip = nn.Parameter(torch.ones(self.n_heads))
        else:
            self.register_parameter("d_skip", None)

        self.rms_norm = nn.RMSNorm(self.d_inner, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

        # Natural fan-in init for the internal projections (Root Cause #5 parity with SARA).
        for module in (self.in_proj, self.conv1d, self.q_proj, self.k_proj, self.v_proj,
                       self.decay_proj, self.gate_proj):
            if module is not None:
                module._no_reinit = True  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ helpers ----

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                 torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (q, k, v, log_alpha, z, gate_input) for a full sequence."""
        bsz, seq_len, _ = x.shape
        z, u_pre = self.in_proj(x).chunk(2, dim=-1)
        u_pre_t = u_pre.transpose(1, 2)
        padded = F.pad(u_pre_t, (self.d_conv - 1, 0))
        u = F.silu(self.conv1d(padded).transpose(1, 2))  # (B, L, d_inner)

        q = self.q_proj(u).reshape(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(u).reshape(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(u).reshape(bsz, seq_len, self.n_heads, self.d_v).transpose(1, 2)
        log_alpha = -F.softplus(
            self.decay_proj(u).reshape(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            + self.bias_alpha.reshape(1, self.n_heads, 1, self.d_k)
        )
        return q, k, v, log_alpha, z, u

    def forward_chunkwise(self, x: torch.Tensor) -> torch.Tensor:
        """Log-domain chunked GLA forward (used for training)."""
        bsz, seq_len, _ = x.shape
        q, k, v, log_alpha, z, u = self._project(x)
        c = self.chunk_size
        n_chunks = math.ceil(seq_len / c)
        pad = n_chunks * c - seq_len
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, 0, 0, pad), value=0.0)  # alpha = 1 in padding

        state = torch.zeros(bsz, self.n_heads, self.d_k, self.d_v, device=x.device, dtype=q.dtype)
        outputs = []
        upper = torch.triu(torch.ones(c, c, device=x.device, dtype=torch.bool), diagonal=1)

        for idx in range(n_chunks):
            sl = slice(idx * c, (idx + 1) * c)
            q_c, k_c, v_c = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            l = torch.cumsum(log_alpha[:, :, sl], dim=2)  # (B, H, C, d_k), <= 0

            # Intra-chunk: decay[p,q,d] = exp(l_p - l_q) for p >= q, else 0.
            diff = l.unsqueeze(3) - l.unsqueeze(2)  # (B,H,C,C,d_k)
            diff = diff.masked_fill(upper.reshape(1, 1, c, c, 1), -torch.inf)
            decay = torch.exp(diff)
            score = (q_c.unsqueeze(3) * k_c.unsqueeze(2) * decay).sum(dim=-1)  # (B,H,C,C)
            o_intra = torch.matmul(score, v_c)  # (B,H,C,d_v)

            # Inter-chunk: read from the incoming state with exp(l_p) <= 1.
            q_decayed = q_c * torch.exp(l)
            o_inter = torch.einsum("bhcd,bhde->bhce", q_decayed, state)

            outputs.append(o_intra + o_inter)

            # State update: S <- exp(l_end) S + sum_q k_q exp(l_end - l_q) v_q^T
            l_end = l[:, :, -1, :]  # (B,H,d_k)
            k_hat = k_c * torch.exp(l_end.unsqueeze(2) - l)
            state = torch.exp(l_end).unsqueeze(-1) * state + torch.einsum("bhcd,bhce->bhde", k_hat, v_c)

        y_heads = torch.cat(outputs, dim=2)[:, :, :seq_len]  # (B,H,L,d_v)
        v_seq = v[:, :, :seq_len]
        if self.gate_proj is not None:
            y_heads = y_heads * torch.sigmoid(self.gate_proj(u)).reshape(bsz, seq_len, self.n_heads, self.d_v).transpose(1, 2)
        if self.d_skip is not None:
            y_heads = y_heads + self.d_skip.reshape(1, self.n_heads, 1, 1) * v_seq
        y = y_heads.transpose(1, 2).reshape(bsz, seq_len, self.d_inner)
        return self.out_proj(self.rms_norm(y * F.silu(z)))

    def forward_reference(self, x: torch.Tensor) -> torch.Tensor:
        """Exact token-by-token loop (unit-test reference; not used for training)."""
        bsz, seq_len, _ = x.shape
        q, k, v, log_alpha, z, u = self._project(x)
        alpha = torch.exp(log_alpha)
        state = torch.zeros(bsz, self.n_heads, self.d_k, self.d_v, device=x.device, dtype=q.dtype)
        outs = []
        for t in range(seq_len):
            alpha_t = alpha[:, :, t]  # (B,H,d_k)
            state = alpha_t.unsqueeze(-1) * state + k[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
            outs.append(torch.einsum("bhd,bhde->bhe", q[:, :, t], state))
        y_heads = torch.stack(outs, dim=2)  # (B,H,L,d_v)
        if self.gate_proj is not None:
            y_heads = y_heads * torch.sigmoid(self.gate_proj(u)).reshape(bsz, seq_len, self.n_heads, self.d_v).transpose(1, 2)
        if self.d_skip is not None:
            y_heads = y_heads + self.d_skip.reshape(1, self.n_heads, 1, 1) * v
        y = y_heads.transpose(1, 2).reshape(bsz, seq_len, self.d_inner)
        return self.out_proj(self.rms_norm(y * F.silu(z)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Default forward (chunkwise)."""
        return self.forward_chunkwise(x)


class GLASwiGLUMLP(nn.Module):
    """SwiGLU MLP identical in structure to the SARA baseline MLP."""

    def __init__(self, config: GLAConfig) -> None:
        super().__init__()
        hidden = _mlp_size(config.d_model, config.mlp_ratio)
        self.gate_proj = nn.Linear(config.d_model, hidden, bias=False)
        self.up_proj = nn.Linear(config.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.d_model, bias=False)
        self.down_proj._sara_residual_scale = True  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GLABlock(nn.Module):
    """Pre-norm residual block: x + Mixer(RMSNorm(x)); y = h + MLP(RMSNorm(h))."""

    def __init__(self, config: GLAConfig) -> None:
        super().__init__()
        self.mixer_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mixer = GLAMixer(config)
        self.use_mlp = config.use_mlp
        if config.use_mlp:
            self.mlp_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.mlp: GLASwiGLUMLP | None = GLASwiGLUMLP(config)
        else:
            self.mlp_norm = None
            self.mlp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.mixer(self.mixer_norm(x))
        if self.use_mlp and self.mlp is not None and self.mlp_norm is not None:
            h = h + self.mlp(self.mlp_norm(h))
        return h


@dataclass
class GLAOutput:
    """Lightweight output container mirroring the SARA/HF `ModelOutput` shape."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None


class GLAForCausalLM(nn.Module):
    """Reference GLA language model with the same call signature as `SaraForCausalLM`."""

    def __init__(self, config: GLAConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([GLABlock(config) for _ in range(config.n_layers)])
        self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if getattr(module, "_no_reinit", False):
            return
        if isinstance(module, nn.Linear):
            std = self.config.initializer_range
            if getattr(module, "_sara_residual_scale", False):
                std = std / math.sqrt(2.0 * max(1, self.config.n_layers))
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> GLAOutput:
        """Forward pass returning `logits` and (optionally) the shifted CE `loss`."""
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None and logits.shape[1] > 1:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return GLAOutput(loss=loss, logits=logits)


def gla_state_bytes(model: GLAForCausalLM, seq_len: int = 128, dtype_bytes: int = 4) -> int:
    """O(1) inference state in bytes (independent of `seq_len`).

    Per layer: GLA state `H * d_k * d_v` plus the depthwise conv rolling cache
    `d_inner * (d_conv - 1)`. With the matched geometry this equals SARA's 17,920 B.
    """
    cfg = model.config
    per_layer = cfg.n_heads * cfg.d_state * (cfg.expand * cfg.d_model // cfg.n_heads)
    per_layer += (cfg.expand * cfg.d_model) * max(0, cfg.d_conv - 1)
    return int(cfg.n_layers * per_layer * dtype_bytes)


__all__ = [
    "GLAConfig",
    "GLAMixer",
    "GLASwiGLUMLP",
    "GLABlock",
    "GLAForCausalLM",
    "GLAOutput",
    "gla_state_bytes",
]
