"""Gated Delta-Rule Fast-Weight Memory layer (`GatedDeltaRuleLayer`) with O(1) state.

Implements the strict-contraction Decay-then-Delta recurrence:
    S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
    o_t = S_t q_t

with L2-normalized keys/queries, depthwise causal convolution on (Q, K, V),
SiLU output gating, float32 state precision safety under bfloat16/float16 autocast,
and dual execution modes:
  1. `recurrent_forward`: exact token-by-token recurrence with `past_state` caching.
  2. `chunkwise_forward`: vectorized WY-representation chunkwise parallel algorithm
     in pure PyTorch (CPU, MPS, CUDA compatible).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.mag.config import SaraMAGConfig


@dataclass
class DeltaRuleState:
    """Fixed-size O(1) recurrent state for a single `GatedDeltaRuleLayer`.

    Attributes:
        S: Fast-weight memory matrix of shape `(B, H, d_v, d_k)` in `float32`.
        conv_state: Causal depthwise conv history of shape `(B, qkv_dim, K_c - 1)` in `float32`.
    """

    S: torch.Tensor
    conv_state: torch.Tensor

    def state_bytes(self) -> int:
        """Total memory footprint of this state in bytes (strictly O(1) in sequence length)."""
        return (
            self.S.numel() * self.S.element_size()
            + self.conv_state.numel() * self.conv_state.element_size()
        )

    def detach(self) -> DeltaRuleState:
        return DeltaRuleState(S=self.S.detach(), conv_state=self.conv_state.detach())

    def clone(self) -> DeltaRuleState:
        return DeltaRuleState(S=self.S.clone(), conv_state=self.conv_state.clone())

    def select_active(self, active_mask: torch.Tensor, fallback: DeltaRuleState) -> DeltaRuleState:
        """Return `self` for batch elements where `active_mask` is True, else `fallback`.

        Args:
            active_mask: Boolean tensor of shape `(B,)`.
            fallback: Previous `DeltaRuleState` to retain for halted batch elements.
        """
        mask_s = active_mask.view(-1, 1, 1, 1)
        mask_c = active_mask.view(-1, 1, 1)
        return DeltaRuleState(
            S=torch.where(mask_s, self.S, fallback.S),
            conv_state=torch.where(mask_c, self.conv_state, fallback.conv_state),
        )

    def repeat_interleave(self, repeats: int, dim: int = 0) -> DeltaRuleState:
        return DeltaRuleState(
            S=self.S.repeat_interleave(repeats, dim=dim),
            conv_state=self.conv_state.repeat_interleave(repeats, dim=dim),
        )

    def index_select(self, indices: torch.Tensor, dim: int = 0) -> DeltaRuleState:
        return DeltaRuleState(
            S=self.S.index_select(dim, indices),
            conv_state=self.conv_state.index_select(dim, indices),
        )


def _solve_unit_lower_triangular(L: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve `L @ X = rhs` where `L = I + M` is unit lower-triangular `(..., C, C)` in float32.

    Uses `torch.linalg.solve_triangular` when available, with a fully vectorized
    Neumann / Hillis-Steele doubling inversion (`ceil(log2(C))` batched matmuls,
    zero per-token Python loops) fallback.
    """
    try:
        return torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    except (NotImplementedError, RuntimeError):
        C = L.shape[-1]
        eye = torch.eye(C, device=L.device, dtype=L.dtype)
        N_nil = eye - L  # strictly lower-triangular nilpotent (N^C == 0)
        inv = eye + N_nil
        power = torch.matmul(N_nil, N_nil)
        step = 2
        while step < C:
            inv = inv + torch.matmul(inv, power)
            step <<= 1
            if step < C:
                power = torch.matmul(power, power)
        return torch.matmul(inv, rhs)


class GatedDeltaRuleLayer(nn.Module):
    """Gated Delta-Rule fast-weight memory layer with dual recurrent/chunkwise modes."""

    def __init__(self, config: SaraMAGConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim_k = config.head_dim_k
        self.head_dim_v = config.head_dim_v
        self.key_dim = self.n_heads * self.head_dim_k
        self.val_dim = self.n_heads * self.head_dim_v
        self.qkv_dim = 2 * self.key_dim + self.val_dim
        self.conv_kernel_size = config.conv_kernel_size
        self.beta_scale = float(config.beta_scale)
        self.qk_norm_eps = float(config.qk_norm_eps)
        self.chunk_size = config.chunk_size
        self.use_chunkwise = config.use_chunkwise

        # Input projections
        self.qkv_proj = nn.Linear(self.d_model, self.qkv_dim, bias=config.bias)
        self.qkv_conv = nn.Conv1d(
            in_channels=self.qkv_dim,
            out_channels=self.qkv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.qkv_dim,
            bias=config.conv_bias,
        )

        # Output SiLU gate and projection
        self.g_proj = nn.Linear(self.d_model, self.val_dim, bias=config.bias)
        self.o_norm = nn.RMSNorm(self.head_dim_v, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(self.val_dim, self.d_model, bias=config.bias)

        # Per-head decay gate alpha_t in (0, 1) and fast-weight learning rate beta_t in (0, beta_scale)
        self.a_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        self.b_proj = nn.Linear(self.d_model, self.n_heads, bias=True)

        self._reset_gate_biases()

    def _reset_gate_biases(self) -> None:
        """Initialize alpha bias high (favor retention) and beta bias moderately."""
        nn.init.constant_(self.a_proj.bias, self.config.alpha_bias_init)
        nn.init.constant_(self.b_proj.bias, self.config.beta_bias_init)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
    ) -> DeltaRuleState:
        """Allocate a fresh zero-initialized O(1) `DeltaRuleState` in float32."""
        S = torch.zeros(
            batch_size,
            self.n_heads,
            self.head_dim_v,
            self.head_dim_k,
            device=device,
            dtype=torch.float32,
        )
        conv_state = torch.zeros(
            batch_size,
            self.qkv_dim,
            max(0, self.conv_kernel_size - 1),
            device=device,
            dtype=torch.float32,
        )
        return DeltaRuleState(S=S, conv_state=conv_state)

    def _prepare_inputs(
        self,
        x: torch.Tensor,
        past_state: DeltaRuleState | None,
    ) -> tuple[
        torch.Tensor,  # q: (B, T, H, d_k) float32 L2-normalized
        torch.Tensor,  # k: (B, T, H, d_k) float32 L2-normalized
        torch.Tensor,  # v: (B, T, H, d_v) float32
        torch.Tensor,  # alpha: (B, T, H) float32 in (0, 1)
        torch.Tensor,  # beta: (B, T, H) float32 in (0, beta_scale)
        torch.Tensor,  # gate: (B, T, H, d_v)
        torch.Tensor,  # S_init: (B, H, d_v, d_k) float32
        torch.Tensor,  # new_conv_state: (B, qkv_dim, K_c - 1) float32
    ]:
        B, T, _ = x.shape
        qkv_raw = self.qkv_proj(x)  # (B, T, qkv_dim)
        qkv_t = qkv_raw.transpose(1, 2)  # (B, qkv_dim, T)

        k_pad = self.conv_kernel_size - 1
        if k_pad > 0:
            if past_state is None:
                prefix = torch.zeros(
                    B, self.qkv_dim, k_pad, device=x.device, dtype=qkv_t.dtype
                )
            else:
                prefix = past_state.conv_state.to(device=x.device, dtype=qkv_t.dtype)
            qkv_padded = torch.cat([prefix, qkv_t], dim=-1)
            new_conv_state = qkv_padded[:, :, -k_pad:].to(dtype=torch.float32)
            qkv_conv = F.conv1d(
                qkv_padded,
                self.qkv_conv.weight,
                self.qkv_conv.bias,
                padding=0,
                groups=self.qkv_dim,
            )
        else:
            new_conv_state = torch.empty(
                B, self.qkv_dim, 0, device=x.device, dtype=torch.float32
            )
            qkv_conv = F.conv1d(
                qkv_t,
                self.qkv_conv.weight,
                self.qkv_conv.bias,
                padding=0,
                groups=self.qkv_dim,
            )

        qkv_act = F.silu(qkv_conv).transpose(1, 2)  # (B, T, qkv_dim)
        q_raw, k_raw, v_raw = torch.split(
            qkv_act, [self.key_dim, self.key_dim, self.val_dim], dim=-1
        )

        # Compute gates and output gate
        alpha_logits = self.a_proj(x)
        beta_logits = self.b_proj(x)
        gate = F.silu(self.g_proj(x)).view(B, T, self.n_heads, self.head_dim_v)

        # Force float32 for L2 normalization, gates, and recurrent state
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q = F.normalize(
                q_raw.float().view(B, T, self.n_heads, self.head_dim_k),
                p=2,
                dim=-1,
                eps=self.qk_norm_eps,
            )
            k = F.normalize(
                k_raw.float().view(B, T, self.n_heads, self.head_dim_k),
                p=2,
                dim=-1,
                eps=self.qk_norm_eps,
            )
            v = v_raw.float().view(B, T, self.n_heads, self.head_dim_v)
            alpha = torch.sigmoid(alpha_logits.float())
            beta = self.beta_scale * torch.sigmoid(beta_logits.float())

            if past_state is None:
                S_init = torch.zeros(
                    B,
                    self.n_heads,
                    self.head_dim_v,
                    self.head_dim_k,
                    device=x.device,
                    dtype=torch.float32,
                )
            else:
                S_init = past_state.S.to(device=x.device, dtype=torch.float32)

        return q, k, v, alpha, beta, gate, S_init, new_conv_state

    def _finalize_output(
        self,
        o: torch.Tensor,
        gate: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply per-head RMSNorm, SiLU output gate, and output linear projection."""
        B, T, H, dv = o.shape
        o_normed = self.o_norm(o.to(dtype=gate.dtype))
        gated = (o_normed * gate).reshape(B, T, H * dv)
        return self.o_proj(gated).to(dtype=out_dtype)

    def recurrent_forward(
        self,
        x: torch.Tensor,
        past_state: DeltaRuleState | None = None,
    ) -> tuple[torch.Tensor, DeltaRuleState]:
        """Exact step-by-step Gated Delta-Rule recurrence (O(1) VRAM per step)."""
        B, T, _ = x.shape
        q, k, v, alpha, beta, gate, S, new_conv_state = self._prepare_inputs(x, past_state)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            outputs: list[torch.Tensor] = []
            for t in range(T):
                q_t = q[:, t]  # (B, H, d_k)
                k_t = k[:, t]  # (B, H, d_k)
                v_t = v[:, t]  # (B, H, d_v)
                a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
                b_t = beta[:, t].unsqueeze(-1)  # (B, H, 1)

                # Strict-contraction Decay-then-Delta update:
                # S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
                S_dec = a_t * S
                pred_v = torch.einsum("bhvk,bhk->bhv", S_dec, k_t)
                delta_v = b_t * (v_t - pred_v)
                S = S_dec + torch.einsum("bhv,bhk->bhvk", delta_v, k_t)
                o_t = torch.einsum("bhvk,bhk->bhv", S, q_t)
                outputs.append(o_t)

            o = torch.stack(outputs, dim=1)  # (B, T, H, d_v)

        y = self._finalize_output(o, gate, x.dtype)
        return y, DeltaRuleState(S=S, conv_state=new_conv_state)

    def chunkwise_forward(
        self,
        x: torch.Tensor,
        past_state: DeltaRuleState | None = None,
        chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, DeltaRuleState]:
        """Vectorized WY-representation chunkwise parallel Gated Delta-Rule forward.

        Mathematically identical to `recurrent_forward` up to float32 rounding.
        """
        B, T, _ = x.shape
        if T == 1:
            return self.recurrent_forward(x, past_state=past_state)

        q, k, v, alpha, beta, gate, S, new_conv_state = self._prepare_inputs(x, past_state)
        C = min(chunk_size or self.chunk_size, T)
        pad_len = (C - (T % C)) % C

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            # Transpose to (B, H, T, *)
            q_h = q.transpose(1, 2)  # (B, H, T, d_k)
            k_h = k.transpose(1, 2)  # (B, H, T, d_k)
            v_h = v.transpose(1, 2)  # (B, H, T, d_v)
            a_h = alpha.transpose(1, 2)  # (B, H, T)
            b_h = beta.transpose(1, 2)  # (B, H, T)

            if pad_len > 0:
                # Pad tail with no-op steps (alpha=1, beta=0, q=k=v=0) so final state S is exact
                q_h = F.pad(q_h, (0, 0, 0, pad_len), value=0.0)
                k_h = F.pad(k_h, (0, 0, 0, pad_len), value=0.0)
                v_h = F.pad(v_h, (0, 0, 0, pad_len), value=0.0)
                a_h = F.pad(a_h, (0, pad_len), value=1.0)
                b_h = F.pad(b_h, (0, pad_len), value=0.0)

            T_pad = T + pad_len
            N = T_pad // C

            q_c = q_h.view(B, self.n_heads, N, C, self.head_dim_k)
            k_c = k_h.view(B, self.n_heads, N, C, self.head_dim_k)
            v_c = v_h.view(B, self.n_heads, N, C, self.head_dim_v)
            a_c = a_h.view(B, self.n_heads, N, C)
            b_c = b_h.view(B, self.n_heads, N, C)

            # Cumulative log-decays inside each chunk (all g_t <= 0)
            log_a = torch.log(a_c.clamp_min(1e-7))
            g = torch.cumsum(log_a, dim=-1)  # (B, H, N, C)
            gamma = torch.exp(g)  # (B, H, N, C) in (0, 1]

            # Pairwise decay difference: diff[..., t, j] = g_t - g_j <= 0 for t >= j
            diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # (B, H, N, C, C)
            strict_lower = torch.tril(
                torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1
            )
            lower = torch.tril(
                torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=0
            )

            # Strictly lower-triangular WY system matrix M:
            # M_{t, j} = beta_t * exp(g_t - g_j) * (k_t^T k_j) for t > j
            decay_strict = torch.exp(diff.masked_fill(~strict_lower, -1e9)) * strict_lower
            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            M = b_c.unsqueeze(-1) * decay_strict * kk

            eye = torch.eye(C, device=x.device, dtype=torch.float32)
            L_mat = eye + M  # unit lower-triangular

            # Solve (I + M) [W, U0] = [diag(beta * gamma) K, diag(beta) V] across all chunks
            rhs_k = (b_c * gamma).unsqueeze(-1) * k_c
            rhs_v = b_c.unsqueeze(-1) * v_c
            rhs = torch.cat([rhs_k, rhs_v], dim=-1)
            sol = _solve_unit_lower_triangular(L_mat, rhs)
            W = sol[..., : self.head_dim_k]  # (B, H, N, C, d_k)
            U0 = sol[..., self.head_dim_k :]  # (B, H, N, C, d_v)

            # Intra-chunk causal attention matrix P_{t, j} = exp(g_t - g_j) * (q_t^T k_j) for t >= j
            decay_lower = torch.exp(diff.masked_fill(~lower, -1e9)) * lower
            P = decay_lower * torch.matmul(q_c, k_c.transpose(-1, -2))

            # Pre-scaled queries and end-of-chunk state update factors
            q_gamma = gamma.unsqueeze(-1) * q_c  # (B, H, N, C, d_k)
            g_last = g[..., -1:]  # (B, H, N, 1)
            k_decay = torch.exp((g_last - g).clamp_max(0.0)).unsqueeze(-1) * k_c
            gamma_last = torch.exp(g_last).unsqueeze(-1)  # (B, H, N, 1, 1)

            # Inter-chunk recurrence across N = ceil(T / C) chunks
            chunk_outputs: list[torch.Tensor] = []
            for n in range(N):
                S_T = S.transpose(-1, -2)  # (B, H, d_k, d_v)
                U_n = U0[:, :, n] - torch.matmul(W[:, :, n], S_T)  # (B, H, C, d_v)
                O_n = torch.matmul(q_gamma[:, :, n], S_T) + torch.matmul(P[:, :, n], U_n)
                chunk_outputs.append(O_n)
                S = gamma_last[:, :, n] * S + torch.matmul(
                    U_n.transpose(-1, -2), k_decay[:, :, n]
                )

            o_h = torch.cat(chunk_outputs, dim=2)[:, :, :T, :]  # (B, H, T, d_v)
            o = o_h.transpose(1, 2).contiguous()  # (B, T, H, d_v)

        y = self._finalize_output(o, gate, x.dtype)
        return y, DeltaRuleState(S=S, conv_state=new_conv_state)

    def forward(
        self,
        x: torch.Tensor,
        past_state: DeltaRuleState | None = None,
        use_chunkwise: bool | None = None,
    ) -> tuple[torch.Tensor, DeltaRuleState]:
        """Dispatch to `chunkwise_forward` or `recurrent_forward`."""
        chunkwise = self.use_chunkwise if use_chunkwise is None else use_chunkwise
        if chunkwise and x.shape[1] > 1:
            return self.chunkwise_forward(x, past_state=past_state)
        return self.recurrent_forward(x, past_state=past_state)
