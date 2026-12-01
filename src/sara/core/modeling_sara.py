from dataclasses import dataclass
import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from sara.core.config import SaraBrainConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for numerical stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * rms).to(orig_dtype)
        return normed * self.weight


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network with bias-free projections."""

    def __init__(self, config: SaraBrainConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.ffn_hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.ffn_hidden_dim, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden_dim, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HippocampalSelectiveCore(nn.Module):
    """O(1)-memory hippocampal selective state core with chunked parallel recurrence."""

    def __init__(self, config: SaraBrainConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.state_dim = config.state_dim
        self.chunk_size = config.chunk_size
        self.scan_chunk_size = config.scan_chunk_size
        self.eps = config.rms_norm_eps

        self.q_proj = nn.Linear(config.d_model, config.n_heads * config.state_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_heads * config.state_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=False)
        self.z_proj = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=False)
        self.out_proj = nn.Linear(config.n_heads * config.head_dim, config.d_model, bias=False)

        self.gate_proj_shared = nn.Linear(config.d_model, config.gate_rank, bias=False)
        self.in_gate_proj = nn.Linear(config.gate_rank, config.n_heads * config.state_dim, bias=True)
        self.forget_gate_proj = nn.Linear(config.gate_rank, config.n_heads * config.head_dim, bias=True)

        self.state_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)

        self._init_gate_biases()

    def _init_gate_biases(self) -> None:
        nn.init.constant_(self.forget_gate_proj.bias, self.config.forget_bias_init)
        nn.init.constant_(self.in_gate_proj.bias, self.config.input_bias_init)

    def _scan_micro_chunk(
        self,
        state: torch.Tensor,
        q_c: torch.Tensor,
        k_in_c: torch.Tensor,
        v_c: torch.Tensor,
        g_f_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute an exact Hillis-Steele linear-recurrence prefix scan in float32.

        Args:
            state: [B, H, d_h, d_s] float32 prior state.
            q_c: [B, T, H, d_s] float32 normalized query.
            k_in_c: [B, T, H, d_s] float32 input-gated normalized key.
            v_c: [B, T, H, d_h] float32 value.
            g_f_c: [B, T, H, d_h] float32 forget gate.
        """
        t_steps = q_c.size(1)
        if t_steps == 1:
            new_state = (
                g_f_c[:, 0].unsqueeze(-1) * state
                + v_c[:, 0].unsqueeze(-1) * k_in_c[:, 0].unsqueeze(-2)
            )
            y_raw = torch.matmul(new_state, q_c[:, 0].unsqueeze(-1)).squeeze(-1).unsqueeze(1)
            return y_raw, new_state

        b = v_c.unsqueeze(-1) * k_in_c.unsqueeze(-2)  # [B, T, H, d_h, d_s]
        a = g_f_c.unsqueeze(-1)  # [B, T, H, d_h, 1]

        b0 = b[:, :1] + a[:, :1] * state.unsqueeze(1)
        b = torch.cat([b0, b[:, 1:]], dim=1)

        stride = 1
        while stride < t_steps:
            b_updated = a[:, stride:] * b[:, :-stride] + b[:, stride:]
            b = torch.cat([b[:, :stride], b_updated], dim=1)
            a_updated = a[:, stride:] * a[:, :-stride]
            a = torch.cat([a[:, :stride], a_updated], dim=1)
            stride *= 2

        new_state = b[:, -1].contiguous().clone()
        y_raw = torch.matmul(b, q_c.unsqueeze(-1)).squeeze(-1)
        return y_raw, new_state

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape
        orig_dtype = x.dtype

        if state is None:
            state = torch.zeros(
                batch_size,
                self.n_heads,
                self.head_dim,
                self.state_dim,
                device=x.device,
                dtype=torch.float32,
            )
        elif state.dtype != torch.float32:
            state = state.float()

        out_chunks: list[torch.Tensor] = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            x_chunk = x[:, start:end, :]
            chunk_len = x_chunk.size(1)

            q = F.silu(self.q_proj(x_chunk)).view(batch_size, chunk_len, self.n_heads, self.state_dim).float()
            q_hat = q / (q.norm(dim=-1, keepdim=True) + self.eps)

            k = self.k_proj(x_chunk).view(batch_size, chunk_len, self.n_heads, self.state_dim).float()
            k_hat = k / (k.norm(dim=-1, keepdim=True) + self.eps)

            v = self.v_proj(x_chunk).view(batch_size, chunk_len, self.n_heads, self.head_dim).float()
            z = F.silu(self.z_proj(x_chunk))

            g_hidden = self.gate_proj_shared(x_chunk)
            g_in = torch.sigmoid(self.in_gate_proj(g_hidden)).view(
                batch_size, chunk_len, self.n_heads, self.state_dim
            ).float()
            g_forget = torch.sigmoid(self.forget_gate_proj(g_hidden)).view(
                batch_size, chunk_len, self.n_heads, self.head_dim
            ).float()

            k_in = k_hat * g_in

            y_micro_chunks: list[torch.Tensor] = []
            use_ckpt = torch.is_grad_enabled() and (
                x_chunk.requires_grad
                or state.requires_grad
                or q_hat.requires_grad
                or k_in.requires_grad
                or v.requires_grad
                or g_forget.requires_grad
            )

            for m_start in range(0, chunk_len, self.scan_chunk_size):
                m_end = min(m_start + self.scan_chunk_size, chunk_len)
                q_c = q_hat[:, m_start:m_end]
                k_in_c = k_in[:, m_start:m_end]
                v_c = v[:, m_start:m_end]
                g_f_c = g_forget[:, m_start:m_end]

                if use_ckpt:
                    y_mc, state = checkpoint.checkpoint(
                        self._scan_micro_chunk,
                        state,
                        q_c,
                        k_in_c,
                        v_c,
                        g_f_c,
                        use_reentrant=False,
                    )
                else:
                    y_mc, state = self._scan_micro_chunk(state, q_c, k_in_c, v_c, g_f_c)

                y_micro_chunks.append(y_mc)

            y_raw = torch.cat(y_micro_chunks, dim=1)
            y_state = self.state_norm(y_raw.to(orig_dtype)).reshape(
                batch_size, chunk_len, self.n_heads * self.head_dim
            )
            out_chunks.append(self.out_proj(z * y_state))

        out = torch.cat(out_chunks, dim=1) if len(out_chunks) > 1 else out_chunks[0]
        return out, state


def _delta_rule_micro_chunk_reference(
    w_state: torch.Tensor,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    lam_c: torch.Tensor,
    eta_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential reference implementation of Normalized Delta-Rule fast-weight updates."""
    ys: list[torch.Tensor] = []
    t_steps = q_c.size(1)
    for t in range(t_steps):
        k_t = k_c[:, t]
        v_t = v_c[:, t]
        q_t = q_c[:, t]
        pred = torch.matmul(w_state, k_t.unsqueeze(-1)).squeeze(-1)
        err = v_t - pred
        w_state = lam_c[:, t] * w_state + (eta_c[:, t] * err.unsqueeze(-1)) * k_t.unsqueeze(-2)
        y_t = torch.matmul(w_state, q_t.unsqueeze(-1)).squeeze(-1)
        ys.append(y_t)
    return torch.stack(ys, dim=1), w_state


def _delta_rule_micro_chunk(
    w_state: torch.Tensor,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    lam_c: torch.Tensor,
    eta_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute exact block-parallel WY formulation of Normalized Delta-Rule in float32."""
    t_steps = q_c.size(1)
    if t_steps == 1:
        k_0 = k_c[:, 0]
        v_0 = v_c[:, 0]
        q_0 = q_c[:, 0]
        pred = torch.matmul(w_state, k_0.unsqueeze(-1)).squeeze(-1)
        err = v_0 - pred
        w_next = lam_c[:, 0] * w_state + (eta_c[:, 0] * err.unsqueeze(-1)) * k_0.unsqueeze(-2)
        y_0 = torch.matmul(w_next, q_0.unsqueeze(-1)).squeeze(-1)
        return y_0.unsqueeze(1), w_next

    q = q_c.transpose(1, 2)  # [B, H, C, d_k]
    k = k_c.transpose(1, 2)  # [B, H, C, d_k]
    v = v_c.transpose(1, 2)  # [B, H, C, d_v]

    lam = lam_c.squeeze(-1).squeeze(-1).transpose(1, 2).clamp(min=1e-6, max=1.0)  # [B, H, C]
    eta = eta_c.squeeze(-1).squeeze(-1).transpose(1, 2).unsqueeze(-1)  # [B, H, C, 1]

    log_lam = torch.log(lam)
    gamma = torch.cumsum(log_lam, dim=-1)  # [B, H, C]
    gamma_prev = F.pad(gamma[..., :-1], (1, 0), value=0.0)  # [B, H, C]

    strict_lower = torch.tril(
        torch.ones(t_steps, t_steps, device=q.device, dtype=torch.bool), diagonal=-1
    )
    causal_mask = torch.tril(
        torch.ones(t_steps, t_steps, device=q.device, dtype=torch.bool), diagonal=0
    )

    # Mask upper triangle before exp so positive differences never overflow to Inf -> NaN backward
    diff_strict = (gamma_prev.unsqueeze(-1) - gamma.unsqueeze(-2)).masked_fill(~strict_lower, 0.0)
    d_strict = torch.exp(diff_strict.clamp(min=-80.0, max=0.0)) * strict_lower.to(dtype=gamma.dtype)

    kk = torch.matmul(k, k.transpose(-1, -2))  # [B, H, C, C]
    eye = torch.eye(t_steps, device=q.device, dtype=gamma.dtype)
    lower_mat = eye + eta * d_strict * kk

    decay_prev = torch.exp(gamma_prev.clamp(min=-80.0, max=0.0)).unsqueeze(-1)  # [B, H, C, 1]
    kw0 = torch.matmul(k, w_state.transpose(-1, -2))  # [B, H, C, d_v]
    rhs = eta * (v - decay_prev * kw0)

    u = torch.linalg.solve_triangular(lower_mat, rhs, upper=False, unitriangular=True)  # [B, H, C, d_v]

    diff_causal = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).masked_fill(~causal_mask, 0.0)
    d_causal = torch.exp(diff_causal.clamp(min=-80.0, max=0.0)) * causal_mask.to(dtype=gamma.dtype)

    decay_curr = torch.exp(gamma.clamp(min=-80.0, max=0.0)).unsqueeze(-1)  # [B, H, C, 1]
    qw0 = torch.matmul(q, w_state.transpose(-1, -2))  # [B, H, C, d_v]
    qk = torch.matmul(q, k.transpose(-1, -2))  # [B, H, C, C]
    y = decay_curr * qw0 + torch.matmul(d_causal * qk, u)  # [B, H, C, d_v]

    end_decay_w0 = torch.exp(gamma[..., -1:].clamp(min=-80.0, max=0.0)).unsqueeze(-1)  # [B, H, 1, 1]
    end_decay_u = torch.exp((gamma[..., -1:] - gamma).clamp(min=-80.0, max=0.0)).unsqueeze(-1)  # [B, H, C, 1]
    w_next = end_decay_w0 * w_state + torch.matmul((end_decay_u * u).transpose(-1, -2), k)

    return y.transpose(1, 2).contiguous(), w_next


class SynapticFastWeights(nn.Module):
    """In-session synaptic plasticity module implementing the Normalized Delta Rule."""

    def __init__(self, config: SaraBrainConfig) -> None:
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.fast_key_dim = config.fast_key_dim
        self.fast_val_dim = config.fast_val_dim
        self.chunk_size = config.chunk_size
        self.scan_chunk_size = config.scan_chunk_size
        self.eps = config.rms_norm_eps
        self.fast_lambda_bias_offset = config.fast_lambda_bias_offset
        self.fast_eta_max = config.fast_eta_max

        self.fast_in = nn.Linear(config.d_model, config.fast_bottleneck_dim, bias=False)
        self.k_proj = nn.Linear(config.fast_bottleneck_dim, config.n_heads * config.fast_key_dim, bias=False)
        self.q_proj = nn.Linear(config.fast_bottleneck_dim, config.n_heads * config.fast_key_dim, bias=False)
        self.v_proj = nn.Linear(config.fast_bottleneck_dim, config.n_heads * config.fast_val_dim, bias=False)
        self.eta_lambda = nn.Linear(config.fast_bottleneck_dim, 2 * config.n_heads, bias=True)
        self.alpha_proj = nn.Linear(config.fast_bottleneck_dim, config.n_heads, bias=True)
        self.fast_norm = RMSNorm(config.fast_val_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(config.n_heads * config.fast_val_dim, config.d_model, bias=False)

        self._init_fast_biases()

    def _init_fast_biases(self) -> None:
        nn.init.constant_(self.alpha_proj.bias, self.config.fast_alpha_bias_init)
        nn.init.zeros_(self.eta_lambda.bias)

    def forward(
        self,
        x: torch.Tensor,
        fast_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape
        orig_dtype = x.dtype

        if fast_state is None:
            fast_state = torch.zeros(
                batch_size,
                self.n_heads,
                self.fast_val_dim,
                self.fast_key_dim,
                device=x.device,
                dtype=torch.float32,
            )
        elif fast_state.dtype != torch.float32:
            fast_state = fast_state.float()

        out_chunks: list[torch.Tensor] = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            x_chunk = x[:, start:end, :]
            chunk_len = x_chunk.size(1)

            h = self.fast_in(x_chunk)
            k = self.k_proj(h).view(batch_size, chunk_len, self.n_heads, self.fast_key_dim).float()
            k_hat = k / (k.norm(dim=-1, keepdim=True) + self.eps)

            q = self.q_proj(h).view(batch_size, chunk_len, self.n_heads, self.fast_key_dim).float()
            q_hat = q / (q.norm(dim=-1, keepdim=True) + self.eps)

            v = self.v_proj(h).view(batch_size, chunk_len, self.n_heads, self.fast_val_dim).float()

            el = self.eta_lambda(h)
            raw_eta, raw_lambda = el.chunk(2, dim=-1)
            eta = (self.fast_eta_max * torch.sigmoid(raw_eta.float())).unsqueeze(-1).unsqueeze(-1)
            lam = torch.sigmoid(raw_lambda.float() + self.fast_lambda_bias_offset).unsqueeze(-1).unsqueeze(-1)
            alpha = torch.sigmoid(self.alpha_proj(h)).unsqueeze(-1)

            y_micro_chunks: list[torch.Tensor] = []
            use_ckpt = torch.is_grad_enabled() and (
                x_chunk.requires_grad
                or fast_state.requires_grad
                or q_hat.requires_grad
                or k_hat.requires_grad
                or v.requires_grad
                or lam.requires_grad
                or eta.requires_grad
            )

            for m_start in range(0, chunk_len, self.scan_chunk_size):
                m_end = min(m_start + self.scan_chunk_size, chunk_len)
                q_c = q_hat[:, m_start:m_end]
                k_c = k_hat[:, m_start:m_end]
                v_c = v[:, m_start:m_end]
                lam_c = lam[:, m_start:m_end]
                eta_c = eta[:, m_start:m_end]

                if use_ckpt:
                    y_mc, fast_state = checkpoint.checkpoint(
                        _delta_rule_micro_chunk,
                        fast_state,
                        q_c,
                        k_c,
                        v_c,
                        lam_c,
                        eta_c,
                        use_reentrant=False,
                    )
                else:
                    y_mc, fast_state = _delta_rule_micro_chunk(
                        fast_state, q_c, k_c, v_c, lam_c, eta_c
                    )

                y_micro_chunks.append(y_mc)

            y_raw = torch.cat(y_micro_chunks, dim=1)
            y_fast = (alpha * self.fast_norm(y_raw.to(orig_dtype))).reshape(
                batch_size, chunk_len, self.n_heads * self.fast_val_dim
            )
            out_chunks.append(self.out_proj(y_fast))

        out = torch.cat(out_chunks, dim=1) if len(out_chunks) > 1 else out_chunks[0]
        return out, fast_state


class SaraBrainBlock(nn.Module):
    """Pre-Norm transformer-free recurrent block with HippocampalSelectiveCore, SynapticFastWeights, and SwiGLU FFN."""

    def __init__(self, config: SaraBrainConfig) -> None:
        super().__init__()
        self.rms_norm_1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.core = HippocampalSelectiveCore(config)
        self.fast_weights: Optional[SynapticFastWeights] = (
            SynapticFastWeights(config) if config.use_fast_weights else None
        )
        if self.fast_weights is not None:
            self.fast_weights.out_proj.weight = self.core.out_proj.weight
        self.rms_norm_2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFFN(config)
        self.gradient_checkpointing: bool = False

    def gradient_checkpointing_enable(self) -> None:
        """Enable activation checkpointing around this recurrent block during training."""
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Disable activation checkpointing around this recurrent block."""
        self.gradient_checkpointing = False

    def _forward_impl(
        self,
        x: torch.Tensor,
        layer_state: Optional[torch.Tensor] = None,
        fast_weight_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        normed = self.rms_norm_1(x)
        core_out, new_state = self.core(normed, layer_state)
        if self.fast_weights is not None:
            fast_out, new_fast_state = self.fast_weights(normed, fast_weight_state)
            x = x + core_out + fast_out
        else:
            new_fast_state = fast_weight_state
            x = x + core_out
        x = x + self.ffn(self.rms_norm_2(x))
        return x, new_state, new_fast_state

    def forward(
        self,
        x: torch.Tensor,
        layer_state: Optional[torch.Tensor] = None,
        fast_weight_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint.checkpoint(
                self._forward_impl,
                x,
                layer_state,
                fast_weight_state,
                use_reentrant=False,
            )
        return self._forward_impl(x, layer_state, fast_weight_state)


class InternalVerifierHead(nn.Module):
    """Internal consistency verifier scoring candidate thinking-step transitions."""

    def __init__(self, config: SaraBrainConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * config.d_model, config.verifier_hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(config.verifier_hidden_dim, 1, bias=True),
        )

    def forward(self, h_prev: torch.Tensor, h_curr: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([h_prev, h_curr], dim=-1)
        return self.net(pair).float()


class PrefrontalThinkingLoop(nn.Module):
    """Adaptive Computation Time (ACT) recursive thinking loop with inference rollback."""

    def __init__(self, config: SaraBrainConfig) -> None:
        super().__init__()
        self.config = config
        self.max_think_steps = config.max_think_steps
        self.halting_eps = config.halting_eps
        self.default_threshold = config.verifier_threshold

        self.step_embed = nn.Embedding(config.max_think_steps, config.d_model)
        self.halting_gate = nn.Sequential(
            nn.Linear(config.d_model, config.halting_hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(config.halting_hidden_dim, 1, bias=True),
        )
        self._init_halting_bias()

    def _init_halting_bias(self) -> None:
        nn.init.constant_(self.halting_gate[2].bias, self.config.halting_bias_init)

    def forward(
        self,
        h_init: torch.Tensor,
        think_layers: nn.ModuleList,
        init_hippo_states: list[Optional[torch.Tensor]],
        init_fast_states: list[Optional[torch.Tensor]],
        verifier_head: InternalVerifierHead,
        enable_rollback: bool = True,
        verifier_threshold: Optional[float] = None,
        capture_step_hiddens: bool = False,
        max_think_steps: Optional[int] = None,
    ) -> dict[str, Any]:
        batch_size, seq_len, _ = h_init.shape
        device = h_init.device
        orig_dtype = h_init.dtype
        threshold = self.default_threshold if verifier_threshold is None else verifier_threshold
        effective_max_steps = (
            self.max_think_steps
            if max_think_steps is None
            else max(1, min(int(max_think_steps), self.max_think_steps))
        )

        work_hippo: list[Optional[torch.Tensor]] = list(init_hippo_states)
        work_fast: list[Optional[torch.Tensor]] = list(init_fast_states)
        h_curr = h_init

        halting_prob = torch.zeros(batch_size, seq_len, 1, device=device, dtype=torch.float32)
        remainders = torch.zeros(batch_size, seq_len, 1, device=device, dtype=torch.float32)
        n_updates = torch.zeros(batch_size, seq_len, 1, device=device, dtype=torch.float32)
        still_running = torch.ones(batch_size, seq_len, 1, device=device, dtype=torch.bool)
        h_acc = torch.zeros(batch_size, seq_len, self.config.d_model, device=device, dtype=torch.float32)

        acc_hippo: Optional[list[torch.Tensor]] = None
        acc_fast: Optional[list[Optional[torch.Tensor]]] = None

        verifier_logits_list: list[torch.Tensor] = []
        step_hidden_list: list[torch.Tensor] = []
        verifier_scores_sum = 0.0
        verifier_evals = 0
        rollback_count = 0

        for k in range(effective_max_steps):
            if not still_running.any():
                break

            can_rollback = (not self.training) and enable_rollback and (k < effective_max_steps - 1)
            if can_rollback:
                snap_hippo = [s.clone() if s is not None else None for s in work_hippo]
                snap_fast = [w.clone() if w is not None else None for w in work_fast]
                snap_h = h_curr.clone()

            step_idx = torch.tensor(k, device=device, dtype=torch.long)
            h_in = h_curr + self.step_embed(step_idx).to(orig_dtype).view(1, 1, -1)

            cand_hippo: list[torch.Tensor] = []
            cand_fast: list[Optional[torch.Tensor]] = []
            h_cand = h_in
            for layer_i, layer in enumerate(think_layers):
                h_cand, new_s, new_w = layer(
                    h_cand,
                    layer_state=work_hippo[layer_i],
                    fast_weight_state=work_fast[layer_i],
                )
                cand_hippo.append(new_s)
                cand_fast.append(new_w)

            v_logit = verifier_head(h_curr, h_cand)
            mean_c = torch.sigmoid(v_logit).mean().item()
            verifier_scores_sum += mean_c
            verifier_evals += 1

            if can_rollback and mean_c < threshold:
                work_hippo = snap_hippo
                work_fast = snap_fast
                h_curr = snap_h
                rollback_count += 1
                continue

            work_hippo = list(cand_hippo)
            work_fast = list(cand_fast)
            verifier_logits_list.append(v_logit)
            if capture_step_hiddens:
                step_hidden_list.append(h_cand.detach())

            p_k = torch.sigmoid(self.halting_gate(h_cand).float())
            still_running_f = still_running.float()
            is_last = k == (effective_max_steps - 1)
            if is_last:
                new_halted = still_running
            else:
                new_halted = still_running & ((halting_prob + p_k) >= (1.0 - self.halting_eps))

            still_running_next = still_running & (~new_halted)
            new_halted_f = new_halted.float()
            still_running_next_f = still_running_next.float()

            rem_k = new_halted_f * (1.0 - halting_prob)
            w_k = rem_k + still_running_next_f * p_k

            remainders = remainders + rem_k
            halting_prob = halting_prob + still_running_next_f * p_k
            n_updates = n_updates + still_running_f
            h_acc = h_acc + w_k * h_cand.float()

            w_state = w_k.mean(dim=1).view(batch_size, 1, 1, 1)
            if acc_hippo is None:
                acc_hippo = [w_state * s for s in cand_hippo]
                acc_fast = [w_state * w if w is not None else None for w in cand_fast]
            else:
                acc_hippo = [acc + w_state * s for acc, s in zip(acc_hippo, cand_hippo)]
                acc_fast = [
                    (acc + w_state * w) if (acc is not None and w is not None) else None
                    for acc, w in zip(acc_fast, cand_fast)
                ]

            h_curr = h_cand
            still_running = still_running_next

        ponder_loss = (n_updates + remainders).mean()
        avg_think_steps = n_updates.mean().item()
        avg_verifier_score = verifier_scores_sum / max(verifier_evals, 1)

        return {
            "h_final": h_acc.to(orig_dtype),
            "hippocampal_states": acc_hippo if acc_hippo is not None else work_hippo,
            "fast_weights": acc_fast if acc_fast is not None else work_fast,
            "ponder_loss": ponder_loss,
            "verifier_logits": verifier_logits_list,
            "step_hiddens": step_hidden_list,
            "avg_think_steps": avg_think_steps,
            "avg_verifier_score": avg_verifier_score,
            "rollback_count": rollback_count,
        }

    def forward_static(
        self,
        h_init: torch.Tensor,
        think_layers: nn.ModuleList,
        init_hippo_states: list[Optional[torch.Tensor]],
        init_fast_states: list[Optional[torch.Tensor]],
        verifier_head: InternalVerifierHead,
        fixed_steps: int,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[Optional[torch.Tensor]],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Pure-tensor CUDA-Graph-safe ACT thinking loop with fixed iteration budget."""
        batch_size, seq_len, _ = h_init.shape
        device = h_init.device
        orig_dtype = h_init.dtype
        steps = max(1, min(int(fixed_steps), self.max_think_steps))

        work_hippo: list[Optional[torch.Tensor]] = list(init_hippo_states)
        work_fast: list[Optional[torch.Tensor]] = list(init_fast_states)
        h_curr = h_init

        halting_prob = torch.zeros(batch_size, seq_len, 1, device=device, dtype=torch.float32)
        remainders = torch.zeros(batch_size, seq_len, 1, device=device, dtype=torch.float32)
        n_updates = torch.zeros(batch_size, seq_len, 1, device=device, dtype=torch.float32)
        still_running = torch.ones(batch_size, seq_len, 1, device=device, dtype=torch.bool)
        h_acc = torch.zeros(batch_size, seq_len, self.config.d_model, device=device, dtype=torch.float32)

        acc_hippo: Optional[list[torch.Tensor]] = None
        acc_fast: Optional[list[Optional[torch.Tensor]]] = None
        last_v_logit: Optional[torch.Tensor] = None

        for k in range(steps):
            h_in = h_curr + self.step_embed.weight[k].to(orig_dtype).view(1, 1, -1)

            cand_hippo: list[torch.Tensor] = []
            cand_fast: list[Optional[torch.Tensor]] = []
            h_cand = h_in
            for layer_i, layer in enumerate(think_layers):
                h_cand, new_s, new_w = layer(
                    h_cand,
                    layer_state=work_hippo[layer_i],
                    fast_weight_state=work_fast[layer_i],
                )
                cand_hippo.append(new_s)
                cand_fast.append(new_w)

            v_logit = verifier_head(h_curr, h_cand)
            if last_v_logit is None:
                last_v_logit = v_logit
            else:
                last_v_logit = torch.where(still_running.any(), v_logit, last_v_logit)

            work_hippo = cand_hippo
            work_fast = cand_fast

            p_k = torch.sigmoid(self.halting_gate(h_cand).float())
            still_running_f = still_running.float()
            is_last = k == (steps - 1)
            if is_last:
                new_halted = still_running
            else:
                new_halted = still_running & ((halting_prob + p_k) >= (1.0 - self.halting_eps))

            still_running_next = still_running & (~new_halted)
            new_halted_f = new_halted.float()
            still_running_next_f = still_running_next.float()

            rem_k = new_halted_f * (1.0 - halting_prob)
            w_k = rem_k + still_running_next_f * p_k

            remainders = remainders + rem_k
            halting_prob = halting_prob + still_running_next_f * p_k
            n_updates = n_updates + still_running_f
            h_acc = h_acc + w_k * h_cand.float()

            w_state = w_k.mean(dim=1).view(batch_size, 1, 1, 1)
            if acc_hippo is None:
                acc_hippo = [w_state * s for s in cand_hippo]
                acc_fast = [w_state * w if w is not None else None for w in cand_fast]
            else:
                acc_hippo = [acc + w_state * s for acc, s in zip(acc_hippo, cand_hippo)]
                acc_fast = [
                    (acc + w_state * w) if (acc is not None and w is not None) else None
                    for acc, w in zip(acc_fast, cand_fast)
                ]

            h_curr = h_cand
            still_running = still_running_next

        assert acc_hippo is not None and acc_fast is not None and last_v_logit is not None
        return (
            h_acc.to(orig_dtype),
            acc_hippo,
            acc_fast,
            n_updates.mean(),
            last_v_logit,
        )


@dataclass
class SaraBrainOutput:
    """Output container for SaraBrainForCausalLM."""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    past_states: Optional[dict[str, Any]] = None
    ce_loss: Optional[torch.Tensor] = None
    ponder_loss: Optional[torch.Tensor] = None
    verifier_loss: Optional[torch.Tensor] = None
    avg_think_steps: float = 1.0
    avg_verifier_score: float = 1.0
    rollback_count: int = 0
    last_hidden_state: Optional[torch.Tensor] = None
    verifier_logits: Optional[list[torch.Tensor]] = None


class SaraBrainForCausalLM(nn.Module):
    """24-layer O(1)-memory Sara-Brain v1 causal language model."""

    def __init__(self, config: SaraBrainConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([SaraBrainBlock(config) for _ in range(config.n_layers)])
        self.thinking_loop: Optional[PrefrontalThinkingLoop] = (
            PrefrontalThinkingLoop(config) if config.use_thinking_loop else None
        )
        self.verifier_head: Optional[InternalVerifierHead] = (
            InternalVerifierHead(config) if config.use_thinking_loop else None
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.gradient_checkpointing: bool = False

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)
        self._init_residual_and_gate_params()

    def gradient_checkpointing_enable(self) -> None:
        """Enable layer-level gradient checkpointing across all 24 recurrent layers."""
        self.gradient_checkpointing = True
        for layer in self.layers:
            layer.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self) -> None:
        """Disable layer-level gradient checkpointing across all recurrent layers."""
        self.gradient_checkpointing = False
        for layer in self.layers:
            layer.gradient_checkpointing_disable()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def _init_residual_and_gate_params(self) -> None:
        residual_scale = 1.0 / math.sqrt(2.0 * self.config.n_layers)
        for layer in self.layers:
            nn.init.normal_(
                layer.core.out_proj.weight,
                mean=0.0,
                std=self.config.initializer_range * residual_scale,
            )
            nn.init.normal_(
                layer.ffn.down_proj.weight,
                mean=0.0,
                std=self.config.initializer_range * residual_scale,
            )
            layer.core._init_gate_biases()
            if layer.fast_weights is not None:
                layer.fast_weights._init_fast_biases()
        if self.thinking_loop is not None:
            self.thinking_loop._init_halting_bias()

    def init_past_states(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
    ) -> dict[str, Any]:
        """Allocate initial O(1) recurrent state container for hippocampal and synaptic states."""
        if device is None:
            device = self.embed_tokens.weight.device
        hippocampal_states = [
            torch.zeros(
                batch_size,
                self.config.n_heads,
                self.config.head_dim,
                self.config.state_dim,
                device=device,
                dtype=torch.float32,
            )
            for _ in range(self.config.n_layers)
        ]
        fast_weights: Optional[list[torch.Tensor]] = None
        if self.config.use_fast_weights:
            fast_weights = [
                torch.zeros(
                    batch_size,
                    self.config.n_heads,
                    self.config.fast_val_dim,
                    self.config.fast_key_dim,
                    device=device,
                    dtype=torch.float32,
                )
                for _ in range(self.config.n_layers)
            ]
        return {
            "hippocampal_states": hippocampal_states,
            "fast_weights": fast_weights,
            "seq_len_seen": 0,
        }

    def count_unique_parameters(self, trainable_only: bool = True) -> int:
        """Count unique parameters deduplicated by storage pointer (handles weight tying)."""
        seen_ptrs: set[int] = set()
        total = 0
        for param in self.parameters():
            if trainable_only and not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += param.numel()
        return total

    def _compute_step_token_ce(self, h_step: torch.Tensor, shift_labels: torch.Tensor) -> torch.Tensor:
        step_logits = self.lm_head(self.final_norm(h_step))
        shift_logits = step_logits[:, :-1, :].contiguous().float()
        batch_size, shift_len, _ = shift_logits.shape
        return F.cross_entropy(
            shift_logits.view(-1, self.config.vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(batch_size, shift_len)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_states: Optional[dict[str, Any]] = None,
        use_cache: bool = True,
        verifier_labels: Optional[torch.Tensor] = None,
        enable_rollback: bool = True,
        verifier_threshold: Optional[float] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        max_think_steps: Optional[int] = None,
        return_hidden_states: bool = False,
    ) -> SaraBrainOutput:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is not None:
            batch_size, seq_len, _ = inputs_embeds.shape
            hidden_states = inputs_embeds
        else:
            batch_size, seq_len = input_ids.shape
            hidden_states = self.embed_tokens(input_ids)

        if past_states is not None:
            hippocampal_states = past_states.get("hippocampal_states")
            fast_weights = past_states.get("fast_weights")
            seq_len_seen = int(past_states.get("seq_len_seen", 0))
            if hippocampal_states is not None and len(hippocampal_states) != self.config.n_layers:
                raise ValueError(
                    f"Expected {self.config.n_layers} layer states, got {len(hippocampal_states)}"
                )
            if fast_weights is not None and len(fast_weights) != self.config.n_layers:
                raise ValueError(
                    f"Expected {self.config.n_layers} fast_weights states, got {len(fast_weights)}"
                )
        else:
            hippocampal_states = None
            fast_weights = None
            seq_len_seen = 0

        next_hippocampal_states: list[torch.Tensor] = []
        next_fast_weights: list[torch.Tensor] = []

        split_idx = self.config.think_start_layer if self.thinking_loop is not None else self.config.n_layers

        for idx in range(split_idx):
            layer_state = hippocampal_states[idx] if hippocampal_states is not None else None
            layer_fast_weight = fast_weights[idx] if fast_weights is not None else None
            hidden_states, new_state, new_fast_state = self.layers[idx](
                hidden_states,
                layer_state=layer_state,
                fast_weight_state=layer_fast_weight,
            )
            if use_cache:
                next_hippocampal_states.append(new_state)
                if new_fast_state is not None:
                    next_fast_weights.append(new_fast_state)

        ponder_loss: Optional[torch.Tensor] = None
        verifier_loss: Optional[torch.Tensor] = None
        avg_think_steps = 1.0
        avg_verifier_score = 1.0
        rollback_count = 0
        verifier_logits_list: list[torch.Tensor] = []
        step_hidden_list: list[torch.Tensor] = []

        if self.thinking_loop is not None and self.verifier_head is not None:
            think_layers = nn.ModuleList(self.layers[split_idx:])
            init_think_hippo = [
                hippocampal_states[idx] if hippocampal_states is not None else None
                for idx in range(split_idx, self.config.n_layers)
            ]
            init_think_fast = [
                fast_weights[idx] if fast_weights is not None else None
                for idx in range(split_idx, self.config.n_layers)
            ]
            think_res = self.thinking_loop(
                hidden_states,
                think_layers=think_layers,
                init_hippo_states=init_think_hippo,
                init_fast_states=init_think_fast,
                verifier_head=self.verifier_head,
                enable_rollback=enable_rollback,
                verifier_threshold=verifier_threshold,
                capture_step_hiddens=(labels is not None and verifier_labels is None),
                max_think_steps=max_think_steps,
            )
            hidden_states = think_res["h_final"]
            ponder_loss = think_res["ponder_loss"]
            verifier_logits_list = think_res["verifier_logits"]
            step_hidden_list = think_res["step_hiddens"]
            avg_think_steps = think_res["avg_think_steps"]
            avg_verifier_score = think_res["avg_verifier_score"]
            rollback_count = think_res["rollback_count"]

            if use_cache:
                next_hippocampal_states.extend(think_res["hippocampal_states"])
                if self.config.use_fast_weights:
                    next_fast_weights.extend(think_res["fast_weights"])

        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)

        loss: Optional[torch.Tensor] = None
        ce_loss: Optional[torch.Tensor] = None
        if labels is not None:
            if seq_len < 2:
                raise ValueError("labels loss computation requires seq_len >= 2")
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

            if self.thinking_loop is not None and len(verifier_logits_list) > 0:
                v_losses: list[torch.Tensor] = []
                if verifier_labels is not None:
                    v_target = verifier_labels.float()
                    if v_target.dim() == 2:
                        v_target = v_target.unsqueeze(-1)
                    for v_logit in verifier_logits_list:
                        v_losses.append(F.binary_cross_entropy_with_logits(v_logit, v_target))
                else:
                    with torch.no_grad():
                        targets_k: list[torch.Tensor] = []
                        loss_0 = self._compute_step_token_ce(step_hidden_list[0], shift_labels)
                        for k_idx, h_step in enumerate(step_hidden_list):
                            if k_idx == 0:
                                targets_k.append(torch.ones_like(loss_0).unsqueeze(-1))
                            else:
                                loss_k = self._compute_step_token_ce(h_step, shift_labels)
                                targets_k.append((loss_k < loss_0).float().unsqueeze(-1))
                    for k_idx, target_k in enumerate(targets_k):
                        v_losses.append(
                            F.binary_cross_entropy_with_logits(
                                verifier_logits_list[k_idx][:, :-1, :], target_k
                            )
                        )

                verifier_loss = torch.stack(v_losses).mean()
                loss = (
                    ce_loss
                    + self.config.ponder_loss_weight * ponder_loss
                    + self.config.verifier_loss_weight * verifier_loss
                )
            else:
                loss = ce_loss

        next_past_states: Optional[dict[str, Any]] = None
        if use_cache:
            next_past_states = {
                "hippocampal_states": next_hippocampal_states,
                "fast_weights": next_fast_weights if self.config.use_fast_weights else None,
                "seq_len_seen": seq_len_seen + seq_len,
            }

        return SaraBrainOutput(
            logits=logits,
            loss=loss,
            past_states=next_past_states,
            ce_loss=ce_loss,
            ponder_loss=ponder_loss,
            verifier_loss=verifier_loss,
            avg_think_steps=avg_think_steps,
            avg_verifier_score=avg_verifier_score,
            rollback_count=rollback_count,
            last_hidden_state=hidden_states if return_hidden_states else None,
            verifier_logits=verifier_logits_list if return_hidden_states else None,
        )

    @staticmethod
    def _sample_next_token(
        logits_1d: torch.Tensor,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        if temperature <= 0.0:
            return torch.argmax(logits_1d, dim=-1, keepdim=True)

        scaled = logits_1d.float() / temperature
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = (cum_probs - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
            return sorted_idx.gather(-1, sampled_pos)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate_with_thinking(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: int = 2,
        enable_rollback: bool = True,
        connectome: Optional[Any] = None,
        sleep_every_tokens: int = 0,
    ) -> dict[str, Any]:
        """Generate tokens autoregressively with strictly O(1) past_states and zero KV-cache."""
        if input_ids.dim() != 2 or input_ids.size(0) != 1:
            raise ValueError(f"generate_with_thinking expects shape [1, seq_len], got {tuple(input_ids.shape)}")

        was_training = self.training
        connectome_was_training = connectome.training if connectome is not None else False
        self.eval()
        if connectome is not None:
            connectome.eval()
        device = input_ids.device
        is_cuda = device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        try:
            chunk_size = self.config.chunk_size
            prompt_len = input_ids.size(1)

            think_steps_history: list[float] = []
            verifier_scores_history: list[float] = []
            thinking_budgets: list[int] = []
            sleep_reports: list[Any] = []
            total_rollbacks = 0

            last_logits: Optional[torch.Tensor] = None
            brain_state: Optional[Any] = None
            past_states: Optional[dict[str, Any]] = None

            if connectome is not None:
                brain_state = connectome.init_brain_state(
                    batch_size=1,
                    device=device,
                    dtype=self.embed_tokens.weight.dtype,
                )
                for start in range(0, prompt_len, chunk_size):
                    chunk_ids = input_ids[:, start:min(start + chunk_size, prompt_len)]
                    c_out = connectome.forward_step(
                        chunk_ids,
                        state=brain_state,
                        enable_rollback=enable_rollback,
                    )
                    brain_state = c_out.state
                    last_logits = c_out.logits[:, -1, :]
                    think_steps_history.append(c_out.aux_metrics["avg_think_steps"])
                    verifier_scores_history.append(c_out.aux_metrics["verifier_score"])
                    thinking_budgets.append(brain_state.last_thinking_budget)
                    total_rollbacks += int(c_out.aux_metrics["rollback_count"])
                past_states = brain_state.past_states
            else:
                past_states = self.init_past_states(batch_size=1, device=device)
                for start in range(0, prompt_len, chunk_size):
                    chunk_ids = input_ids[:, start:min(start + chunk_size, prompt_len)]
                    out = self.forward(
                        chunk_ids,
                        past_states=past_states,
                        use_cache=True,
                        enable_rollback=enable_rollback,
                    )
                    past_states = out.past_states
                    last_logits = out.logits[:, -1, :]
                    think_steps_history.append(out.avg_think_steps)
                    verifier_scores_history.append(out.avg_verifier_score)
                    total_rollbacks += out.rollback_count

            generated_tokens: list[torch.Tensor] = []
            cur_logits = last_logits
            for token_step in range(max_new_tokens):
                next_token = self._sample_next_token(cur_logits, temperature=temperature, top_p=top_p)
                generated_tokens.append(next_token)
                if int(next_token.item()) == eos_token_id:
                    break

                if connectome is not None:
                    compiled_runner = getattr(connectome, "_compiled_runner", None)
                    if compiled_runner is not None:
                        step_c_out = compiled_runner.step(
                            next_token,
                            state=brain_state,
                            return_aux_metrics=True,
                        )
                    else:
                        step_c_out = connectome.forward_step(
                            next_token,
                            state=brain_state,
                            enable_rollback=enable_rollback,
                        )
                    brain_state = step_c_out.state
                    past_states = brain_state.past_states
                    cur_logits = step_c_out.logits[:, -1, :]
                    think_steps_history.append(step_c_out.aux_metrics["avg_think_steps"])
                    verifier_scores_history.append(step_c_out.aux_metrics["verifier_score"])
                    thinking_budgets.append(brain_state.last_thinking_budget)
                    total_rollbacks += int(step_c_out.aux_metrics["rollback_count"])

                    if sleep_every_tokens > 0 and (token_step + 1) % sleep_every_tokens == 0:
                        with torch.enable_grad():
                            sleep_rep = connectome.trigger_sleep_consolidation()
                        sleep_reports.append(sleep_rep)
                else:
                    step_out = self.forward(
                        next_token,
                        past_states=past_states,
                        use_cache=True,
                        enable_rollback=enable_rollback,
                    )
                    past_states = step_out.past_states
                    cur_logits = step_out.logits[:, -1, :]
                    think_steps_history.append(step_out.avg_think_steps)
                    verifier_scores_history.append(step_out.avg_verifier_score)
                    total_rollbacks += step_out.rollback_count

            if generated_tokens:
                gen_tensor = torch.cat(generated_tokens, dim=1)
                output_ids = torch.cat([input_ids, gen_tensor], dim=1)
            else:
                gen_tensor = torch.empty((1, 0), device=device, dtype=input_ids.dtype)
                output_ids = input_ids

            peak_vram_mb = 0.0
            if is_cuda:
                torch.cuda.synchronize(device)
                peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

            res: dict[str, Any] = {
                "output_ids": output_ids,
                "generated_ids": gen_tensor,
                "mean_think_steps": sum(think_steps_history) / max(len(think_steps_history), 1),
                "total_rollbacks": total_rollbacks,
                "mean_verifier_score": sum(verifier_scores_history) / max(len(verifier_scores_history), 1),
                "peak_vram_mb": peak_vram_mb,
                "past_states": past_states,
            }
            if connectome is not None:
                res["brain_state"] = brain_state
                res["thinking_budgets"] = thinking_budgets
                res["sleep_reports"] = sleep_reports
            return res
        finally:
            self.train(was_training)
            if connectome is not None:
                connectome.train(connectome_was_training)


SaraBrainModel = SaraBrainForCausalLM
