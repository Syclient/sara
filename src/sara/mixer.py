"""SARA (Syclient Associative Recall Architecture) sequence mixer."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.config import SaraConfig
from sara.horizon import grad_scale, shift_episodic_query
from sara.scan import (
    compute_rotation_powers,
    delta_rule_write,
    ssm_scan_chunkwise,
    ssm_scan_delta,
)
from sara.state import SaraState
from sara.utils import build_block_diagonal, cayley, init_half_life_bias


class SaraMixer(nn.Module):
    """SARA sequence mixer supporting both chunkwise-parallel training and recurrent inference.

    Implements:
      - Short causal depthwise 1D convolution (kernel `config.d_conv`) + SiLU.
      - Dual-scale recurrent memory (`working` and `episodic`) per head, each of
        shape (B, H, N, P) where N = nb * k.
      - Block-diagonal orthogonal state transitions A_t^m[j] = alpha_t^{m,j} * R^{m,j}
        with R^{m,j} parameterized via Cayley transform of skew-symmetric matrices.
      - Learned importance gate g_t^e = sigmoid(w_g^T u_t + b_g) for episodic memory
        and constant g_t^w = 1 for working memory.
      - Optional `(1 - alpha_t^{m,j})` per-block write normalization (`config.write_norm`).
      - Mamba-2 style RMSNorm(y * SiLU(z)) gate branch and output projection.

    lation switches (`SaraConfig`) are honoured identically on the recurrent
    (`step`, `forward_reference`) and chunkwise-parallel (`forward_chunkwise`) paths:
      - `use_cayley_rotation=False` pins `R^{m,j} = I_k` (pure scalar decay).
      - `use_importance_gate=False` pins `g_t^e` to the constant `sigma(episodic_gate_bias_init)`.
      - `use_dual_memory=False` turns the episodic branch into a second fast,
        unconditionally-written scratchpad (single-scale memory).
    All switches default to `True`, reproducing the full SARA architecture exactly.

    `forward()` dispatches to `forward_chunkwise()` when `config.use_chunkwise` is True
    (default) and to the exact step-1 loop `forward_reference()` when False.
    """

    def __init__(self, config: SaraConfig) -> None:
        """Initialize SaraMixer from a SaraConfig.

        Args:
            config: SaraConfig instance holding all architectural hyperparameters.
        """
        super().__init__()
        self.config = config

        d_model = config.d_model
        d_inner = config.d_inner
        h = config.n_heads
        p = config.d_head
        nb = config.nb
        k = config.k
        n = config.d_state
        d_conv = config.d_conv

        self.d_model = d_model
        self.d_inner = d_inner
        self.n_heads = h
        self.d_head = p
        self.nb = nb
        self.k = k
        self.d_state = n
        self.d_conv = d_conv

        # 1. Input projection: maps x_in in R^{B x D_model} -> [z, u_pre] in R^{B x 2*D_inner}
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=config.bias)

        # 2. Short causal depthwise 1D convolution over u_pre (groups = D_inner)
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            groups=d_inner,
            padding=0,
            bias=config.conv_bias,
        )

        # 3. Input-dependent projections from u_t in R^{B x D_inner}:
        #    B_t^w, C_t^w, B_t^e, C_t^e each in R^{B x H x N}
        self.proj_b_w = nn.Linear(d_inner, h * n, bias=False)
        self.proj_c_w = nn.Linear(d_inner, h * n, bias=False)
        self.proj_b_e = nn.Linear(d_inner, h * n, bias=False)
        self.proj_c_e = nn.Linear(d_inner, h * n, bias=False)

        # 4. Block-wise decay projections:
        #    alpha_t^{m,j} = exp(-softplus(w_alpha^m u_t + b_alpha^m)) in (0, 1)^{B x H x nb}
        self.proj_alpha_w = nn.Linear(d_inner, h * nb, bias=False)
        self.proj_alpha_e = nn.Linear(d_inner, h * nb, bias=False)

        self.bias_alpha_w = nn.Parameter(
            init_half_life_bias(h, nb, config.working_half_life_range)
        )
        # ngle-scale-memory ablation: the episodic branch is re-purposed as a
        # second fast scratchpad, so it starts from the *working* half-life range.
        # The tensor shape and the whole parameter set are unchanged, keeping the
        # state-bytes and parameter budgets identical to full SARA.
        episodic_half_life_range = (
            config.episodic_half_life_range
            if config.use_dual_memory
            else config.working_half_life_range
        )
        self.bias_alpha_e = nn.Parameter(
            init_half_life_bias(h, nb, episodic_half_life_range)
        )

        # 5. Learned importance gate for episodic memory:
        #    g_t^e = sigmoid(w_g^T u_t + b_g) in (0, 1)^{B x H}
        self.proj_g_e = nn.Linear(d_inner, h, bias=False)
        self.bias_g_e = nn.Parameter(
            torch.full((h,), config.episodic_gate_bias_init, dtype=torch.float32)
        )

        # 6. Unconstrained parameters M^{m,h,j} in R^{H x nb x k x k} for Cayley orthogonal blocks
        self.cayley_m_w = nn.Parameter(
            torch.randn(h, nb, k, k) * config.cayley_init_std
        )
        self.cayley_m_e = nn.Parameter(
            torch.randn(h, nb, k, k) * config.cayley_init_std
        )

        # 7. Per-head skip connection D in R^{H}
        self.d_skip = nn.Parameter(torch.ones(h))

        # 8. Output RMSNorm + output projection
        self.rms_norm = nn.RMSNorm(d_inner, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(d_inner, d_model, bias=config.bias)

        # SARA-HORIZON / ponder cycling (created only via `enable_ponder`, so the sealed model
        # keeps its exact parameter count while the feature is off).
        self.ponder_beta: nn.Parameter | None = None
        self.ponder_beta_max: float = 1.0
        self._prompt_anchor: torch.Tensor | None = None

        self._reset_projection_parameters()

    def _reset_projection_parameters(self) -> None:
        """Initialize gate and decay projection weights so initial half-lives match b_alpha."""
        nn.init.normal_(self.proj_alpha_w.weight, mean=0.0, std=self.config.proj_init_std)
        nn.init.normal_(self.proj_alpha_e.weight, mean=0.0, std=self.config.proj_init_std)
        nn.init.normal_(self.proj_g_e.weight, mean=0.0, std=self.config.proj_init_std)
        # Preserve native fan-in initialization for internal SSM projections and depthwise conv1d
        # when wrapped inside PreTrainedModel.post_init().
        for submodule in (
            self.in_proj,
            self.conv1d,
            self.proj_b_w,
            self.proj_c_w,
            self.proj_b_e,
            self.proj_c_e,
            self.proj_alpha_w,
            self.proj_alpha_e,
            self.proj_g_e,
        ):
            submodule._no_reinit = True  # type: ignore[attr-defined]

    def enable_ponder(self, beta_max: float = 1.0) -> None:
        """Create the per-head prompt-anchor gate ``beta`` (ponder cycling only)."""
        if self.ponder_beta is None:
            self.ponder_beta = nn.Parameter(torch.zeros(self.n_heads))
        self.ponder_beta_max = float(beta_max)

    def set_prompt_anchor(self, anchor: torch.Tensor | None) -> None:
        """Freeze the prompt-end episodic state used as the ``S_P`` anchor."""
        self._prompt_anchor = None if anchor is None else anchor.detach().clone()

    def _anchor_read(self, c_e: torch.Tensor) -> torch.Tensor | None:
        """``beta * C^T S_P`` for read keys shaped ``(B, H, N)`` or ``(B, L, H, N)``."""
        if self.ponder_beta is None or self._prompt_anchor is None:
            return None
        # Smooth bounded gate: clamp() would zero the gradient exactly at beta=0, so the
        # gate would never leave zero. The shift gives an effective start of
        # beta_max * sigmoid(-2.2) ~= 0.10 * beta_max: far enough from the flat tail for the
        # anchor to actually open, still bounded in (0, beta_max).
        raw = self.ponder_beta.to(device=c_e.device, dtype=c_e.dtype)
        beta = self.ponder_beta_max * torch.sigmoid(raw - 2.2)
        anchor = self._prompt_anchor.to(device=c_e.device, dtype=c_e.dtype)
        if anchor.shape[0] != c_e.shape[0]:
            # Batch-size mismatch (e.g. a stale anchor) -> silently skip.
            return None
        if c_e.ndim == 3:      # (B, H, N) single-token step
            read = torch.einsum("bhn,bhnp->bhp", c_e, anchor)
            return read * beta.reshape(1, -1, 1)
        if c_e.ndim == 4:      # (B, L, H, N) sequence
            read = torch.einsum("blhn,bhnp->blhp", c_e, anchor)
            return read * beta.reshape(1, 1, -1, 1)
        raise ValueError(f"_anchor_read() got unexpected shape {tuple(c_e.shape)}")

    def get_orthogonal_blocks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the input-independent orthogonal rotation blocks R^w and R^e.

        Returns:
            Tuple (R_w, R_e), each of shape (H, nb, k, k), satisfying
            R^T R = I_k via the Cayley transform of skew-symmetric K = M - M^T.
            When `config.use_cayley_rotation` is False (o_cayley_rotation`
            ablation), both memories return the identity R = I_k so that the state
            transition degenerates to pure scalar decay while `cayley_m_*` remain
            in the parameter set for budget parity.
        """
        if not self.config.use_cayley_rotation:
            identity = torch.eye(
                self.k, device=self.cayley_m_w.device, dtype=self.cayley_m_w.dtype
            ).expand(self.n_heads, self.nb, self.k, self.k)
            return identity, identity
        r_w = cayley(self.cayley_m_w)
        r_e = cayley(self.cayley_m_e)
        return r_w, r_e

    def _compute_gate_e(self, u: torch.Tensor) -> torch.Tensor:
        """Compute the episodic write gate g_t^e for a tensor with trailing dim D_inner.

        Args:
            u: Post-conv projected input of shape (..., D_inner). The returned gate
                has shape (..., H) and broadcasts against (B, H) and (B, L, H) usage.

        Returns:
            Episodic write gate of shape (..., H):
              - `single_scale_memory` (`use_dual_memory=False`): all ones, i.e. an
                unconditional write into the second (fast) memory branch.
              - `no_importance_gate` (`use_importance_gate=False`): the constant
                `sigma(episodic_gate_bias_init)` broadcast over tokens and heads.
                It is input-independent and carries no gradient, isolating the
                contribution of *learned* selective writing.
              - otherwise: the learned sigmoid gate `sigma(W_g u + b_g)`.
        """
        shape = (*u.shape[:-1], self.n_heads)
        if not self.config.use_dual_memory:
            return torch.ones(shape, device=u.device, dtype=u.dtype)
        if not self.config.use_importance_gate:
            const = torch.sigmoid(
                torch.tensor(float(self.config.episodic_gate_bias_init), dtype=torch.float32)
            )
            return const.to(device=u.device, dtype=u.dtype).expand(shape)
        return torch.sigmoid(self.proj_g_e(u) + self.bias_g_e)

    def compute_transition_matrices(
        self, u_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize full block-diagonal transition matrices A_t^w and A_t^e for inspection/testing.

        Args:
            u_t: Post-conv projected input tensor of shape (B, D_inner).

        Returns:
            Tuple (A_w, A_e), each of shape (B, H, N, N), where the j-th k x k
            diagonal block is alpha_t^{m,j} * R^{m,j}.
        """
        bsz = u_t.shape[0]
        h, nb = self.n_heads, self.nb

        alpha_w_logits = (
            self.proj_alpha_w(u_t).reshape(bsz, h, nb) + self.bias_alpha_w.unsqueeze(0)
        )
        alpha_e_logits = (
            self.proj_alpha_e(u_t).reshape(bsz, h, nb) + self.bias_alpha_e.unsqueeze(0)
        )
        alpha_w = torch.exp(-F.softplus(alpha_w_logits))  # (B, H, nb)
        alpha_e = torch.exp(-F.softplus(alpha_e_logits))  # (B, H, nb)

        r_w, r_e = self.get_orthogonal_blocks()  # (H, nb, k, k)
        blocks_w = alpha_w.unsqueeze(-1).unsqueeze(-1) * r_w.unsqueeze(0)  # (B, H, nb, k, k)
        blocks_e = alpha_e.unsqueeze(-1).unsqueeze(-1) * r_e.unsqueeze(0)  # (B, H, nb, k, k)

        a_w = build_block_diagonal(blocks_w)  # (B, H, N, N)
        a_e = build_block_diagonal(blocks_e)  # (B, H, N, N)
        return a_w, a_e

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SaraState:
        """Allocate a zero-initialized recurrent SaraState.

        Args:
            batch_size: Batch size B.
            device: Optional device (defaults to module parameter device).
            dtype: Optional dtype (defaults to module parameter dtype).

        Returns:
            Zero-initialized SaraState with working (B, H, N, P),
            episodic (B, H, N, P), and conv_cache (B, D_inner, d_conv - 1).
        """
        if device is None:
            device = self.in_proj.weight.device
        if dtype is None:
            dtype = self.in_proj.weight.dtype
        return SaraState.zeros(
            self.config, batch_size=batch_size, device=device, dtype=dtype
        )

    def _apply_write_norm(
        self, b_tensor: torch.Tensor, alpha_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Fold (1 - alpha_t^{m,j}) into B_t^{m,j} when write_norm == 'one_minus_alpha'.

        Args:
            b_tensor: Write key tensor of shape (..., H, N) where N = nb * k.
            alpha_tensor: Block decay tensor of shape (..., H, nb).

        Returns:
            Normalized write key tensor of shape (..., H, N).
        """
        if self.config.write_norm == "none":
            return b_tensor
        *lead_dims, h, n = b_tensor.shape
        b_blocks = b_tensor.reshape(*lead_dims, h, self.nb, self.k)
        scale = (1.0 - alpha_tensor).unsqueeze(-1)  # (..., H, nb, 1)
        return (b_blocks * scale).reshape(*lead_dims, h, n)

    def _conv_step(
        self, u_pre_t: torch.Tensor, conv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one causal step of the depthwise 1D convolution and update conv_cache.

        Args:
            u_pre_t: Current pre-convolution vector of shape (B, D_inner).
            conv_cache: Rolling buffer of previous (d_conv - 1) pre-convolution
                vectors, shape (B, D_inner, d_conv - 1).

        Returns:
            Tuple (u_t, new_conv_cache) where:
                - u_t: Post-conv + SiLU vector of shape (B, D_inner).
                - new_conv_cache: Updated rolling buffer of shape (B, D_inner, d_conv - 1).
        """
        if self.d_conv > 1:
            window = torch.cat([conv_cache, u_pre_t.unsqueeze(-1)], dim=-1)
            new_conv_cache = window[:, :, 1:]
        else:
            window = u_pre_t.unsqueeze(-1)
            new_conv_cache = conv_cache

        weight = self.conv1d.weight.squeeze(1)  # (D_inner, d_conv)
        conv_out = (window * weight.unsqueeze(0)).sum(dim=-1)  # (B, D_inner)
        if self.conv1d.bias is not None:
            conv_out = conv_out + self.conv1d.bias.unsqueeze(0)

        u_t = F.silu(conv_out)
        return u_t, new_conv_cache

    def _conv_sequence(
        self, u_pre: torch.Tensor, conv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run causal depthwise 1D convolution over a full sequence and update conv_cache.

        Args:
            u_pre: Pre-convolution sequence of shape (B, L, D_inner).
            conv_cache: Initial rolling buffer of shape (B, D_inner, d_conv - 1).

        Returns:
            Tuple (u, new_conv_cache) where:
                - u: Post-conv + SiLU sequence of shape (B, L, D_inner).
                - new_conv_cache: Updated rolling buffer of shape (B, D_inner, d_conv - 1).
        """
        bsz, seq_len, _ = u_pre.shape
        if seq_len == 0:
            return u_pre, conv_cache.clone()

        u_pre_t = u_pre.transpose(1, 2)  # (B, D_inner, L)
        if self.d_conv > 1:
            padded = torch.cat([conv_cache, u_pre_t], dim=-1)  # (B, D_inner, d_conv - 1 + L)
            new_conv_cache = padded[:, :, -(self.d_conv - 1) :]
        else:
            padded = u_pre_t
            new_conv_cache = conv_cache

        conv_out = self.conv1d(padded)  # (B, D_inner, L)
        u = F.silu(conv_out.transpose(1, 2))  # (B, L, D_inner)
        return u, new_conv_cache

    def _ssm_step_from_u(
        self,
        u_t: torch.Tensor,
        z_t: torch.Tensor,
        working_state: torch.Tensor,
        episodic_state: torch.Tensor,
        r_w: torch.Tensor,
        r_e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute a single recurrent SSM step given post-conv u_t and gate branch z_t.

        Args:
            u_t: Post-convolution projected input of shape (B, D_inner).
            z_t: Gate branch vector of shape (B, D_inner).
            working_state: Previous working memory S_{t-1}^w of shape (B, H, N, P).
            episodic_state: Previous episodic memory S_{t-1}^e of shape (B, H, N, P).
            r_w: Orthogonal working blocks R^w of shape (H, nb, k, k).
            r_e: Orthogonal episodic blocks R^e of shape (H, nb, k, k).

        Returns:
            Tuple (out_t, new_working_state, new_episodic_state) where:
                - out_t: Output token vector of shape (B, D_model).
                - new_working_state: S_t^w of shape (B, H, N, P).
                - new_episodic_state: S_t^e of shape (B, H, N, P).
        """
        bsz = u_t.shape[0]
        h = self.n_heads
        p = self.d_head
        nb = self.nb
        k = self.k
        n = self.d_state

        # Per-head input value x_t in R^{B x H x P}
        x_t = u_t.reshape(bsz, h, p)

        # Input-dependent B_t^m, C_t^m in R^{B x H x N}
        b_w = self.proj_b_w(u_t).reshape(bsz, h, n)
        c_w = self.proj_c_w(u_t).reshape(bsz, h, n)
        b_e = self.proj_b_e(u_t).reshape(bsz, h, n)
        c_e = self.proj_c_e(u_t).reshape(bsz, h, n)

        # Block-wise scalar decays alpha_t^{m,j} in (0, 1)^{B x H x nb}
        alpha_w_logits = (
            self.proj_alpha_w(u_t).reshape(bsz, h, nb) + self.bias_alpha_w.unsqueeze(0)
        )
        alpha_e_logits = (
            self.proj_alpha_e(u_t).reshape(bsz, h, nb) + self.bias_alpha_e.unsqueeze(0)
        )
        alpha_w = torch.exp(-F.softplus(alpha_w_logits))  # (B, H, nb)
        alpha_e = torch.exp(-F.softplus(alpha_e_logits))  # (B, H, nb)

        # Optional write normalization: fold (1 - alpha_t^{m,j}) into B_t^{m,j}
        b_w = self._apply_write_norm(b_w, alpha_w)
        b_e = self._apply_write_norm(b_e, alpha_e)

        # Episodic importance write gate g_t^e in (0, 1)^{B x H}; working uses g_t^w = 1
        g_e = self._compute_gate_e(u_t)  # (B, H)

        # Block-diagonal transition A_t^m S_{t-1}^m and state update ALWAYS in float32
        # (or float64 when running in fp64) even under bf16/fp16 autocast (the design notes.
        ssm_dtype = torch.float64 if u_t.dtype == torch.float64 else torch.float32
        x_t_ssm = x_t.to(dtype=ssm_dtype)
        b_w_ssm = b_w.to(dtype=ssm_dtype)
        c_w_ssm = c_w.to(dtype=ssm_dtype)
        b_e_ssm = b_e.to(dtype=ssm_dtype)
        c_e_ssm = c_e.to(dtype=ssm_dtype)
        alpha_w_ssm = alpha_w.to(dtype=ssm_dtype)
        alpha_e_ssm = alpha_e.to(dtype=ssm_dtype)
        g_e_ssm = g_e.to(dtype=ssm_dtype)

        s_w_blocks = working_state.to(dtype=ssm_dtype).reshape(bsz, h, nb, k, p)
        s_e_blocks = episodic_state.to(dtype=ssm_dtype).reshape(bsz, h, nb, k, p)

        rot_s_w = torch.einsum("hjkl,bhjlp->bhjkp", r_w.to(dtype=ssm_dtype), s_w_blocks)
        rot_s_e = torch.einsum("hjkl,bhjlp->bhjkp", r_e.to(dtype=ssm_dtype), s_e_blocks)

        decayed_w = (alpha_w_ssm.unsqueeze(-1).unsqueeze(-1) * rot_s_w).reshape(
            bsz, h, n, p
        )
        decayed_e = (alpha_e_ssm.unsqueeze(-1).unsqueeze(-1) * rot_s_e).reshape(
            bsz, h, n, p
        )

        # Outer product write terms: B_t^m x_t^T in R^{B x H x N x P}.
        # With use_delta_rule=True the write is error-correcting: the model first
        # reads the value currently stored under the present key from the *decayed*
        # state (C_t^T A_t S_{t-1}) and writes only the residual (x_t - prediction),
        # so a repeated key overwrites its previous value instead of accumulating.
        if self.config.use_delta_rule:
            gate_w = torch.ones_like(g_e_ssm)
            write_w = delta_rule_write(b_w_ssm, c_w_ssm, x_t_ssm, decayed_w, gate_w)
            write_e = delta_rule_write(b_e_ssm, c_e_ssm, x_t_ssm, decayed_e, g_e_ssm)
        else:
            write_w = b_w_ssm.unsqueeze(-1) * x_t_ssm.unsqueeze(-2)  # g_t^w = 1
            write_e = g_e_ssm.unsqueeze(-1).unsqueeze(-1) * (
                b_e_ssm.unsqueeze(-1) * x_t_ssm.unsqueeze(-2)
            )

        # Recurrent state updates: S_t^m = A_t^m S_{t-1}^m + g_t^m * (B_t^m x_t^T)
        new_working = decayed_w + write_w
        new_episodic = decayed_e + write_e

        # Readout: y_t = sum_m C_t^{m T} S_t^m + D * x_t in R^{B x H x P}
        read_w = torch.einsum("bhn,bhnp->bhp", c_w_ssm, new_working).to(dtype=u_t.dtype)
        read_e = torch.einsum("bhn,bhnp->bhp", c_e_ssm, new_episodic).to(dtype=u_t.dtype)
        anchor_read = self._anchor_read(c_e_ssm)
        if anchor_read is not None:
            read_e = read_e + anchor_read.to(dtype=read_e.dtype)
        y_t = read_w + read_e + self.d_skip.to(dtype=u_t.dtype).reshape(1, h, 1) * x_t  # (B, H, P)

        # Flatten heads -> (B, D_inner), apply RMSNorm(y * SiLU(z)) + out_proj
        y_flat = y_t.reshape(bsz, self.d_inner)
        gated = y_flat * F.silu(z_t)
        normed = self.rms_norm(gated)
        out_t = self.out_proj(normed)  # (B, D_model)

        return out_t, new_working, new_episodic

    def step(
        self,
        x_t: torch.Tensor,
        state: SaraState | None = None,
        freeze_conv: bool = False,
    ) -> tuple[torch.Tensor, SaraState]:
        """Perform single-token recurrent inference step.

        Args:
            x_t: Single-step input tensor of shape (B, D_model).
            state: Previous recurrent state SaraState. If None, initialized to zeros.

        Returns:
            Tuple (out_t, new_state) where:
                - out_t: Single-step output tensor of shape (B, D_model).
                - new_state: Updated SaraState with working (B, H, N, P),
                  episodic (B, H, N, P), and conv_cache (B, D_inner, d_conv - 1).
        """
        if x_t.ndim != 2 or x_t.shape[-1] != self.d_model:
            raise ValueError(
                f"step() expects x_t of shape (B, {self.d_model}), got {tuple(x_t.shape)}"
            )

        bsz = x_t.shape[0]
        if state is None:
            state = self.init_state(bsz, device=x_t.device, dtype=x_t.dtype)

        zx_t = self.in_proj(x_t)  # (B, 2 * D_inner)
        z_t, u_pre_t = zx_t.chunk(2, dim=-1)  # each (B, D_inner)

        u_t, new_conv_cache = self._conv_step(u_pre_t, state.conv_cache)
        if freeze_conv:
            # ponder cycling: ponder steps must not advance the local convolution window of the
            # last real tokens.
            new_conv_cache = state.conv_cache
        r_w, r_e = self.get_orthogonal_blocks()

        out_t, new_working, new_episodic = self._ssm_step_from_u(
            u_t=u_t,
            z_t=z_t,
            working_state=state.working,
            episodic_state=state.episodic,
            r_w=r_w,
            r_e=r_e,
        )

        new_state = SaraState(
            working=new_working,
            episodic=new_episodic,
            conv_cache=new_conv_cache,
        )
        return out_t, new_state

    def forward_reference(
        self,
        x: torch.Tensor,
        state: SaraState | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, SaraState]:
        """Run the exact step-1 token-by-token Python loop over `step()`.

        Args:
            x: Input sequence tensor of shape (B, L, D_model).
            state: Optional initial SaraState. If None, initialized to zeros.
            return_state: If True, returns `(y, final_state)`; otherwise returns `y`.

        Returns:
            Output tensor `y` of shape (B, L, D_model), or `(y, final_state)` if
            `return_state` is True.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"forward_reference() expects x of shape (B, L, {self.d_model}), got {tuple(x.shape)}"
            )

        bsz, seq_len, _ = x.shape
        if state is None:
            state = self.init_state(bsz, device=x.device, dtype=x.dtype)

        cur_state = state
        outputs: list[torch.Tensor] = []
        for t in range(seq_len):
            out_t, cur_state = self.step(x[:, t, :], cur_state)
            outputs.append(out_t)

        y = (
            torch.stack(outputs, dim=1)
            if seq_len > 0
            else x.new_empty((bsz, 0, self.d_model))
        )

        if return_state:
            return y, cur_state
        return y

    def forward_chunkwise(
        self,
        x: torch.Tensor,
        state: SaraState | None = None,
        return_state: bool = False,
        chunk_size: int | None = None,
        freeze_conv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, SaraState]:
        """Run the chunkwise-parallel forward pass over sequence `x`.

        Args:
            x: Input sequence tensor of shape (B, L, D_model).
            state: Optional initial SaraState. If None, initialized to zeros.
            return_state: If True, returns `(y, final_state)`; otherwise returns `y`.
            chunk_size: Optional chunk size override (defaults to `self.config.chunk_size`).

        Returns:
            Output tensor `y` of shape (B, L, D_model), or `(y, final_state)` if
            `return_state` is True.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"forward_chunkwise() expects x of shape (B, L, {self.d_model}), got {tuple(x.shape)}"
            )

        bsz, seq_len, _ = x.shape
        if state is None:
            state = self.init_state(bsz, device=x.device, dtype=x.dtype)

        if seq_len == 0:
            empty_y = x.new_empty((bsz, 0, self.d_model))
            return (empty_y, state.clone()) if return_state else empty_y

        lc = self.config.chunk_size if chunk_size is None else chunk_size
        h = self.n_heads
        p = self.d_head
        nb = self.nb
        n = self.d_state

        # 1. Input projection across full sequence: (B, L, 2 * D_inner)
        zx = self.in_proj(x)
        z, u_pre = zx.chunk(2, dim=-1)  # each (B, L, D_inner)

        # 2. Causal depthwise 1D convolution
        u, new_conv_cache = self._conv_sequence(u_pre, state.conv_cache)  # (B, L, D_inner)
        if freeze_conv:
            new_conv_cache = state.conv_cache

        # 3. Sequence-wide dynamic projections from u in R^{B x L x D_inner}
        x_heads = u.reshape(bsz, seq_len, h, p)
        b_w = self.proj_b_w(u).reshape(bsz, seq_len, h, n)
        c_w = self.proj_c_w(u).reshape(bsz, seq_len, h, n)
        b_e = self.proj_b_e(u).reshape(bsz, seq_len, h, n)
        c_e = self.proj_c_e(u).reshape(bsz, seq_len, h, n)

        alpha_w_logits = (
            self.proj_alpha_w(u).reshape(bsz, seq_len, h, nb)
            + self.bias_alpha_w.reshape(1, 1, h, nb)
        )
        alpha_e_logits = (
            self.proj_alpha_e(u).reshape(bsz, seq_len, h, nb)
            + self.bias_alpha_e.reshape(1, 1, h, nb)
        )
        log_alpha_w = -F.softplus(alpha_w_logits)
        log_alpha_e = -F.softplus(alpha_e_logits)
        alpha_w = torch.exp(log_alpha_w)
        alpha_e = torch.exp(log_alpha_e)

        b_w = self._apply_write_norm(b_w, alpha_w)
        b_e = self._apply_write_norm(b_e, alpha_e)

        g_w = torch.ones((bsz, seq_len, h), device=x.device, dtype=u.dtype)
        g_e = self._compute_gate_e(u)  # (B, L, H)

        if getattr(self, "return_diagnostics", False):
            self.last_gate_e = g_e.detach().cpu()

        # 4. Orthogonal transition blocks R^w, R^e in R^{H x nb x k x k}
        r_w, r_e = self.get_orthogonal_blocks()

        # 5. Independent scans for working and episodic memories. With the delta rule
        #    the write depends on the current readout, so the exact sequential
        #    delta scan replaces the block-linear chunkwise scan (same math, same
        #    result; see `ssm_scan_delta`).
        if self.config.use_delta_rule:
            y_w, final_w = ssm_scan_delta(
                x=x_heads,
                b=b_w,
                c=c_w,
                alpha=alpha_w,
                g=g_w,
                r=r_w,
                init_state=state.working,
            )
            y_e, final_e = ssm_scan_delta(
                x=x_heads,
                b=b_e,
                c=c_e,
                alpha=alpha_e,
                g=g_e,
                r=r_e,
                init_state=state.episodic,
            )
        else:
            y_w, final_w = ssm_scan_chunkwise(
                x=x_heads,
                b=b_w,
                c=c_w,
                alpha=alpha_w,
                g=g_w,
                r=r_w,
                init_state=state.working,
                chunk_size=lc,
                log_alpha=log_alpha_w,
            )
            y_e, final_e = ssm_scan_chunkwise(
                x=x_heads,
                b=b_e,
                c=c_e,
                alpha=alpha_e,
                g=g_e,
                r=r_e,
                init_state=state.episodic,
                chunk_size=lc,
                log_alpha=log_alpha_e,
            )

        # 6. Combine readouts + skip connection, gated RMSNorm, and output projection
        if self.ponder_beta is not None and self._prompt_anchor is not None:
            anchor_read = self._anchor_read(
                c_e.reshape(bsz, seq_len, h, n) if c_e.shape[-1] != n else c_e
            )
            if anchor_read is not None:
                y_e = y_e + anchor_read.to(dtype=y_e.dtype)
        y_heads = y_w + y_e + self.d_skip.reshape(1, 1, h, 1) * x_heads  # (B, L, H, P)
        y_flat = y_heads.reshape(bsz, seq_len, self.d_inner)
        gated = y_flat * F.silu(z)
        normed = self.rms_norm(gated)
        out = self.out_proj(normed)  # (B, L, D_model)

        final_state = SaraState(
            working=final_w,
            episodic=final_e,
            conv_cache=new_conv_cache,
        )
        if return_state:
            return out, final_state
        return out

    def horizon_reads(
        self,
        x: torch.Tensor,
        deltas: Sequence[int],
        *,
        grad_scale_rho: float = 1.0,
        decay: str = "full",
        chunk_size: int | None = None,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """Read the episodic memory at several horizons ``Delta`` (SARA-HORIZON).

        The state is **never materialised**: for each ``Delta`` the episodic read key is
        counter-rotated by ``(R^Delta)^T`` (and scaled by ``Lambda^Delta`` when
        ``decay="full"``) and fed to the existing ``ssm_scan_chunkwise`` kernel with the
        same write path, so the trajectory is the one the model actually builds for ``x``.

        Every tensor that feeds the state read passes through :func:`grad_scale`, so the
        ESL loss reaches the backbone scaled by ``rho`` (``rho=0`` -> no gradient at all).

        Args:
            x: Mixer input of shape (B, L, D_model) (the same tensor the block receives).
            deltas: Horizon offsets ``Delta >= 1``.
            grad_scale_rho: Backward multiplier applied to the whole horizon read.
            decay: ``"full"`` applies ``Lambda^Delta``; ``"none"`` applies rotation only.
            chunk_size: Optional chunk-size override.

        Returns:
            Tuple ``(reads, gate)`` where ``reads[Delta]`` has shape (B, L, H*P) and
            ``gate`` is the episodic write gate of shape (B, L, H).
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"horizon_reads() expects x of shape (B, L, {self.d_model}), got {tuple(x.shape)}"
            )
        bsz, seq_len, _ = x.shape
        if seq_len == 0:
            empty = x.new_empty((bsz, 0, self.d_inner))
            return {int(d): empty for d in deltas}, x.new_empty((bsz, 0, self.n_heads))

        h = self.n_heads
        p = self.d_head
        nb = self.nb
        n = self.d_state
        lc = self.config.chunk_size if chunk_size is None else chunk_size

        # Same input path as forward_chunkwise (fresh cache -> same causal conv output).
        _z, u_pre = self.in_proj(x).chunk(2, dim=-1)
        u, _ = self._conv_sequence(
            u_pre, torch.zeros((bsz, self.d_inner, self.d_conv - 1), device=x.device, dtype=x.dtype)
        )

        x_heads = u.reshape(bsz, seq_len, h, p)
        b_e = self.proj_b_e(u).reshape(bsz, seq_len, h, n)
        c_e = self.proj_c_e(u).reshape(bsz, seq_len, h, n)
        alpha_e_logits = (
            self.proj_alpha_e(u).reshape(bsz, seq_len, h, nb)
            + self.bias_alpha_e.reshape(1, 1, h, nb)
        )
        alpha_e = torch.exp(-F.softplus(alpha_e_logits))
        b_e = self._apply_write_norm(b_e, alpha_e)
        g_e = self._compute_gate_e(u)

        _r_w, r_e = self.get_orthogonal_blocks()
        max_delta = max(int(d) for d in deltas)
        r_pows = compute_rotation_powers(r_e, max_power=max_delta)

        # Everything that carries the ESL gradient back into the backbone is scaled here.
        x_s = grad_scale(x_heads, grad_scale_rho)
        b_s = grad_scale(b_e, grad_scale_rho)
        c_s = grad_scale(c_e, grad_scale_rho)
        a_s = grad_scale(alpha_e, grad_scale_rho)
        g_s = grad_scale(g_e, grad_scale_rho)

        reads: dict[int, torch.Tensor] = {}
        for delta in sorted(int(d) for d in deltas):
            c_shifted = shift_episodic_query(
                c_s.reshape(bsz, seq_len, h, nb, self.k),
                r_pows[delta],
                a_s,
                delta,
                decay=decay,
            ).reshape(bsz, seq_len, h, n)
            y_delta, _ = ssm_scan_chunkwise(
                x=x_s,
                b=b_s,
                c=c_shifted,
                alpha=a_s,
                g=g_s,
                r=r_e,
                init_state=None,
                chunk_size=lc,
            )
            reads[delta] = y_delta.reshape(bsz, seq_len, self.d_inner)
        return reads, g_e

    def forward(
        self,
        x: torch.Tensor,
        state: SaraState | None = None,
        return_state: bool = False,
        freeze_conv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, SaraState]:
        """Run forward pass using chunkwise scan if `config.use_chunkwise` is True, else reference loop.

        Args:
            x: Input sequence tensor of shape (B, L, D_model).
            state: Optional initial SaraState. If None, initialized to zeros.
            return_state: If True, returns `(y, final_state)`; otherwise returns `y`.

        Returns:
            If `return_state` is False:
                Output sequence tensor `y` of shape (B, L, D_model).
            If `return_state` is True:
                Tuple `(y, final_state)` where `y` has shape (B, L, D_model) and
                `final_state` is the terminal `SaraState`.
        """
        if self.config.use_chunkwise:
            return self.forward_chunkwise(
                x, state=state, return_state=return_state, freeze_conv=freeze_conv
            )
        return self.forward_reference(x, state=state, return_state=return_state)
