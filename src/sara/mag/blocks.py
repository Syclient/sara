"""Core building blocks for Syclient MAG (`SaraMAGModel`).

Contains:
- `StepLoRALinear`: Per-recurrent-step low-rank adapter wrapping a base linear layer.
- `AdaLNZeroModulator`: Step-conditioned AdaLN-Zero shift/scale/gate modulator.
- `SwiGLUFFN`: SwiGLU feed-forward network (with optional `StepLoRA` in core layers).
- `SaraMAGBlock`: Pre-norm residual block pairing memory layers with `SwiGLUFFN`
  and optional `AdaLN-Zero` modulation.
- `AdaptiveHaltingGate`: ACT / Ponder-style halting probability gate.
- `InternalCriticHead`: Lightweight latent consistency / value head.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.mag.config import SaraMAGConfig
from sara.mag.delta_rule import DeltaRuleState, GatedDeltaRuleLayer
from sara.mag.episodic_memory import EpisodicMemoryLayer, EpisodicState


@dataclass
class BlockState:
    """Combined O(1) Dual-Layer Memory state (L1 Delta-Rule + L2 Episodic Memory)."""

    delta_state: DeltaRuleState
    episodic_state: EpisodicState | None = None

    def state_bytes(self) -> int:
        total = self.delta_state.state_bytes()
        if self.episodic_state is not None:
            total += self.episodic_state.state_bytes()
        return total

    def detach(self) -> BlockState:
        return BlockState(
            delta_state=self.delta_state.detach(),
            episodic_state=(
                self.episodic_state.detach() if self.episodic_state is not None else None
            ),
        )

    def clone(self) -> BlockState:
        return BlockState(
            delta_state=self.delta_state.clone(),
            episodic_state=(
                self.episodic_state.clone() if self.episodic_state is not None else None
            ),
        )

    def select_active(
        self, active_mask: torch.Tensor, fallback: BlockState
    ) -> BlockState:
        ep_state: EpisodicState | None = None
        if self.episodic_state is not None and fallback.episodic_state is not None:
            ep_state = self.episodic_state.select_active(
                active_mask, fallback.episodic_state
            )
        elif self.episodic_state is not None:
            ep_state = self.episodic_state
        return BlockState(
            delta_state=self.delta_state.select_active(
                active_mask, fallback.delta_state
            ),
            episodic_state=ep_state,
        )

    def repeat_interleave(self, repeats: int, dim: int = 0) -> BlockState:
        return BlockState(
            delta_state=self.delta_state.repeat_interleave(repeats, dim=dim),
            episodic_state=(
                self.episodic_state.repeat_interleave(repeats, dim=dim)
                if self.episodic_state is not None
                else None
            ),
        )

    def index_select(self, indices: torch.Tensor, dim: int = 0) -> BlockState:
        return BlockState(
            delta_state=self.delta_state.index_select(indices, dim=dim),
            episodic_state=(
                self.episodic_state.index_select(indices, dim=dim)
                if self.episodic_state is not None
                else None
            ),
        )


class StepLoRALinear(nn.Module):
    """Per-recurrent-step Low-Rank Adapter (`StepLoRA`) wrapping a base `nn.Linear`.

    For active recurrent step `r`, computes:
        y = base(x) + (alpha / rank) * ((x @ A_r) @ B_r)
    where `A_r` has shape `(in_features, rank)` and `B_r` has shape `(rank, out_features)`.
    `B_r` is zero-initialized so each recurrent step starts from the shared base weights.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        max_steps: int,
        rank: int,
        alpha: float = 16.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.max_steps = max_steps
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.lora_A = nn.Parameter(torch.empty(max_steps, in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(max_steps, rank, out_features))
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        """Kaiming-uniform init for A_r and exact zero init for B_r."""
        bound = 1.0 / math.sqrt(float(self.in_features))
        nn.init.uniform_(self.lora_A, -bound, bound)
        nn.init.zeros_(self.lora_B)

    def _select_ab(
        self,
        step_idx: int,
        total_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select (or smoothly interpolate when R > R_max) per-step LoRA matrices."""
        if step_idx < self.max_steps:
            return self.lora_A[step_idx], self.lora_B[step_idx]
        if self.max_steps == 1 or total_steps is None or total_steps <= 1:
            return self.lora_A[-1], self.lora_B[-1]
        pos = min(
            float(self.max_steps - 1),
            float(step_idx) * float(self.max_steps - 1) / float(total_steps - 1),
        )
        lo = int(math.floor(pos))
        hi = min(self.max_steps - 1, lo + 1)
        w = pos - lo
        if lo == hi or w == 0.0:
            return self.lora_A[lo], self.lora_B[lo]
        A = (1.0 - w) * self.lora_A[lo] + w * self.lora_A[hi]
        B = (1.0 - w) * self.lora_B[lo] + w * self.lora_B[hi]
        return A, B

    def forward(
        self,
        x: torch.Tensor,
        step_idx: int | None = None,
        total_steps: int | None = None,
    ) -> torch.Tensor:
        out = self.base(x)
        if step_idx is None:
            return out
        A_r, B_r = self._select_ab(step_idx, total_steps=total_steps)
        A_r = A_r.to(dtype=x.dtype)
        B_r = B_r.to(dtype=x.dtype)
        delta = torch.matmul(torch.matmul(x, A_r), B_r)
        return out + (self.scaling * delta)


class AdaLNZeroModulator(nn.Module):
    """Step-conditioned AdaLN-Zero modulation MLP for `SaraMAGBlock`.

    Maps a recurrent step embedding `e_r` of shape `(D,)` (or `(..., D)`) to
    six modulation vectors `(gamma1, beta1, alpha1, gamma2, beta2, alpha2)` of shape `(..., D)`:
      - Sub-block 1 (memory): `h = x + alpha1 * mem(norm1(x) * (1 + gamma1) + beta1)`
      - Sub-block 2 (FFN):    `y = h + alpha2 * ffn(norm2(h) * (1 + gamma2) + beta2)`

    Output projection weights are zero-initialized and residual gate biases are
    initialized to `config.adaln_gate_init` so additional recurrent steps start
    as stable near-identity mappings while preserving clean gradient flow on step 0.
    """

    def __init__(self, config: SaraMAGConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.hidden_size = config.adaln_hidden_size
        self.gate_init = float(config.adaln_gate_init)

        self.fc1 = nn.Linear(self.d_model, self.hidden_size, bias=True)
        self.fc2 = nn.Linear(self.hidden_size, 6 * self.d_model, bias=True)
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Zero-initialize output projection and set near-identity residual gate biases."""
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        with torch.no_grad():
            d = self.d_model
            # Indices: [0:d]=gamma1, [d:2d]=beta1, [2d:3d]=alpha1,
            #          [3d:4d]=gamma2, [4d:5d]=beta2, [5d:6d]=alpha2
            self.fc2.bias[2 * d : 3 * d].fill_(self.gate_init)
            self.fc2.bias[5 * d : 6 * d].fill_(self.gate_init)

    def forward(
        self, step_cond: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        h = F.silu(self.fc1(step_cond))
        mods = self.fc2(h)
        g1, b1, a1, g2, b2, a2 = mods.chunk(6, dim=-1)
        return g1, b1, a1, g2, b2, a2


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network: `down_proj(silu(gate_proj(x)) * up_proj(x))`.

    When `use_step_lora=True` (in Recurrent Core layers), wraps `gate_proj`,
    `up_proj`, and `down_proj` with `StepLoRALinear` adapters indexed by `step_idx`.
    """

    def __init__(self, config: SaraMAGConfig, use_step_lora: bool = False) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.hidden_size = int(config.ffn_hidden_size)
        self.use_step_lora = bool(use_step_lora and config.use_step_lora and config.step_lora_rank > 0)

        if self.use_step_lora:
            self.gate_proj: nn.Module = StepLoRALinear(
                self.d_model,
                self.hidden_size,
                max_steps=config.max_recurrent_steps,
                rank=config.step_lora_rank,
                alpha=config.step_lora_alpha,
                bias=config.bias,
            )
            self.up_proj: nn.Module = StepLoRALinear(
                self.d_model,
                self.hidden_size,
                max_steps=config.max_recurrent_steps,
                rank=config.step_lora_rank,
                alpha=config.step_lora_alpha,
                bias=config.bias,
            )
            self.down_proj: nn.Module = StepLoRALinear(
                self.hidden_size,
                self.d_model,
                max_steps=config.max_recurrent_steps,
                rank=config.step_lora_rank,
                alpha=config.step_lora_alpha,
                bias=config.bias,
            )
        else:
            self.gate_proj = nn.Linear(self.d_model, self.hidden_size, bias=config.bias)
            self.up_proj = nn.Linear(self.d_model, self.hidden_size, bias=config.bias)
            self.down_proj = nn.Linear(self.hidden_size, self.d_model, bias=config.bias)

    def forward(
        self,
        x: torch.Tensor,
        step_idx: int | None = None,
        total_steps: int | None = None,
    ) -> torch.Tensor:
        if self.use_step_lora:
            gate = self.gate_proj(x, step_idx=step_idx, total_steps=total_steps)
            up = self.up_proj(x, step_idx=step_idx, total_steps=total_steps)
            return self.down_proj(
                F.silu(gate) * up, step_idx=step_idx, total_steps=total_steps
            )
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SaraMAGBlock(nn.Module):
    """Pre-RMSNorm residual block with Dual-Layer O(1) Memory (L1 Gated Delta-Rule +
    L2 Persistent Episodic Memory), SwiGLU FFN, and (in Recurrent Core blocks)
    step-conditioned AdaLN-Zero + StepLoRA.
    """

    def __init__(self, config: SaraMAGConfig, is_core: bool = False) -> None:
        super().__init__()
        self.is_core = is_core
        self.attn_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.delta_rule = GatedDeltaRuleLayer(config)
        if config.use_episodic_memory:
            self.episodic_memory: EpisodicMemoryLayer | None = EpisodicMemoryLayer(config)
        else:
            self.episodic_memory = None
        self.ffn_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFFN(config, use_step_lora=is_core)

        if is_core and config.use_adaln_zero:
            self.adaln_mod: AdaLNZeroModulator | None = AdaLNZeroModulator(config)
        else:
            self.adaln_mod = None

    def _run_dual_memory(
        self,
        normed_x: torch.Tensor,
        past_state: BlockState | None,
        use_chunkwise: bool | None,
    ) -> tuple[torch.Tensor, BlockState]:
        delta_past = past_state.delta_state if past_state is not None else None
        ep_past = past_state.episodic_state if past_state is not None else None

        l1_out, new_delta = self.delta_rule(
            normed_x, past_state=delta_past, use_chunkwise=use_chunkwise
        )
        if self.episodic_memory is not None:
            l2_out, new_ep = self.episodic_memory(
                normed_x, past_state=ep_past, use_chunkwise=use_chunkwise
            )
            mem_out = l1_out + l2_out
        else:
            new_ep = None
            mem_out = l1_out
        return mem_out, BlockState(delta_state=new_delta, episodic_state=new_ep)

    def forward(
        self,
        x: torch.Tensor,
        past_state: BlockState | None = None,
        use_chunkwise: bool | None = None,
        step_cond: torch.Tensor | None = None,
        step_idx: int | None = None,
        total_steps: int | None = None,
    ) -> tuple[torch.Tensor, BlockState]:
        if self.adaln_mod is not None and step_cond is not None:
            g1, b1, a1, g2, b2, a2 = self.adaln_mod(step_cond.to(dtype=x.dtype))
            # Broadcast (D,) -> (1, 1, D)
            g1 = g1.view(1, 1, -1)
            b1 = b1.view(1, 1, -1)
            a1 = a1.view(1, 1, -1)
            g2 = g2.view(1, 1, -1)
            b2 = b2.view(1, 1, -1)
            a2 = a2.view(1, 1, -1)

            normed1 = self.attn_norm(x) * (1.0 + g1) + b1
            mem_out, new_state = self._run_dual_memory(
                normed1, past_state=past_state, use_chunkwise=use_chunkwise
            )
            h = x + a1 * mem_out

            normed2 = self.ffn_norm(h) * (1.0 + g2) + b2
            ffn_out = self.ffn(normed2, step_idx=step_idx, total_steps=total_steps)
            out = h + a2 * ffn_out
            return out, new_state

        normed = self.attn_norm(x)
        mem_out, new_state = self._run_dual_memory(
            normed, past_state=past_state, use_chunkwise=use_chunkwise
        )
        h = x + mem_out
        out = h + self.ffn(self.ffn_norm(h), step_idx=step_idx, total_steps=total_steps)
        return out, new_state


class AdaptiveHaltingGate(nn.Module):
    """Lightweight ACT / Ponder-style per-token halting probability gate.

    Maps hidden state `h^(r)` of shape `(B, T, D)` to per-token halting probability
    `p_r = sigmoid(Linear(RMSNorm(h^(r))))` of shape `(B, T, 1)` in `float32`.
    """

    def __init__(self, config: SaraMAGConfig) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.proj = nn.Linear(config.d_model, 1, bias=True)
        nn.init.constant_(self.proj.bias, config.halt_bias_init)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.proj(self.norm(h))
        return torch.sigmoid(logits.float())


class InternalCriticHead(nn.Module):
    """Lightweight latent consistency / value critic head.

    Architecture: `RMSNorm(D) -> Linear(D, D//4) -> SiLU -> Linear(D//4, 1)`.
    Produces unnormalized consistency logits `c` of shape `(B, T, 1)`.
    """

    def __init__(self, config: SaraMAGConfig) -> None:
        super().__init__()
        hidden = config.critic_hidden_size
        self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.fc1 = nn.Linear(config.d_model, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, 1, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(self.norm(h)))
        return self.fc2(x)


class LatentBranchProposer(nn.Module):
    """System-2 Latent Branch Proposer for Critic-Guided Latent Search.

    Forks a hidden state `h` of shape `(B, T, D)` into `K` candidate latent
    reasoning trajectories `h_branches` of shape `(B, K, T, D)` using `K` learned
    orthogonal/low-rank perturbation heads plus optional calibrated temperature noise.

    Branch 0 is initialized as the anchor/identity trajectory (`scale=0`) while
    branches `1 .. K-1` apply distinct orthogonal low-rank latent perturbations.
    """

    def __init__(self, config: SaraMAGConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.max_branches = max(2, config.latent_search_branches)
        self.rank = config.latent_search_rank

        self.norm = nn.RMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.branch_down = nn.Parameter(
            torch.empty(self.max_branches, self.d_model, self.rank)
        )
        self.branch_up = nn.Parameter(
            torch.empty(self.max_branches, self.rank, self.d_model)
        )
        self.branch_scale = nn.Parameter(
            torch.full((self.max_branches,), 0.1, dtype=torch.float32)
        )
        self.reset_branch_parameters()

    def reset_branch_parameters(self) -> None:
        """Initialize orthogonal low-rank perturbations; branch 0 starts as identity anchor."""
        with torch.no_grad():
            for k in range(self.max_branches):
                if self.branch_down.is_meta:
                    continue
                nn.init.orthogonal_(self.branch_down[k])
                nn.init.orthogonal_(self.branch_up[k])
                self.branch_down[k].mul_(1.0 / math.sqrt(float(self.rank)))
                self.branch_up[k].mul_(1.0 / math.sqrt(float(self.rank)))
            if not self.branch_scale.is_meta:
                self.branch_scale.fill_(0.1)
                self.branch_scale[0] = 0.0

    def forward(
        self,
        h: torch.Tensor,
        num_branches: int | None = None,
        noise_std: float = 0.0,
    ) -> torch.Tensor:
        """Fork `h` `(B, T, D)` into `K` candidate latent states `(B, K, T, D)`."""
        K = self.max_branches if num_branches is None else int(num_branches)
        if K <= 1:
            return h.unsqueeze(1)

        h_n = self.norm(h)
        if K <= self.max_branches:
            A = self.branch_down[:K].to(dtype=h.dtype)
            B_mat = self.branch_up[:K].to(dtype=h.dtype)
            scales = self.branch_scale[:K].to(dtype=h.dtype)
        else:
            # Cycle learned heads if runtime K exceeds configured max_branches
            idx = torch.arange(K, device=h.device) % self.max_branches
            A = self.branch_down.index_select(0, idx).to(dtype=h.dtype)
            B_mat = self.branch_up.index_select(0, idx).to(dtype=h.dtype)
            scales = self.branch_scale.index_select(0, idx).to(dtype=h.dtype)

        low = torch.einsum("btd,kdr->bktr", h_n, A)
        delta = torch.einsum("bktr,krd->bktd", low, B_mat)
        branches = h.unsqueeze(1) + scales.view(1, K, 1, 1) * delta

        if noise_std > 0.0 and K > 1:
            noise = torch.randn_like(branches[:, 1:]) * float(noise_std)
            branches = torch.cat([branches[:, :1], branches[:, 1:] + noise], dim=1)

        return branches
