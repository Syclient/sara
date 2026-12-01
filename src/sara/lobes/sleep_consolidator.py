"""O(1)-memory Offline Sleep & Episodic Consolidation Lobe for Sara-Brain."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.nervous_system import BusRMSNorm
from sara.core.config import SaraBrainConfig


ScalarSignal = Union[torch.Tensor, float, int]


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so consolidation math executes in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


@dataclass
class SleepCycleReport:
    """Diagnostic summary returned after an offline sleep consolidation cycle."""

    replayed_slots: int
    mean_surprise_before: float
    mean_surprise_after: float
    consolidation_delta_norm: float
    buffer_occupancy: int


class SleepConsolidatorLobe(nn.Module):
    """Fixed-capacity (max_slots=64) O(1) episodic replay and hippocampal consolidator."""

    MAX_PARAM_BUDGET: int = 800_000

    def __init__(
        self,
        config: Optional[Union[SaraBrainConfig, int]] = None,
        *,
        d_model: Optional[int] = None,
        max_slots: int = 64,
        bottleneck_dim: Optional[int] = None,
        rms_norm_eps: Optional[float] = None,
        surprise_decay: float = 0.65,
        clamp_val: float = 10.0,
    ) -> None:
        super().__init__()

        ref_cfg = SaraBrainConfig() if (config is None or isinstance(config, int)) else config
        if isinstance(config, int) and not isinstance(config, bool):
            resolved_d_model = config if d_model is None else d_model
        elif d_model is not None:
            resolved_d_model = d_model
        else:
            resolved_d_model = int(getattr(ref_cfg, "d_model"))

        resolved_eps = (
            float(rms_norm_eps)
            if rms_norm_eps is not None
            else float(getattr(ref_cfg, "rms_norm_eps", 1e-6))
        )

        if resolved_d_model <= 0:
            raise ValueError(f"d_model must be positive, got {resolved_d_model}")
        if max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        if resolved_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {resolved_eps}")
        if not (0.0 < surprise_decay < 1.0):
            raise ValueError(f"surprise_decay must be in (0, 1), got {surprise_decay}")
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.d_model = resolved_d_model
        self.max_slots = int(max_slots)
        self.eps = resolved_eps
        self.surprise_decay = float(surprise_decay)
        self.clamp_val = float(clamp_val)

        fixed_params = 2 * self.d_model + 1
        linear_coeff = 3 * self.d_model + 3
        remaining = (self.MAX_PARAM_BUDGET - 1) - fixed_params

        if bottleneck_dim is None:
            if remaining <= 0:
                raise ValueError(
                    f"Cannot fit SleepConsolidatorLobe within {self.MAX_PARAM_BUDGET} parameters "
                    f"for d_model={self.d_model}"
                )
            discriminant = linear_coeff * linear_coeff + 4 * remaining
            max_feasible_b = int((math.isqrt(discriminant) - linear_coeff) // 2)
            while (
                max_feasible_b * max_feasible_b
                + linear_coeff * max_feasible_b
                + fixed_params
            ) >= self.MAX_PARAM_BUDGET:
                max_feasible_b -= 1
            if max_feasible_b < 1:
                raise ValueError(
                    f"Cannot fit SleepConsolidatorLobe within {self.MAX_PARAM_BUDGET} parameters "
                    f"for d_model={self.d_model}"
                )
            resolved_bottleneck = min(224, max_feasible_b)
        else:
            if bottleneck_dim <= 0:
                raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
            resolved_bottleneck = int(bottleneck_dim)

        self.bottleneck_dim = resolved_bottleneck

        # Strictly fixed-size O(1) persistent circular replay buffers
        self.register_buffer(
            "episodic_replay_buffer",
            torch.zeros(self.max_slots, self.d_model, dtype=torch.float32),
        )
        self.register_buffer(
            "replay_surprises",
            torch.zeros(self.max_slots, dtype=torch.float32),
        )
        self.register_buffer(
            "replay_valid_mask",
            torch.zeros(self.max_slots, dtype=torch.bool),
        )

        # Compact distillation / consolidation network
        self.episode_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.trace_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.episode_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)
        self.trace_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)
        self.bottleneck_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.consolidate_ffn = nn.Linear(self.bottleneck_dim, self.bottleneck_dim, bias=True)
        self.ffn_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.consolidate_up = nn.Linear(self.bottleneck_dim, self.d_model, bias=False)
        self.blend_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"SleepConsolidatorLobe parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
        )

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.consolidate_up.weight, mean=0.0, std=0.01)

    @classmethod
    def from_sara_config(
        cls,
        config: SaraBrainConfig,
        **kwargs: Any,
    ) -> SleepConsolidatorLobe:
        """Construct a SleepConsolidatorLobe aligned to a SaraBrainConfig instance."""
        return cls(config=config, **kwargs)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count unique parameters deduplicated by storage pointer."""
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

    def _apply(self, fn: Any, recurse: bool = True) -> SleepConsolidatorLobe:
        """Apply device/dtype transforms while keeping persistent replay buffers in float32."""
        super()._apply(fn, recurse=recurse)
        if self.episodic_replay_buffer.dtype != torch.float32:
            self.episodic_replay_buffer = self.episodic_replay_buffer.float()
        if self.replay_surprises.dtype != torch.float32:
            self.replay_surprises = self.replay_surprises.float()
        return self

    def buffer_nbytes(self) -> int:
        """Return the fixed byte footprint of the persistent replay buffers."""
        return (
            self.episodic_replay_buffer.numel() * self.episodic_replay_buffer.element_size()
            + self.replay_surprises.numel() * self.replay_surprises.element_size()
            + self.replay_valid_mask.numel() * self.replay_valid_mask.element_size()
        )

    def forward(
        self,
        episodic_states: torch.Tensor,
        fast_trace: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Distill episodic summary states and optional fast-weight trace into consolidated targets."""
        if episodic_states.dim() not in (2, 3):
            raise ValueError(
                f"episodic_states must be 2D [B, d_model] or 3D [B, T, d_model], "
                f"got {tuple(episodic_states.shape)}"
            )
        if episodic_states.size(-1) != self.d_model:
            raise ValueError(
                f"Expected episodic_states last dim {self.d_model}, got {episodic_states.size(-1)}"
            )
        batch_size = int(episodic_states.size(0))
        device = episodic_states.device
        orig_dtype = episodic_states.dtype

        if device != self.blend_gate.device:
            raise ValueError(
                f"Device mismatch: episodic_states on {device}, "
                f"SleepConsolidatorLobe on {self.blend_gate.device}"
            )

        with _autocast_disabled(device):
            ep_fp32 = torch.nan_to_num(
                episodic_states.float(), nan=0.0, posinf=1e4, neginf=-1e4
            )
            ep_fp32 = torch.clamp(ep_fp32, -1e4, 1e4)
            if ep_fp32.dim() == 3:
                ep_fp32 = ep_fp32.mean(dim=1)

            if fast_trace is not None:
                if fast_trace.dim() not in (2, 3) or fast_trace.size(0) != batch_size or fast_trace.size(-1) != self.d_model:
                    raise ValueError(
                        f"fast_trace must match [B, (T,) {self.d_model}] with B={batch_size}, "
                        f"got {tuple(fast_trace.shape)}"
                    )
                if fast_trace.device != device:
                    raise ValueError(
                        f"Device mismatch: fast_trace on {fast_trace.device}, expected {device}"
                    )
                tr_fp32 = torch.nan_to_num(
                    fast_trace.float(), nan=0.0, posinf=1e4, neginf=-1e4
                )
                tr_fp32 = torch.clamp(tr_fp32, -1e4, 1e4)
                if tr_fp32.dim() == 3:
                    tr_fp32 = tr_fp32.mean(dim=1)
            else:
                tr_fp32 = torch.zeros_like(ep_fp32)

            ep_n = self.episode_norm(ep_fp32, keep_fp32=True)
            tr_n = self.trace_norm(tr_fp32, keep_fp32=True)
            alpha = torch.sigmoid(
                torch.clamp(self.blend_gate.float(), -self.clamp_val, self.clamp_val)
            )
            z = _linear_fp32(self.episode_down, ep_n) + alpha * _linear_fp32(self.trace_down, tr_n)
            z = F.silu(self.bottleneck_norm(z, keep_fp32=True))
            z = z + F.silu(self.ffn_norm(_linear_fp32(self.consolidate_ffn, z), keep_fp32=True))
            delta = torch.clamp(
                torch.nan_to_num(
                    _linear_fp32(self.consolidate_up, z), nan=0.0, posinf=1e4, neginf=-1e4
                ),
                -1e4,
                1e4,
            )
            out = torch.clamp(
                torch.nan_to_num(ep_fp32 + 0.25 * delta, nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )

        return out.to(orig_dtype)

    @torch.no_grad()
    def push_high_surprise(
        self,
        hidden_state: torch.Tensor,
        surprise_score: ScalarSignal,
        surprise_threshold: float = 0.45,
    ) -> int:
        """Store high-surprise O(1) hidden summaries into the fixed 64-slot replay buffer."""
        if hidden_state.dim() not in (2, 3):
            raise ValueError(
                f"hidden_state must be 2D [B, d_model] or 3D [B, T, d_model], "
                f"got {tuple(hidden_state.shape)}"
            )
        if hidden_state.size(-1) != self.d_model:
            raise ValueError(
                f"Expected hidden_state last dim {self.d_model}, got {hidden_state.size(-1)}"
            )

        batch_size = int(hidden_state.size(0))
        buf_device = self.episodic_replay_buffer.device

        with _autocast_disabled(hidden_state.device):
            h_fp32 = torch.nan_to_num(
                hidden_state.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4
            )
            h_fp32 = torch.clamp(h_fp32, -1e4, 1e4)
            summaries = h_fp32.mean(dim=1) if h_fp32.dim() == 3 else h_fp32
            summaries = summaries.to(device=buf_device, dtype=torch.float32)

        with _autocast_disabled(buf_device):
            if isinstance(surprise_score, torch.Tensor):
                s = surprise_score.detach().to(device=buf_device, dtype=torch.float32)
            elif isinstance(surprise_score, (int, float)) and not isinstance(surprise_score, bool):
                s = torch.full((batch_size,), float(surprise_score), device=buf_device, dtype=torch.float32)
            else:
                raise TypeError(
                    f"surprise_score must be Tensor, int, or float, got {type(surprise_score).__name__}"
                )

            s = torch.clamp(torch.nan_to_num(s, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            if s.dim() == 0:
                s_vec = s.view(1).expand(batch_size)
            else:
                if s.size(0) not in (1, batch_size):
                    raise ValueError(
                        f"surprise_score batch mismatch: expected {batch_size} or 1, got {s.size(0)}"
                    )
                if s.dim() > 1:
                    s_vec = s.flatten(start_dim=1).mean(dim=1)
                else:
                    s_vec = s
                if s_vec.size(0) == 1 and batch_size > 1:
                    s_vec = s_vec.expand(batch_size)

            candidate_mask = s_vec > float(surprise_threshold)
            if not candidate_mask.any():
                return 0

            cand_indices = torch.nonzero(candidate_mask, as_tuple=False).squeeze(-1)
            cand_surprises = s_vec[cand_indices]
            order = torch.argsort(cand_surprises, descending=True)

            stored = 0
            for pos in order.tolist():
                idx = int(cand_indices[pos].item())
                score_val = float(s_vec[idx].item())
                vec = summaries[idx]

                empty_slots = torch.nonzero(~self.replay_valid_mask, as_tuple=False).squeeze(-1)
                if empty_slots.numel() > 0:
                    slot = int(empty_slots[0].item())
                    self.episodic_replay_buffer[slot].copy_(vec)
                    self.replay_surprises[slot] = score_val
                    self.replay_valid_mask[slot] = True
                    stored += 1
                else:
                    min_idx = int(torch.argmin(self.replay_surprises).item())
                    min_score = float(self.replay_surprises[min_idx].item())
                    if score_val > min_score:
                        self.episodic_replay_buffer[min_idx].copy_(vec)
                        self.replay_surprises[min_idx] = score_val
                        self.replay_valid_mask[min_idx] = True
                        stored += 1
                    else:
                        break

        return stored

    def run_sleep_cycle(
        self,
        hippocampus_module: nn.Module,
        fast_weights_module: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scale: float = 0.05,
        replay_batch_size: int = 16,
    ) -> SleepCycleReport:
        """Offline replay of high-surprise episodes to distill fast traces into hippocampal core."""
        if lr_scale <= 0.0:
            raise ValueError(f"lr_scale must be positive, got {lr_scale}")
        if replay_batch_size < 1:
            raise ValueError(f"replay_batch_size must be >= 1, got {replay_batch_size}")

        valid_slots = torch.nonzero(self.replay_valid_mask, as_tuple=False).squeeze(-1)
        occupancy = int(valid_slots.numel())
        if occupancy == 0:
            return SleepCycleReport(
                replayed_slots=0,
                mean_surprise_before=0.0,
                mean_surprise_after=0.0,
                consolidation_delta_norm=0.0,
                buffer_occupancy=0,
            )

        k = min(int(replay_batch_size), occupancy)
        valid_scores = self.replay_surprises[valid_slots]
        top_rel = torch.topk(valid_scores, k=k, largest=True).indices
        selected_slots = valid_slots[top_rel]
        mean_surprise_before = float(self.replay_surprises[selected_slots].mean().item())

        hippo_params = [p for p in hippocampus_module.parameters() if p.requires_grad]
        if not hippo_params:
            raise ValueError("hippocampus_module must have at least one trainable parameter")
        hippo_device = hippo_params[0].device
        hippo_dtype = hippo_params[0].dtype
        lobe_device = self.blend_gate.device

        replay_vecs_lobe = torch.clamp(
            torch.nan_to_num(
                self.episodic_replay_buffer[selected_slots]
                .detach()
                .to(device=lobe_device, dtype=torch.float32),
                nan=0.0,
                posinf=1e4,
                neginf=-1e4,
            ),
            -1e4,
            1e4,
        )

        fast_trace_lobe: Optional[torch.Tensor] = None
        fast_trace_hippo: Optional[torch.Tensor] = None
        if fast_weights_module is not None:
            fast_params = list(fast_weights_module.parameters())
            fast_device = fast_params[0].device if fast_params else hippo_device
            fast_dtype = fast_params[0].dtype if fast_params else hippo_dtype
            was_fast_training = fast_weights_module.training
            fast_weights_module.eval()
            try:
                with torch.no_grad():
                    fast_in = replay_vecs_lobe.to(device=fast_device, dtype=fast_dtype).unsqueeze(0)
                    fast_raw = fast_weights_module(fast_in)
                    fast_out = fast_raw[0] if isinstance(fast_raw, tuple) else fast_raw
                    fast_fp32 = torch.clamp(
                        torch.nan_to_num(
                            fast_out.squeeze(0).float(),
                            nan=0.0,
                            posinf=1e4,
                            neginf=-1e4,
                        ),
                        -1e4,
                        1e4,
                    )
                    fast_trace_lobe = fast_fp32.to(device=lobe_device, dtype=torch.float32)
                    fast_trace_hippo = fast_fp32.to(device=hippo_device, dtype=torch.float32)
            finally:
                fast_weights_module.train(was_fast_training)

        with torch.no_grad():
            with _autocast_disabled(lobe_device):
                consolidated_lobe = self.forward(
                    replay_vecs_lobe.to(dtype=self.blend_gate.dtype),
                    fast_trace=(
                        fast_trace_lobe.to(dtype=self.blend_gate.dtype)
                        if fast_trace_lobe is not None
                        else None
                    ),
                )
            teacher_fp32 = consolidated_lobe.to(device=hippo_device, dtype=torch.float32).detach()
            if fast_trace_hippo is not None:
                teacher_fp32 = torch.clamp(teacher_fp32 + 0.5 * fast_trace_hippo, -1e4, 1e4)

        replay_seq = replay_vecs_lobe.to(device=hippo_device, dtype=hippo_dtype).unsqueeze(0)
        was_hippo_training = hippocampus_module.training
        hippocampus_module.train()
        delta_sq_sum = 0.0

        try:
            for p in hippo_params:
                p.grad = None

            hippo_raw = hippocampus_module(replay_seq)
            hippo_out = hippo_raw[0] if isinstance(hippo_raw, tuple) else hippo_raw

            with _autocast_disabled(hippo_device):
                pred_fp32 = torch.clamp(
                    torch.nan_to_num(
                        hippo_out.squeeze(0).float(),
                        nan=0.0,
                        posinf=1e4,
                        neginf=-1e4,
                    ),
                    -1e4,
                    1e4,
                )
                l1_term = F.smooth_l1_loss(pred_fp32, teacher_fp32)
                p_norm = torch.sqrt(pred_fp32.pow(2).sum(dim=-1, keepdim=True) + self.eps)
                t_norm = torch.sqrt(teacher_fp32.pow(2).sum(dim=-1, keepdim=True) + self.eps)
                cos_sim = torch.clamp(
                    (pred_fp32 * teacher_fp32).sum(dim=-1, keepdim=True)
                    / (p_norm * t_norm + self.eps),
                    -1.0,
                    1.0,
                )
                cos_term = (0.5 * (1.0 - cos_sim)).mean()
                consolidation_loss = torch.clamp(
                    torch.nan_to_num(0.70 * l1_term + 0.30 * cos_term, nan=0.0, posinf=1e4, neginf=0.0),
                    0.0,
                    1e4,
                )

            consolidation_loss.backward()

            with torch.no_grad():
                for p in hippo_params:
                    if p.grad is not None:
                        p.grad.copy_(
                            torch.clamp(
                                torch.nan_to_num(p.grad, nan=0.0, posinf=1.0, neginf=-1.0),
                                -10.0,
                                10.0,
                            )
                        )
                torch.nn.utils.clip_grad_norm_(hippo_params, max_norm=1.0)

                if optimizer is not None:
                    snapshots = [p.detach().float().clone() for p in hippo_params]
                    orig_lrs = [float(group["lr"]) for group in optimizer.param_groups]
                    try:
                        for group, base_lr in zip(optimizer.param_groups, orig_lrs):
                            group["lr"] = base_lr * float(lr_scale)
                        optimizer.step()
                    finally:
                        for group, base_lr in zip(optimizer.param_groups, orig_lrs):
                            group["lr"] = base_lr

                    for p, old_p in zip(hippo_params, snapshots):
                        sanitized = torch.nan_to_num(p.detach(), nan=0.0, posinf=1e4, neginf=-1e4)
                        p.copy_(sanitized)
                        diff = p.detach().float() - old_p
                        delta_sq_sum += float(diff.pow(2).sum().item())
                else:
                    effective_lr = 1e-2 * float(lr_scale)
                    for p in hippo_params:
                        if p.grad is None:
                            continue
                        step_fp32 = effective_lr * p.grad.detach().float()
                        delta_sq_sum += float(step_fp32.pow(2).sum().item())
                        updated = torch.nan_to_num(
                            p.detach().float() - step_fp32,
                            nan=0.0,
                            posinf=1e4,
                            neginf=-1e4,
                        )
                        p.copy_(updated.to(p.dtype))

            for p in hippo_params:
                p.grad = None
        finally:
            hippocampus_module.train(was_hippo_training)

        with torch.no_grad():
            self.replay_surprises[selected_slots] = torch.clamp(
                self.replay_surprises[selected_slots] * self.surprise_decay,
                0.0,
                1.0,
            )
            mean_surprise_after = float(self.replay_surprises[selected_slots].mean().item())

        return SleepCycleReport(
            replayed_slots=k,
            mean_surprise_before=mean_surprise_before,
            mean_surprise_after=mean_surprise_after,
            consolidation_delta_norm=math.sqrt(delta_sq_sum),
            buffer_occupancy=occupancy,
        )
