"""O(1)-memory Intrinsic Curiosity & Self-Play Challenge Lobe."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.lobes.sleep_consolidator import SleepConsolidatorLobe
from sara.nervous_system import BusRMSNorm, NeuromodulatorBus, SynapticPacket
from sara.core.config import SaraBrainConfig


ScalarSignal = Union[torch.Tensor, float, int]


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so intrinsic curiosity math runs in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


@dataclass
class CuriosityOutput:
    """Fixed-size O(1) challenge & intrinsic reward bundle returned by IntrinsicCuriosityLobe."""

    intrinsic_reward: torch.Tensor
    weakness_score: torch.Tensor
    curiosity_prompt_embeds: torch.Tensor
    curiosity_loss: torch.Tensor


class IntrinsicCuriosityLobe(nn.Module):
    """Lightweight (< 450K params) O(1) epistemic curiosity & latent self-challenge generator."""

    MAX_PARAM_BUDGET: int = 450_000

    def __init__(
        self,
        config: Optional[Union[SaraBrainConfig, int]] = None,
        *,
        d_model: Optional[int] = None,
        d_meta: int = 32,
        bottleneck_dim: Optional[int] = None,
        rms_norm_eps: Optional[float] = None,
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
        if d_meta <= 0:
            raise ValueError(f"d_meta must be positive, got {d_meta}")
        if resolved_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {resolved_eps}")
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.d_model = int(resolved_d_model)
        self.d_meta = int(d_meta)
        self.eps = float(resolved_eps)
        self.clamp_val = float(clamp_val)

        telemetry_dim = 3
        fixed_params = 2 * self.d_model + self.d_meta + telemetry_dim + 3
        linear_coeff = 2 * self.d_model + self.d_meta + telemetry_dim + 4
        remaining = (self.MAX_PARAM_BUDGET - 1) - fixed_params

        if bottleneck_dim is None:
            if remaining <= 0:
                raise ValueError(
                    f"Cannot fit IntrinsicCuriosityLobe within {self.MAX_PARAM_BUDGET} params "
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
                    f"Cannot fit IntrinsicCuriosityLobe within {self.MAX_PARAM_BUDGET} params"
                )
            resolved_bottleneck = min(176, max_feasible_b)
        else:
            if bottleneck_dim <= 0:
                raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
            resolved_bottleneck = int(bottleneck_dim)

        self.bottleneck_dim = resolved_bottleneck

        self.hidden_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.hidden_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)

        fusion_in_dim = self.bottleneck_dim + self.d_meta + telemetry_dim
        self.fusion_norm = BusRMSNorm(fusion_in_dim, eps=self.eps)
        self.fusion_fc1 = nn.Linear(fusion_in_dim, self.bottleneck_dim, bias=True)
        self.fusion_act_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.challenge_up = nn.Linear(self.bottleneck_dim, self.d_model, bias=False)
        self.challenge_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.reward_head = nn.Linear(self.bottleneck_dim, 2, bias=True)
        self.explore_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"IntrinsicCuriosityLobe parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
        )

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.challenge_up.weight, mean=0.0, std=0.015)

    @classmethod
    def from_sara_config(
        cls,
        config: SaraBrainConfig,
        bus: Optional[NeuromodulatorBus] = None,
        **kwargs: Any,
    ) -> IntrinsicCuriosityLobe:
        """Construct an IntrinsicCuriosityLobe aligned to SaraBrainConfig and optional bus."""
        if bus is not None:
            if bus.d_model != config.d_model:
                raise ValueError(
                    f"Dimension mismatch between config.d_model={config.d_model} and bus.d_model={bus.d_model}"
                )
            kwargs.setdefault("d_meta", bus.d_meta)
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

    @staticmethod
    def _reduce_signal(
        signal: ScalarSignal,
        batch_size: int,
        device: torch.device,
        default_val: float,
    ) -> torch.Tensor:
        if isinstance(signal, torch.Tensor):
            t = signal.to(device=device, dtype=torch.float32)
        elif isinstance(signal, (int, float)) and not isinstance(signal, bool):
            t = torch.full((batch_size, 1), float(signal), device=device, dtype=torch.float32)
        else:
            raise TypeError(f"Expected Tensor, int, or float, got {type(signal).__name__}")
        t = torch.clamp(torch.nan_to_num(t, nan=default_val, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if t.dim() == 0:
            return t.view(1, 1).expand(batch_size, 1)
        if t.size(0) not in (1, batch_size):
            raise ValueError(f"Batch mismatch: expected {batch_size} or 1, got {t.size(0)}")
        if t.dim() == 1:
            reduced = t.unsqueeze(-1)
        elif t.dim() == 2:
            reduced = t if t.size(1) == 1 else t.mean(dim=1, keepdim=True)
        else:
            reduced = t.mean(dim=tuple(range(1, t.dim()))).unsqueeze(-1)
        if reduced.size(0) == 1 and batch_size > 1:
            reduced = reduced.expand(batch_size, 1)
        return reduced

    def forward(
        self,
        hidden_state: torch.Tensor,
        epistemic_uncertainty: ScalarSignal,
        surprise: ScalarSignal,
        packet: Optional[SynapticPacket] = None,
    ) -> CuriosityOutput:
        """Identify weak representation zones and synthesize intrinsic challenges & rewards."""
        if hidden_state.dim() not in (2, 3):
            raise ValueError(
                f"hidden_state must be 2D [B, d_model] or 3D [B, T, d_model], got {tuple(hidden_state.shape)}"
            )
        if hidden_state.size(-1) != self.d_model:
            raise ValueError(
                f"Expected hidden_state last dim {self.d_model}, got {hidden_state.size(-1)}"
            )
        batch_size = int(hidden_state.size(0))
        device = hidden_state.device
        orig_dtype = hidden_state.dtype

        if device != self.explore_gate.device:
            raise ValueError(
                f"Device mismatch: hidden_state on {device}, IntrinsicCuriosityLobe on {self.explore_gate.device}"
            )
        if packet is not None:
            if not isinstance(packet, SynapticPacket):
                raise TypeError(f"packet must be SynapticPacket or None, got {type(packet).__name__}")
            if packet.batch_size != batch_size:
                raise ValueError(
                    f"Batch mismatch: hidden has {batch_size}, packet has {packet.batch_size}"
                )
            if packet.d_meta != self.d_meta:
                raise ValueError(f"d_meta mismatch: expected {self.d_meta}, got {packet.d_meta}")
            if packet.device != device:
                raise ValueError(f"Device mismatch: packet on {packet.device}, expected {device}")

        with _autocast_disabled(device):
            h_fp32 = torch.clamp(
                torch.nan_to_num(hidden_state.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            h_summary = h_fp32.mean(dim=1) if h_fp32.dim() == 3 else h_fp32
            h_normed = self.hidden_norm(h_summary, keep_fp32=True)

            u_fp32 = self._reduce_signal(epistemic_uncertainty, batch_size, device, 0.5)
            s_fp32 = self._reduce_signal(surprise, batch_size, device, 0.5)
            weakness_base = torch.clamp(0.55 * u_fp32 + 0.45 * s_fp32, 0.0, 1.0)
            # Intrinsic learning progress peaks at high uncertainty + moderate-to-high surprise
            learnable_curiosity = torch.clamp(0.60 * u_fp32 + 0.40 * (4.0 * s_fp32 * (1.0 - 0.5 * s_fp32)), 0.0, 1.0)

            if packet is not None:
                prev_meta = torch.clamp(
                    torch.nan_to_num(packet.meta_state.float(), nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                    -self.clamp_val,
                    self.clamp_val,
                )
            else:
                prev_meta = torch.zeros((batch_size, self.d_meta), device=device, dtype=torch.float32)

            h_low = _linear_fp32(self.hidden_down, h_normed)
            fusion_in = self.fusion_norm(
                torch.cat([h_low, prev_meta, u_fp32, s_fp32, weakness_base], dim=-1),
                keep_fp32=True,
            )
            h_fused = F.silu(
                self.fusion_act_norm(_linear_fp32(self.fusion_fc1, fusion_in), keep_fp32=True)
            )

            rw_delta = torch.tanh(
                torch.clamp(_linear_fp32(self.reward_head, h_fused), -self.clamp_val, self.clamp_val)
            )
            weakness_score = torch.clamp(weakness_base + 0.15 * rw_delta[:, 0:1], 0.0, 1.0)
            intrinsic_reward = torch.clamp(learnable_curiosity + 0.15 * rw_delta[:, 1:2], 0.0, 1.0)

            # Exploratory latent challenge anchored at weak state + learnable orthogonal perturbation
            explore_alpha = 0.20 + 0.60 * torch.sigmoid(
                torch.clamp(self.explore_gate.float(), -self.clamp_val, self.clamp_val)
            ) * weakness_score
            perturbation = self.challenge_norm(_linear_fp32(self.challenge_up, h_fused), keep_fp32=True)
            curiosity_raw = (1.0 - explore_alpha) * h_normed + explore_alpha * perturbation
            curiosity_prompt = torch.clamp(
                torch.nan_to_num(curiosity_raw, nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )

            # Self-supervised alignment + non-collapse curiosity objective in float32
            p_dot = (curiosity_prompt * h_normed.detach()).sum(dim=-1, keepdim=True)
            p_l2 = torch.sqrt(curiosity_prompt.pow(2).sum(dim=-1, keepdim=True) + self.eps)
            h_l2 = torch.sqrt(h_normed.detach().pow(2).sum(dim=-1, keepdim=True) + self.eps)
            cos_sim = torch.clamp(p_dot / (p_l2 * h_l2 + self.eps), -1.0, 1.0)
            target_sim = torch.clamp(1.0 - 0.5 * weakness_base.detach(), -1.0, 1.0)

            curiosity_loss = (
                F.smooth_l1_loss(weakness_score, weakness_base.detach())
                + F.smooth_l1_loss(intrinsic_reward, learnable_curiosity.detach())
                + 0.25 * F.smooth_l1_loss(cos_sim, target_sim)
            )
            curiosity_loss = torch.clamp(
                torch.nan_to_num(curiosity_loss, nan=0.0, posinf=1e4, neginf=0.0),
                0.0,
                1e4,
            )

        return CuriosityOutput(
            intrinsic_reward=intrinsic_reward,
            weakness_score=weakness_score,
            curiosity_prompt_embeds=curiosity_prompt.to(orig_dtype),
            curiosity_loss=curiosity_loss,
        )

    @torch.no_grad()
    def synthesize_sleep_challenges(
        self,
        sleep_consolidator: SleepConsolidatorLobe,
        *,
        epistemic_uncertainty: ScalarSignal = 0.85,
        surprise: ScalarSignal = 0.80,
        batch_size: int = 4,
        packet: Optional[SynapticPacket] = None,
        seed_hidden: Optional[torch.Tensor] = None,
        push_to_buffer: bool = True,
    ) -> CuriosityOutput:
        """Generate high-value latent challenges during idle/offline sleep and push them for consolidation."""
        if not isinstance(sleep_consolidator, SleepConsolidatorLobe):
            raise TypeError(
                f"Expected SleepConsolidatorLobe, got {type(sleep_consolidator).__name__}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        device = self.explore_gate.device
        dtype = self.challenge_up.weight.dtype

        if seed_hidden is not None:
            h_seed = seed_hidden.to(device=device, dtype=dtype)
            if h_seed.dim() == 3:
                h_seed = h_seed.mean(dim=1)
        else:
            valid_idx = torch.nonzero(sleep_consolidator.replay_valid_mask, as_tuple=False).squeeze(-1)
            if valid_idx.numel() > 0:
                k = min(int(batch_size), int(valid_idx.numel()))
                scores = sleep_consolidator.replay_surprises[valid_idx]
                top_pos = torch.topk(scores, k=k, largest=True).indices
                chosen = valid_idx[top_pos]
                h_seed = sleep_consolidator.episodic_replay_buffer[chosen].detach().to(
                    device=device, dtype=dtype
                )
                if k < batch_size:
                    idx_extra = torch.arange(batch_size - k, device=device) % self.challenge_up.weight.size(1)
                    extra = self.challenge_up.weight[:, idx_extra].T.detach().to(
                        device=device, dtype=dtype
                    )
                    h_seed = torch.cat([h_seed, extra], dim=0)
            else:
                # Deterministic orthogonal probe derived from own projection matrix (tabula rasa)
                idx = torch.arange(batch_size, device=device) % self.challenge_up.weight.size(1)
                h_seed = self.challenge_up.weight[:, idx].T.detach().to(device=device, dtype=dtype)

        resolved_b = int(h_seed.size(0))
        pkt_for_run = packet if (packet is not None and packet.batch_size == resolved_b) else None
        out = self.forward(
            h_seed,
            epistemic_uncertainty=epistemic_uncertainty,
            surprise=surprise,
            packet=pkt_for_run,
        )
        if push_to_buffer:
            sleep_consolidator.push_high_surprise(
                out.curiosity_prompt_embeds,
                torch.maximum(out.intrinsic_reward, out.weakness_score),
                surprise_threshold=0.20,
            )
        return out
