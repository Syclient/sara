"""O(1)-memory Predictive Coding Cortex Lobe for Sara-Brain."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.nervous_system import BusRMSNorm, NeuromodulatorBus, SynapticPacket
from sara.core.config import SaraBrainConfig


ScalarSignal = Union[torch.Tensor, float, int]


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so predictive coding metrics execute in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


@dataclass
class PredictiveCortexOutput:
    """Fixed-size O(1) output container produced by PredictiveCortexLobe."""

    surprise: torch.Tensor
    next_expected_state: torch.Tensor
    predictive_loss: torch.Tensor
    packet: Optional[SynapticPacket]
    cosine_distance: torch.Tensor
    normalized_l2_error: torch.Tensor


class PredictiveCortexLobe(nn.Module):
    """Hierarchical predictive coding lobe (< 1.2M params) with O(1) state and routing."""

    MAX_PARAM_BUDGET: int = 1_200_000

    def __init__(
        self,
        config: Optional[Union[SaraBrainConfig, int]] = None,
        *,
        d_model: Optional[int] = None,
        d_meta: int = 32,
        bottleneck_dim: Optional[int] = None,
        rms_norm_eps: Optional[float] = None,
        max_think_steps: Optional[int] = None,
        surprise_threshold: float = 0.28,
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
        resolved_max_think_steps = (
            int(max_think_steps)
            if max_think_steps is not None
            else int(getattr(ref_cfg, "max_think_steps", 8))
        )

        if resolved_d_model <= 0:
            raise ValueError(f"d_model must be positive, got {resolved_d_model}")
        if d_meta <= 0:
            raise ValueError(f"d_meta must be positive, got {d_meta}")
        if resolved_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {resolved_eps}")
        if resolved_max_think_steps < 1:
            raise ValueError(f"max_think_steps must be >= 1, got {resolved_max_think_steps}")
        if not (0.0 < surprise_threshold < 1.0):
            raise ValueError(
                f"surprise_threshold must be in (0, 1), got {surprise_threshold}"
            )
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.d_model = resolved_d_model
        self.d_meta = d_meta
        self.eps = resolved_eps
        self.max_think_steps = resolved_max_think_steps
        self.surprise_threshold = float(surprise_threshold)
        self.clamp_val = float(clamp_val)

        fixed_params = 4 * self.d_model + 3
        linear_coeff = 4 * self.d_model + self.d_meta + 4
        remaining = (self.MAX_PARAM_BUDGET - 1) - fixed_params
        if bottleneck_dim is None:
            if remaining <= 0:
                raise ValueError(
                    f"Cannot fit PredictiveCortexLobe within {self.MAX_PARAM_BUDGET} parameters "
                    f"for d_model={self.d_model}"
                )
            discriminant = linear_coeff * linear_coeff + 4 * remaining
            max_feasible_b = int((math.isqrt(discriminant) - linear_coeff) // 2)
            while (max_feasible_b * max_feasible_b + linear_coeff * max_feasible_b + fixed_params) >= self.MAX_PARAM_BUDGET:
                max_feasible_b -= 1
            if max_feasible_b < 1:
                raise ValueError(
                    f"Cannot fit PredictiveCortexLobe within {self.MAX_PARAM_BUDGET} parameters "
                    f"for d_model={self.d_model}, d_meta={self.d_meta}"
                )
            resolved_bottleneck = min(224, max_feasible_b)
        else:
            if bottleneck_dim <= 0:
                raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
            resolved_bottleneck = int(bottleneck_dim)

        self.bottleneck_dim = resolved_bottleneck

        # Input and residual-error normalization (float32-safe via BusRMSNorm)
        self.state_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.expect_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.error_norm = BusRMSNorm(self.d_model, eps=self.eps)

        # Low-rank predictive coding bottleneck
        self.state_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)
        self.error_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)
        self.meta_proj = nn.Linear(self.d_meta, self.bottleneck_dim, bias=True)
        self.bottleneck_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.pred_ffn = nn.Linear(self.bottleneck_dim, self.bottleneck_dim, bias=True)
        self.pred_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.pred_up = nn.Linear(self.bottleneck_dim, self.d_model, bias=False)
        self.gate_up = nn.Linear(self.bottleneck_dim, self.d_model, bias=True)

        # Learnable bounded combination of cosine distance and normalized L2 error
        self.surprise_weights = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.surprise_scale = nn.Parameter(
            torch.tensor(math.log(math.e - 1.0), dtype=torch.float32)
        )

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"PredictiveCortexLobe parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
        )

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.pred_up.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_up.bias, 1.0)

    @classmethod
    def from_sara_config(
        cls,
        config: SaraBrainConfig,
        bus: Optional[NeuromodulatorBus] = None,
        **kwargs: Any,
    ) -> PredictiveCortexLobe:
        """Construct a PredictiveCortexLobe aligned to SaraBrainConfig and optional NeuromodulatorBus."""
        if bus is not None:
            if bus.d_model != config.d_model:
                raise ValueError(
                    f"Dimension mismatch between config.d_model={config.d_model} "
                    f"and bus.d_model={bus.d_model}"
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

    def init_expected_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Allocate fixed-size [B, d_model] initial expectation vector."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        target_device = self.surprise_weights.device if device is None else torch.device(device)
        target_dtype = self.surprise_weights.dtype if dtype is None else dtype
        return torch.zeros(batch_size, self.d_model, device=target_device, dtype=target_dtype)

    def _normalize_budget_signal(
        self,
        signal: ScalarSignal,
        batch_size: int,
        device: torch.device,
        *,
        nan_fill: float,
    ) -> torch.Tensor:
        """Normalize a Python scalar or tensor into a sanitized [B, 1] float32 tensor in [0, 1]."""
        if isinstance(signal, torch.Tensor):
            t = signal.to(device=device, dtype=torch.float32)
        elif isinstance(signal, (int, float)) and not isinstance(signal, bool):
            t = torch.full((batch_size, 1), float(signal), device=device, dtype=torch.float32)
        else:
            raise TypeError(f"Expected Tensor, int, or float signal, got {type(signal).__name__}")

        t = torch.nan_to_num(t, nan=nan_fill, posinf=1.0, neginf=0.0)
        t = torch.clamp(t, 0.0, 1.0)

        if t.dim() == 0:
            return t.view(1, 1).expand(batch_size, 1)
        if t.size(0) not in (1, batch_size):
            raise ValueError(
                f"Signal batch dimension mismatch: expected {batch_size} or 1, got {t.size(0)}"
            )
        if t.dim() == 1:
            reduced = t.unsqueeze(-1)
        elif t.dim() == 2:
            reduced = t if t.size(1) == 1 else t.mean(dim=1, keepdim=True)
        else:
            reduce_dims = tuple(range(1, t.dim()))
            reduced = t.mean(dim=reduce_dims).unsqueeze(-1)

        if reduced.size(0) == 1 and batch_size > 1:
            reduced = reduced.expand(batch_size, 1)
        return reduced

    def forward(
        self,
        hidden_state: torch.Tensor,
        prev_expected_state: torch.Tensor,
        packet: Optional[SynapticPacket] = None,
    ) -> PredictiveCortexOutput:
        """Compare O(1) hidden summary with prior expectation, emit surprise, next expectation, and loss."""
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
        if prev_expected_state.dim() != 2 or prev_expected_state.shape != (batch_size, self.d_model):
            raise ValueError(
                f"prev_expected_state must have shape ({batch_size}, {self.d_model}), "
                f"got {tuple(prev_expected_state.shape)}"
            )

        device = hidden_state.device
        orig_dtype = hidden_state.dtype
        if prev_expected_state.device != device:
            raise ValueError(
                f"Device mismatch: hidden_state on {device}, "
                f"prev_expected_state on {prev_expected_state.device}"
            )
        if device != self.surprise_weights.device:
            raise ValueError(
                f"Device mismatch: hidden_state on {device}, "
                f"PredictiveCortexLobe on {self.surprise_weights.device}"
            )

        if packet is not None:
            if not isinstance(packet, SynapticPacket):
                raise TypeError(f"packet must be a SynapticPacket or None, got {type(packet).__name__}")
            if packet.batch_size != batch_size:
                raise ValueError(
                    f"Batch size mismatch: hidden_state has {batch_size}, packet has {packet.batch_size}"
                )
            if packet.d_meta != self.d_meta:
                raise ValueError(
                    f"d_meta mismatch: expected {self.d_meta}, packet has {packet.d_meta}"
                )
            if packet.device != device:
                raise ValueError(
                    f"Device mismatch: hidden_state on {device}, packet on {packet.device}"
                )

        with _autocast_disabled(device):
            h_fp32 = torch.nan_to_num(
                hidden_state.float(), nan=0.0, posinf=1e4, neginf=-1e4
            )
            h_fp32 = torch.clamp(h_fp32, -1e4, 1e4)

            e_prev = torch.nan_to_num(
                prev_expected_state.float(), nan=0.0, posinf=1e4, neginf=-1e4
            )
            e_prev = torch.clamp(e_prev, -1e4, 1e4)

            if h_fp32.dim() == 3:
                h_summary = h_fp32.mean(dim=1)
                target_next = h_fp32[:, -1, :].detach()
            else:
                h_summary = h_fp32
                target_next = h_summary.detach()

            # Cosine distance in [0, 1] with zero-state safety
            h_sq = h_summary.pow(2).sum(dim=-1, keepdim=True)
            e_sq = e_prev.pow(2).sum(dim=-1, keepdim=True)
            h_l2 = torch.sqrt(h_sq + self.eps)
            e_l2 = torch.sqrt(e_sq + self.eps)
            dot = (h_summary * e_prev).sum(dim=-1, keepdim=True)
            cos_sim = torch.clamp(dot / (h_l2 * e_l2 + self.eps), -1.0, 1.0)
            cos_valid = (h_sq + e_sq) / (h_sq + e_sq + self.eps)
            cos_dist = torch.clamp(cos_valid * 0.5 * (1.0 - cos_sim), 0.0, 1.0)

            # Normalized L2 prediction error in [0, 1]
            diff = h_summary - e_prev
            diff_l2 = torch.sqrt(diff.pow(2).sum(dim=-1, keepdim=True) + self.eps)
            norm_l2_err = torch.clamp(
                (diff_l2 - math.sqrt(self.eps)) / (h_l2 + e_l2 + self.eps),
                0.0,
                1.0,
            )

            # Combined deterministic surprise score in [0, 1]
            weights = F.softmax(
                torch.clamp(self.surprise_weights.float(), -self.clamp_val, self.clamp_val),
                dim=0,
            )
            scale = F.softplus(
                torch.clamp(self.surprise_scale.float(), -self.clamp_val, self.clamp_val)
            )
            raw_surprise = (weights[0] * cos_dist + weights[1] * norm_l2_err) * scale
            surprise_fp32 = torch.clamp(
                torch.nan_to_num(raw_surprise, nan=0.5, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )

            # Low-rank bottleneck + BusRMSNorm + residual gating for next_expected_state
            h_n = self.state_norm(h_summary, keep_fp32=True)
            e_n = self.expect_norm(e_prev, keep_fp32=True)
            err_n = self.error_norm(h_n - e_n, keep_fp32=True)

            z = _linear_fp32(self.state_down, h_n) + _linear_fp32(self.error_down, err_n)
            if packet is not None:
                meta_fp32 = torch.clamp(
                    torch.nan_to_num(
                        packet.meta_state.float(),
                        nan=0.0,
                        posinf=self.clamp_val,
                        neginf=-self.clamp_val,
                    ),
                    -self.clamp_val,
                    self.clamp_val,
                )
                z = z + _linear_fp32(self.meta_proj, meta_fp32)

            z = F.silu(self.bottleneck_norm(z, keep_fp32=True))
            z = z + F.silu(self.pred_norm(_linear_fp32(self.pred_ffn, z), keep_fp32=True))

            delta = torch.clamp(
                torch.nan_to_num(_linear_fp32(self.pred_up, z), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            gate_logits = torch.clamp(
                torch.nan_to_num(
                    _linear_fp32(self.gate_up, z),
                    nan=0.0,
                    posinf=self.clamp_val,
                    neginf=-self.clamp_val,
                ),
                -self.clamp_val,
                self.clamp_val,
            )
            gate = torch.sigmoid(gate_logits)
            next_expected_fp32 = (1.0 - gate) * e_prev + gate * h_summary + gate * delta
            next_expected_fp32 = torch.clamp(
                torch.nan_to_num(next_expected_fp32, nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )

            # Float32 NaN-safe predictive coding loss for training
            recon_l2 = F.smooth_l1_loss(next_expected_fp32, target_next)
            nxt_l2 = torch.sqrt(next_expected_fp32.pow(2).sum(dim=-1, keepdim=True) + self.eps)
            tgt_l2 = torch.sqrt(target_next.pow(2).sum(dim=-1, keepdim=True) + self.eps)
            recon_dot = (next_expected_fp32 * target_next).sum(dim=-1, keepdim=True)
            recon_cos_sim = torch.clamp(recon_dot / (nxt_l2 * tgt_l2 + self.eps), -1.0, 1.0)
            recon_cos = (0.5 * (1.0 - recon_cos_sim)).mean()

            predictive_loss = 0.50 * surprise_fp32.mean() + 0.35 * recon_l2 + 0.15 * recon_cos
            predictive_loss = torch.clamp(
                torch.nan_to_num(predictive_loss, nan=0.0, posinf=1e4, neginf=0.0),
                0.0,
                1e4,
            )

        updated_packet: Optional[SynapticPacket] = None
        if packet is not None:
            updated_packet = SynapticPacket(
                surprise=surprise_fp32.to(device=packet.device, dtype=packet.dtype),
                dopamine=packet.dopamine,
                noradrenaline=packet.noradrenaline,
                uncertainty=packet.uncertainty,
                cognitive_load=packet.cognitive_load,
                meta_state=packet.meta_state,
            )

        return PredictiveCortexOutput(
            surprise=surprise_fp32.to(orig_dtype),
            next_expected_state=next_expected_fp32.to(orig_dtype),
            predictive_loss=predictive_loss,
            packet=updated_packet,
            cosine_distance=cos_dist,
            normalized_l2_error=norm_l2_err,
        )

    def compute_thinking_budget(
        self,
        surprise: ScalarSignal,
        uncertainty: ScalarSignal,
        min_loops: int = 1,
        max_loops: Optional[int] = None,
    ) -> torch.Tensor:
        """Deterministically route between reflex (1 loop) and deep reasoning (2..max_think_steps)."""
        resolved_max = self.max_think_steps if max_loops is None else int(max_loops)
        if min_loops < 1:
            raise ValueError(f"min_loops must be >= 1, got {min_loops}")
        if resolved_max < min_loops:
            raise ValueError(
                f"max_loops ({resolved_max}) must be >= min_loops ({min_loops})"
            )

        batch_candidates: list[int] = []
        device: Optional[torch.device] = None
        for sig in (surprise, uncertainty):
            if isinstance(sig, torch.Tensor):
                if device is None:
                    device = sig.device
                if sig.dim() >= 1:
                    batch_candidates.append(int(sig.size(0)))

        if device is None:
            device = self.surprise_weights.device
        non_one = [b for b in batch_candidates if b != 1]
        batch_size = non_one[0] if non_one else (batch_candidates[0] if batch_candidates else 1)

        with _autocast_disabled(device):
            s = self._normalize_budget_signal(
                surprise, batch_size=batch_size, device=device, nan_fill=0.5
            )
            u = self._normalize_budget_signal(
                uncertainty, batch_size=batch_size, device=device, nan_fill=0.5
            )
            pressure = torch.clamp(0.70 * s + 0.30 * u, 0.0, 1.0)

            if resolved_max == min_loops:
                return torch.full((batch_size, 1), min_loops, device=device, dtype=torch.long)

            tau = self.surprise_threshold
            excess = torch.clamp((pressure - tau) / max(1.0 - tau, 1e-6), 0.0, 1.0)
            span = float(resolved_max - (min_loops + 1))
            escalated = torch.clamp(
                (min_loops + 1) + torch.round(excess * span).to(torch.long),
                min_loops + 1,
                resolved_max,
            )
            reflex = torch.full_like(escalated, min_loops)
            return torch.where(pressure > tau, escalated, reflex)
