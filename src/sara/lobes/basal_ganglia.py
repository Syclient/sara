"""O(1)-memory Basal Ganglia Action Selection and External Feedback Lobe."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.nervous_system import BusRMSNorm, NeuromodulatorBus, SynapticPacket
from sara.core.config import SaraBrainConfig


ScalarSignal = Union[torch.Tensor, float, int]


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so basal ganglia action selection runs in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


class CognitiveAction(IntEnum):
    """Discrete cognitive/motor policies emitted by BasalGangliaLobe."""

    CONTINUE_THINKING = 0
    EXECUTE_VERIFICATION = 1
    EMIT_RESPONSE = 2
    TRIGGER_CONSOLIDATION = 3


@dataclass
class BasalGangliaOutput:
    """Fixed-size O(1) action policy container produced by BasalGangliaLobe."""

    action_logits: torch.Tensor
    action_probs: torch.Tensor
    selected_action: torch.Tensor
    value_estimate: torch.Tensor


class BasalGangliaLobe(nn.Module):
    """Lightweight (< 450K params) O(1) cognitive action-selection & external-feedback lobe."""

    MAX_PARAM_BUDGET: int = 450_000
    NUM_ACTIONS: int = 4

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

        telemetry_dim = 7
        head_width = 128
        fixed_params = (
            self.d_model
            + self.d_meta
            + telemetry_dim
            + 2 * head_width
            + (head_width * self.NUM_ACTIONS + self.NUM_ACTIONS)
            + (head_width + 1)
            + 2
        )
        linear_coeff = self.d_model + self.d_meta + telemetry_dim + head_width + 3
        remaining = (self.MAX_PARAM_BUDGET - 1) - fixed_params

        if bottleneck_dim is None:
            if remaining <= 0:
                raise ValueError(
                    f"Cannot fit BasalGangliaLobe within {self.MAX_PARAM_BUDGET} params "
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
                    f"Cannot fit BasalGangliaLobe within {self.MAX_PARAM_BUDGET} params"
                )
            resolved_bottleneck = min(256, max_feasible_b)
        else:
            if bottleneck_dim <= 0:
                raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
            resolved_bottleneck = int(bottleneck_dim)

        self.bottleneck_dim = resolved_bottleneck
        self.head_width = head_width

        self.hidden_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.hidden_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)

        policy_in_dim = self.bottleneck_dim + self.d_meta + telemetry_dim
        self.policy_norm = BusRMSNorm(policy_in_dim, eps=self.eps)
        self.policy_fc1 = nn.Linear(policy_in_dim, self.bottleneck_dim, bias=True)
        self.policy_act_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.policy_fc2 = nn.Linear(self.bottleneck_dim, self.head_width, bias=True)
        self.policy_act2_norm = BusRMSNorm(self.head_width, eps=self.eps)
        self.action_head = nn.Linear(self.head_width, self.NUM_ACTIONS, bias=True)
        self.value_head = nn.Linear(self.head_width, 1, bias=True)
        self.policy_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.reward_gain = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"BasalGangliaLobe parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
        )

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @classmethod
    def from_sara_config(
        cls,
        config: SaraBrainConfig,
        bus: Optional[NeuromodulatorBus] = None,
        **kwargs: Any,
    ) -> BasalGangliaLobe:
        """Construct a BasalGangliaLobe aligned to SaraBrainConfig and optional NeuromodulatorBus."""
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
    def _reduce_scalar(
        signal: Optional[ScalarSignal],
        batch_size: int,
        device: torch.device,
        default_val: float,
    ) -> torch.Tensor:
        if signal is None:
            return torch.full((batch_size, 1), default_val, device=device, dtype=torch.float32)
        if isinstance(signal, torch.Tensor):
            t = signal.to(device=device, dtype=torch.float32)
        elif isinstance(signal, (int, float)) and not isinstance(signal, bool):
            t = torch.full((batch_size, 1), float(signal), device=device, dtype=torch.float32)
        else:
            raise TypeError(f"Expected Tensor, int, float, or None, got {type(signal).__name__}")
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
        packet: SynapticPacket,
        *,
        state_saturation: Optional[ScalarSignal] = None,
        threat_score: Optional[ScalarSignal] = None,
    ) -> BasalGangliaOutput:
        """Select cognitive/motor policy distribution over the 4 discrete CognitiveActions."""
        if hidden_state.dim() not in (2, 3):
            raise ValueError(
                f"hidden_state must be 2D [B, d_model] or 3D [B, T, d_model], got {tuple(hidden_state.shape)}"
            )
        if hidden_state.size(-1) != self.d_model:
            raise ValueError(
                f"Expected hidden_state last dim {self.d_model}, got {hidden_state.size(-1)}"
            )
        if not isinstance(packet, SynapticPacket):
            raise TypeError(f"packet must be a SynapticPacket, got {type(packet).__name__}")

        batch_size = int(hidden_state.size(0))
        device = hidden_state.device
        if packet.batch_size != batch_size:
            raise ValueError(f"Batch mismatch: hidden has {batch_size}, packet has {packet.batch_size}")
        if packet.d_meta != self.d_meta:
            raise ValueError(f"d_meta mismatch: expected {self.d_meta}, got {packet.d_meta}")
        if device != self.policy_gain.device or packet.device != device:
            raise ValueError("Device mismatch between hidden_state, packet, and BasalGangliaLobe")

        with _autocast_disabled(device):
            h_fp32 = torch.clamp(
                torch.nan_to_num(hidden_state.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            h_summary = h_fp32.mean(dim=1) if h_fp32.dim() == 3 else h_fp32

            surprise = torch.clamp(torch.nan_to_num(packet.surprise.float(), nan=0.0), 0.0, 1.0)
            dopamine = torch.clamp(torch.nan_to_num(packet.dopamine.float(), nan=0.5), 0.0, 1.0)
            nora = torch.clamp(torch.nan_to_num(packet.noradrenaline.float(), nan=0.0), 0.0, 1.0)
            unc = torch.clamp(torch.nan_to_num(packet.uncertainty.float(), nan=0.5), 0.0, 1.0)
            load = torch.clamp(torch.nan_to_num(packet.cognitive_load.float(), nan=0.0), 0.0, 1.0)
            meta_fp32 = torch.clamp(
                torch.nan_to_num(packet.meta_state.float(), nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                -self.clamp_val,
                self.clamp_val,
            )

            sat = self._reduce_scalar(state_saturation, batch_size, device, 0.0)
            threat = self._reduce_scalar(threat_score, batch_size, device, 0.0)

            # Biologically grounded gating prior across the 4 actions
            prior_think = 2.6 * unc + 1.4 * load - 1.0 * dopamine
            prior_verify = 2.4 * surprise + 1.8 * nora + 2.2 * threat - 0.6 * dopamine
            prior_emit = 2.8 * dopamine * (1.0 - 0.65 * unc) * (1.0 - 0.55 * surprise) * (1.0 - 0.8 * threat)
            prior_sleep = 2.8 * sat + 0.8 * dopamine - 0.6 * load
            prior_logits = torch.cat([prior_think, prior_verify, prior_emit, prior_sleep], dim=-1)

            h_low = _linear_fp32(self.hidden_down, self.hidden_norm(h_summary, keep_fp32=True))
            policy_in = self.policy_norm(
                torch.cat([h_low, meta_fp32, surprise, dopamine, nora, unc, load, sat, threat], dim=-1),
                keep_fp32=True,
            )
            h1 = F.silu(self.policy_act_norm(_linear_fp32(self.policy_fc1, policy_in), keep_fp32=True))
            h2 = F.silu(self.policy_act2_norm(_linear_fp32(self.policy_fc2, h1), keep_fp32=True))

            raw_delta = torch.tanh(
                torch.clamp(_linear_fp32(self.action_head, h2), -self.clamp_val, self.clamp_val)
            )
            p_gain = 0.65 * torch.tanh(torch.clamp(self.policy_gain.float(), -self.clamp_val, self.clamp_val))
            action_logits = torch.clamp(prior_logits + p_gain * raw_delta, -self.clamp_val, self.clamp_val)
            action_probs = F.softmax(action_logits, dim=-1)
            selected_action = torch.argmax(action_probs, dim=-1, keepdim=True)

            r_gain_hint = 0.05 * torch.tanh(torch.clamp(self.reward_gain.float(), -self.clamp_val, self.clamp_val))
            val_raw = torch.clamp(
                torch.nan_to_num(_linear_fp32(self.value_head, h2), nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                -self.clamp_val,
                self.clamp_val,
            )
            value_estimate = torch.tanh(val_raw + 0.5 * (dopamine - 0.5) + r_gain_hint)

        return BasalGangliaOutput(
            action_logits=action_logits,
            action_probs=action_probs,
            selected_action=selected_action,
            value_estimate=value_estimate,
        )

    def ingest_external_feedback(
        self,
        packet: SynapticPacket,
        external_reward: ScalarSignal,
        *,
        bus: Optional[NeuromodulatorBus] = None,
        state_saturation: Optional[ScalarSignal] = None,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> SynapticPacket:
        """Convert concrete external verification/environment rewards into neuromodulatory signals."""
        if not isinstance(packet, SynapticPacket):
            raise TypeError(f"packet must be a SynapticPacket, got {type(packet).__name__}")

        batch_size = packet.batch_size
        device = packet.device
        pkt_dtype = packet.dtype
        if device != self.reward_gain.device:
            raise ValueError(
                f"Device mismatch: packet on {device}, BasalGangliaLobe on {self.reward_gain.device}"
            )

        with _autocast_disabled(device):
            if isinstance(external_reward, torch.Tensor):
                r = external_reward.to(device=device, dtype=torch.float32)
            elif isinstance(external_reward, (int, float)) and not isinstance(external_reward, bool):
                r = torch.full((batch_size, 1), float(external_reward), device=device, dtype=torch.float32)
            else:
                raise TypeError(
                    f"external_reward must be Tensor, int, or float, got {type(external_reward).__name__}"
                )

            r = torch.clamp(torch.nan_to_num(r, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
            if r.dim() == 0:
                r_mat = r.view(1, 1).expand(batch_size, 1)
            elif r.dim() == 1:
                r_mat = r.unsqueeze(-1)
            elif r.dim() == 2:
                r_mat = r if r.size(1) == 1 else r.mean(dim=1, keepdim=True)
            else:
                r_mat = r.mean(dim=tuple(range(1, r.dim()))).unsqueeze(-1)
            if r_mat.size(0) == 1 and batch_size > 1:
                r_mat = r_mat.expand(batch_size, 1)

            r_scale = F.softplus(torch.clamp(self.reward_gain.float(), -self.clamp_val, self.clamp_val)) + 0.5
            r_prob = torch.sigmoid(2.2 * r_scale * r_mat)
            r_err = 1.0 - r_prob

            sat = self._reduce_scalar(state_saturation, batch_size, device, 0.1)

        if bus is not None:
            updated = bus.update_chemistry(
                packet,
                verifier_score=r_prob,
                state_saturation=sat,
                surprise=r_err,
                cognitive_load=torch.clamp(0.6 * r_err + 0.4 * sat, 0.0, 1.0),
                hidden_state=hidden_state,
                verifier_is_logits=False,
            )
            with _autocast_disabled(device):
                # Direct phasic reinforcement burst on top of bus tonic update
                dopa = torch.clamp(0.55 * updated.dopamine.float() + 0.45 * r_prob, 0.0, 1.0)
                nora = torch.clamp(0.55 * updated.noradrenaline.float() + 0.45 * r_err, 0.0, 1.0)
                surp = torch.clamp(0.55 * updated.surprise.float() + 0.45 * r_err, 0.0, 1.0)
            return SynapticPacket(
                surprise=surp.to(pkt_dtype),
                dopamine=dopa.to(pkt_dtype),
                noradrenaline=nora.to(pkt_dtype),
                uncertainty=updated.uncertainty,
                cognitive_load=updated.cognitive_load,
                meta_state=updated.meta_state,
            )

        with _autocast_disabled(device):
            dopa = torch.clamp(0.45 * packet.dopamine.float() + 0.55 * r_prob, 0.0, 1.0)
            nora = torch.clamp(0.45 * packet.noradrenaline.float() + 0.55 * r_err, 0.0, 1.0)
            surp = torch.clamp(0.45 * packet.surprise.float() + 0.55 * r_err, 0.0, 1.0)
            unc = torch.clamp(0.55 * packet.uncertainty.float() + 0.45 * (4.0 * r_prob * r_err), 0.0, 1.0)
            load = torch.clamp(0.55 * packet.cognitive_load.float() + 0.45 * r_err, 0.0, 1.0)

        return SynapticPacket(
            surprise=surp.to(pkt_dtype),
            dopamine=dopa.to(pkt_dtype),
            noradrenaline=nora.to(pkt_dtype),
            uncertainty=unc.to(pkt_dtype),
            cognitive_load=load.to(pkt_dtype),
            meta_state=packet.meta_state,
        )
