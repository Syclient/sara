"""O(1)-memory Metacognitive Self-Awareness Lobe for Sara-Brain."""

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
    """Disable AMP autocast on CPU/CUDA so metacognitive math executes in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


@dataclass
class MetacognitiveOutput:
    """Fixed-size O(1) output container produced by MetacognitiveLobe."""

    state_saturation: torch.Tensor
    epistemic_uncertainty: torch.Tensor
    should_escalate: torch.Tensor
    metacog_embedding: torch.Tensor
    packet: Optional[SynapticPacket] = None


class MetacognitiveLobe(nn.Module):
    """Lightweight (< 300K params) O(1) metacognitive self-awareness lobe."""

    MAX_PARAM_BUDGET: int = 300_000

    def __init__(
        self,
        config: Optional[Union[SaraBrainConfig, int]] = None,
        *,
        d_model: Optional[int] = None,
        d_meta: int = 32,
        bottleneck_dim: Optional[int] = None,
        rms_norm_eps: Optional[float] = None,
        verifier_threshold: Optional[float] = None,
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
        resolved_threshold = (
            float(verifier_threshold)
            if verifier_threshold is not None
            else float(getattr(ref_cfg, "verifier_threshold", 0.45))
        )

        if resolved_d_model <= 0:
            raise ValueError(f"d_model must be positive, got {resolved_d_model}")
        if d_meta <= 0:
            raise ValueError(f"d_meta must be positive, got {d_meta}")
        if resolved_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {resolved_eps}")
        if not (0.0 < resolved_threshold < 1.0):
            raise ValueError(
                f"verifier_threshold must be in (0, 1), got {resolved_threshold}"
            )
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.d_model = resolved_d_model
        self.d_meta = d_meta
        self.eps = resolved_eps
        self.verifier_threshold = resolved_threshold
        self.clamp_val = float(clamp_val)

        fixed_params = self.d_model + 3 * self.d_meta + 12
        linear_coeff = self.d_model + 2 * self.d_meta + 11
        remaining = (self.MAX_PARAM_BUDGET - 1) - fixed_params

        if bottleneck_dim is None:
            if remaining <= 0:
                raise ValueError(
                    f"Cannot fit MetacognitiveLobe within {self.MAX_PARAM_BUDGET} parameters "
                    f"for d_model={self.d_model}, d_meta={self.d_meta}"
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
                    f"Cannot fit MetacognitiveLobe within {self.MAX_PARAM_BUDGET} parameters "
                    f"for d_model={self.d_model}, d_meta={self.d_meta}"
                )
            resolved_bottleneck = min(192, max_feasible_b)
        else:
            if bottleneck_dim <= 0:
                raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
            resolved_bottleneck = int(bottleneck_dim)

        self.bottleneck_dim = resolved_bottleneck

        self.hidden_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.hidden_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)

        fusion_in_dim = self.bottleneck_dim + self.d_meta + 6
        self.fusion_norm = BusRMSNorm(fusion_in_dim, eps=self.eps)
        self.fusion_fc1 = nn.Linear(fusion_in_dim, self.bottleneck_dim, bias=True)
        self.fusion_act_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.meta_out = nn.Linear(self.bottleneck_dim, self.d_meta, bias=True)
        self.meta_out_norm = BusRMSNorm(self.d_meta, eps=self.eps)
        self.head_out = nn.Linear(self.bottleneck_dim, 2, bias=True)

        self.uncertainty_gain = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.escalate_gain = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.saturation_weights = nn.Parameter(
            torch.tensor([1.1, 0.0], dtype=torch.float32)
        )

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"MetacognitiveLobe parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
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
    ) -> MetacognitiveLobe:
        """Construct a MetacognitiveLobe aligned to SaraBrainConfig and optional NeuromodulatorBus."""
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

    @staticmethod
    def _collect_state_tensors(past_states: Any) -> list[torch.Tensor]:
        """Extract all non-None state tensors from a tensor, sequence, or nested dict."""
        collected: list[torch.Tensor] = []
        stack: list[Any] = [past_states]

        while stack:
            node = stack.pop()
            if node is None:
                continue
            if isinstance(node, torch.Tensor):
                collected.append(node)
            elif isinstance(node, dict):
                stack.extend(node.values())
            elif isinstance(node, (list, tuple)):
                stack.extend(node)

        if not collected:
            raise ValueError(
                "past_states must contain at least one non-None torch.Tensor"
            )
        return collected

    def measure_saturation(self, past_states: Any) -> torch.Tensor:
        """Measure O(1) state saturation [B, 1] via activation norm density and variance compression."""
        state_tensors = self._collect_state_tensors(past_states)
        batch_size = int(state_tensors[0].size(0)) if state_tensors[0].dim() >= 1 else 1
        ref_device = self.saturation_weights.device
        state_device = state_tensors[0].device

        with _autocast_disabled(state_device):
            sat_weights = F.softmax(
                torch.clamp(
                    self.saturation_weights.to(device=state_device, dtype=torch.float32),
                    -self.clamp_val,
                    self.clamp_val,
                ),
                dim=0,
            )
            eps_sqrt = math.sqrt(self.eps)
            sat_terms: list[torch.Tensor] = []

            for tensor in state_tensors:
                if tensor.dim() < 2:
                    raise ValueError(
                        f"Each state tensor must have rank >= 2, got shape {tuple(tensor.shape)}"
                    )
                if tensor.size(0) != batch_size:
                    raise ValueError(
                        f"Batch size mismatch across state tensors: expected {batch_size}, "
                        f"got {tensor.size(0)}"
                    )
                s_fp32 = torch.nan_to_num(
                    tensor.to(device=state_device, dtype=torch.float32),
                    nan=0.0,
                    posinf=1e4,
                    neginf=-1e4,
                )
                s_fp32 = torch.clamp(s_fp32, -1e4, 1e4)
                flat = s_fp32.flatten(start_dim=1)

                mean_sq = flat.pow(2).mean(dim=1, keepdim=True)
                rms = torch.clamp(torch.sqrt(mean_sq + self.eps) - eps_sqrt, min=0.0)
                norm_density = rms / (1.0 + rms)

                mean_val = flat.mean(dim=1, keepdim=True)
                var_val = (flat - mean_val).pow(2).mean(dim=1, keepdim=True)
                activity = mean_sq / (mean_sq + 0.05)
                collapse_ratio = torch.clamp(1.0 - var_val / (mean_sq + self.eps), 0.0, 1.0)
                var_compression = activity * collapse_ratio

                sat_i = sat_weights[0] * norm_density + sat_weights[1] * var_compression
                sat_terms.append(sat_i)

            sat_mean = torch.stack(sat_terms, dim=0).mean(dim=0)
            sat_mean = torch.clamp(
                torch.nan_to_num(sat_mean, nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
        return sat_mean.to(device=state_device if state_device == ref_device else state_device)

    def _reduce_verifier_signal(
        self,
        verifier_score: ScalarSignal,
        batch_size: int,
        device: torch.device,
        *,
        is_logits: bool,
    ) -> torch.Tensor:
        """Sanitize and reduce verifier logits or probabilities to [B, 1] float32 in [0, 1]."""
        if isinstance(verifier_score, torch.Tensor):
            t = verifier_score.to(device=device, dtype=torch.float32)
        elif isinstance(verifier_score, (int, float)) and not isinstance(verifier_score, bool):
            t = torch.full((batch_size, 1), float(verifier_score), device=device, dtype=torch.float32)
        else:
            raise TypeError(
                f"verifier_score must be Tensor, int, or float, got {type(verifier_score).__name__}"
            )

        if is_logits:
            t = torch.nan_to_num(t, nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val)
            t = torch.clamp(t, -self.clamp_val, self.clamp_val)
        else:
            t = torch.nan_to_num(t, nan=0.5, posinf=1.0, neginf=0.0)
            t = torch.clamp(t, 0.0, 1.0)

        if t.dim() == 0:
            reduced = t.view(1, 1).expand(batch_size, 1)
        else:
            if t.size(0) not in (1, batch_size):
                raise ValueError(
                    f"verifier_score batch mismatch: expected {batch_size} or 1, got {t.size(0)}"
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

        return torch.sigmoid(reduced) if is_logits else reduced

    def forward(
        self,
        hidden_state: torch.Tensor,
        past_states: Any,
        verifier_score: ScalarSignal,
        packet: Optional[SynapticPacket] = None,
        is_verifier_logits: bool = True,
    ) -> MetacognitiveOutput:
        """Compute saturation, epistemic uncertainty, escalation signal, and updated SynapticPacket."""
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
        device = hidden_state.device
        orig_dtype = hidden_state.dtype

        if device != self.uncertainty_gain.device:
            raise ValueError(
                f"Device mismatch: hidden_state on {device}, "
                f"MetacognitiveLobe on {self.uncertainty_gain.device}"
            )

        if packet is not None:
            if not isinstance(packet, SynapticPacket):
                raise TypeError(
                    f"packet must be a SynapticPacket or None, got {type(packet).__name__}"
                )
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
            h_summary = h_fp32.mean(dim=1) if h_fp32.dim() == 3 else h_fp32

            sat_fp32 = self.measure_saturation(past_states).to(device=device, dtype=torch.float32)
            if sat_fp32.size(0) == 1 and batch_size > 1:
                sat_fp32 = sat_fp32.expand(batch_size, 1)
            elif sat_fp32.size(0) != batch_size:
                raise ValueError(
                    f"past_states batch size {sat_fp32.size(0)} does not match hidden_state {batch_size}"
                )

            v_prob = self._reduce_verifier_signal(
                verifier_score,
                batch_size=batch_size,
                device=device,
                is_logits=is_verifier_logits,
            )

            if packet is not None:
                prev_meta = torch.clamp(
                    torch.nan_to_num(
                        packet.meta_state.float(),
                        nan=0.0,
                        posinf=self.clamp_val,
                        neginf=-self.clamp_val,
                    ),
                    -self.clamp_val,
                    self.clamp_val,
                )
                prev_surprise = torch.clamp(
                    torch.nan_to_num(packet.surprise.float(), nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                )
                prev_uncertainty = torch.clamp(
                    torch.nan_to_num(packet.uncertainty.float(), nan=0.5, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                )
            else:
                prev_meta = torch.zeros(batch_size, self.d_meta, device=device, dtype=torch.float32)
                prev_surprise = torch.zeros(batch_size, 1, device=device, dtype=torch.float32)
                prev_uncertainty = torch.full((batch_size, 1), 0.5, device=device, dtype=torch.float32)

            aleatoric_u = 4.0 * v_prob * (1.0 - v_prob)
            verifier_deficit = 1.0 - v_prob
            epistemic_base = torch.clamp(
                0.45 * verifier_deficit
                + 0.35 * sat_fp32
                + 0.20 * torch.maximum(aleatoric_u, prev_surprise),
                0.0,
                1.0,
            )
            escalate_base = torch.clamp(
                0.55 * epistemic_base + 0.25 * verifier_deficit + 0.20 * sat_fp32,
                0.0,
                1.0,
            )

            h_low = _linear_fp32(self.hidden_down, self.hidden_norm(h_summary, keep_fp32=True))
            fusion_in = torch.cat(
                [
                    h_low,
                    prev_meta,
                    v_prob,
                    v_prob - self.verifier_threshold,
                    sat_fp32,
                    aleatoric_u,
                    prev_surprise,
                    prev_uncertainty,
                ],
                dim=-1,
            )
            fusion_in = self.fusion_norm(fusion_in, keep_fp32=True)
            h_fused = F.silu(
                self.fusion_act_norm(_linear_fp32(self.fusion_fc1, fusion_in), keep_fp32=True)
            )

            metacog_emb = self.meta_out_norm(_linear_fp32(self.meta_out, h_fused), keep_fp32=True)
            metacog_emb = torch.clamp(
                torch.nan_to_num(
                    metacog_emb, nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val
                ),
                -self.clamp_val,
                self.clamp_val,
            )

            head_delta = torch.tanh(
                torch.clamp(
                    torch.nan_to_num(
                        _linear_fp32(self.head_out, h_fused),
                        nan=0.0,
                        posinf=self.clamp_val,
                        neginf=-self.clamp_val,
                    ),
                    -self.clamp_val,
                    self.clamp_val,
                )
            )

            u_gain = 0.35 * torch.tanh(
                torch.clamp(self.uncertainty_gain.float(), -self.clamp_val, self.clamp_val)
            )
            e_gain = 0.35 * torch.tanh(
                torch.clamp(self.escalate_gain.float(), -self.clamp_val, self.clamp_val)
            )

            u_logit = torch.clamp(
                torch.logit(torch.clamp(epistemic_base, 1e-4, 1.0 - 1e-4))
                + u_gain * head_delta[:, 0:1],
                -self.clamp_val,
                self.clamp_val,
            )
            e_logit = torch.clamp(
                torch.logit(torch.clamp(escalate_base, 1e-4, 1.0 - 1e-4))
                + e_gain * head_delta[:, 1:2],
                -self.clamp_val,
                self.clamp_val,
            )

            epistemic_u = torch.clamp(
                torch.nan_to_num(torch.sigmoid(u_logit), nan=0.5, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            should_escalate = torch.clamp(
                torch.nan_to_num(torch.sigmoid(e_logit), nan=0.5, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )

        updated_packet: Optional[SynapticPacket] = None
        if packet is not None:
            with _autocast_disabled(packet.device):
                clean_surprise = torch.clamp(
                    torch.nan_to_num(packet.surprise.float(), nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                ).to(device=packet.device, dtype=packet.dtype)
                clean_dopamine = torch.clamp(
                    torch.nan_to_num(packet.dopamine.float(), nan=0.5, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                ).to(device=packet.device, dtype=packet.dtype)
                clean_noradrenaline = torch.clamp(
                    torch.nan_to_num(packet.noradrenaline.float(), nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                ).to(device=packet.device, dtype=packet.dtype)
                clean_load = torch.clamp(
                    torch.nan_to_num(packet.cognitive_load.float(), nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                ).to(device=packet.device, dtype=packet.dtype)
            updated_packet = SynapticPacket(
                surprise=clean_surprise,
                dopamine=clean_dopamine,
                noradrenaline=clean_noradrenaline,
                uncertainty=epistemic_u.to(device=packet.device, dtype=packet.dtype),
                cognitive_load=clean_load,
                meta_state=metacog_emb.to(device=packet.device, dtype=packet.dtype),
            )

        return MetacognitiveOutput(
            state_saturation=sat_fp32.to(orig_dtype),
            epistemic_uncertainty=epistemic_u.to(orig_dtype),
            should_escalate=should_escalate.to(orig_dtype),
            metacog_embedding=metacog_emb.to(orig_dtype),
            packet=updated_packet,
        )
