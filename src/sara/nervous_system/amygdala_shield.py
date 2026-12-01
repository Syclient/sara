"""O(1)-memory Amygdala Homeostatic Shield for anomaly detection and plasticity braking."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.nervous_system.synaptic_bus import BusRMSNorm, NeuromodulatorBus, SynapticPacket
from sara.core.config import SaraBrainConfig


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so threat detection executes in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


@dataclass
class ShieldOutput:
    """Fixed-size O(1) homeostatic safety telemetry returned by AmygdalaHomeostaticShield."""

    threat_score: torch.Tensor
    ood_score: torch.Tensor
    dopamine_loop_risk: torch.Tensor
    emergency_brake: torch.Tensor
    needs_homeostatic_reset: torch.Tensor
    shield_embedding: torch.Tensor


class AmygdalaHomeostaticShield(nn.Module):
    """Lightweight (< 150K params) O(1) activation-spike, OOD, and false-dopamine guard."""

    MAX_PARAM_BUDGET: int = 150_000

    def __init__(
        self,
        config: Optional[Union[SaraBrainConfig, int]] = None,
        *,
        d_model: Optional[int] = None,
        d_meta: int = 32,
        bottleneck_dim: Optional[int] = None,
        rms_norm_eps: Optional[float] = None,
        brake_threshold: float = 0.65,
        reset_threshold: float = 0.85,
        spike_rms_limit: float = 12.0,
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
        if not (0.0 < brake_threshold < reset_threshold <= 1.0):
            raise ValueError(
                f"Expected 0 < brake_threshold < reset_threshold <= 1, "
                f"got {brake_threshold}, {reset_threshold}"
            )
        if spike_rms_limit <= 0.0:
            raise ValueError(f"spike_rms_limit must be positive, got {spike_rms_limit}")
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.d_model = int(resolved_d_model)
        self.d_meta = int(d_meta)
        self.eps = float(resolved_eps)
        self.brake_threshold = float(brake_threshold)
        self.reset_threshold = float(reset_threshold)
        self.spike_rms_limit = float(spike_rms_limit)
        self.clamp_val = float(clamp_val)

        telemetry_dim = 8
        fixed_params = self.d_model + 2 * self.d_meta + telemetry_dim + 6
        linear_coeff = self.d_model + 2 * self.d_meta + telemetry_dim + 6
        remaining = (self.MAX_PARAM_BUDGET - 1) - fixed_params

        if bottleneck_dim is None:
            if remaining <= 0:
                raise ValueError(
                    f"Cannot fit AmygdalaHomeostaticShield within {self.MAX_PARAM_BUDGET} params "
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
                    f"Cannot fit AmygdalaHomeostaticShield within {self.MAX_PARAM_BUDGET} params"
                )
            resolved_bottleneck = min(96, max_feasible_b)
        else:
            if bottleneck_dim <= 0:
                raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
            resolved_bottleneck = int(bottleneck_dim)

        self.bottleneck_dim = resolved_bottleneck

        # Fixed O(1) running homeostatic baseline buffers (always float32)
        self.register_buffer("running_mean", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("running_rms", torch.ones(1, dtype=torch.float32))
        self.register_buffer("has_baseline", torch.zeros(1, dtype=torch.float32))

        self.hidden_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.hidden_down = nn.Linear(self.d_model, self.bottleneck_dim, bias=False)

        fusion_in_dim = self.bottleneck_dim + self.d_meta + telemetry_dim
        self.fusion_norm = BusRMSNorm(fusion_in_dim, eps=self.eps)
        self.fusion_fc1 = nn.Linear(fusion_in_dim, self.bottleneck_dim, bias=True)
        self.fusion_act_norm = BusRMSNorm(self.bottleneck_dim, eps=self.eps)
        self.shield_emb_out = nn.Linear(self.bottleneck_dim, self.d_meta, bias=True)
        self.shield_emb_norm = BusRMSNorm(self.d_meta, eps=self.eps)
        self.threat_head = nn.Linear(self.bottleneck_dim, 3, bias=True)
        self.threat_gain = nn.Parameter(torch.full((3,), 0.15, dtype=torch.float32))

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"AmygdalaHomeostaticShield parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
        )

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _apply(self, fn: Any, recurse: bool = True) -> AmygdalaHomeostaticShield:
        """Apply device/dtype transforms while preserving float32 O(1) baseline buffers."""
        super()._apply(fn, recurse=recurse)
        if self.running_mean.dtype != torch.float32:
            self.running_mean = self.running_mean.float()
        if self.running_rms.dtype != torch.float32:
            self.running_rms = self.running_rms.float()
        if self.has_baseline.dtype != torch.float32:
            self.has_baseline = self.has_baseline.float()
        return self

    @classmethod
    def from_sara_config(
        cls,
        config: SaraBrainConfig,
        bus: Optional[NeuromodulatorBus] = None,
        **kwargs: Any,
    ) -> AmygdalaHomeostaticShield:
        """Construct an AmygdalaHomeostaticShield aligned to SaraBrainConfig and optional bus."""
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
    def _collect_state_tensors(past_states: Any) -> list[torch.Tensor]:
        if past_states is None:
            return []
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
        return collected

    def forward(
        self,
        hidden_state: torch.Tensor,
        past_states: Any = None,
        packet: Optional[SynapticPacket] = None,
        *,
        raw_signal: Optional[torch.Tensor] = None,
        update_baseline: Optional[bool] = None,
    ) -> ShieldOutput:
        """Evaluate threat/OOD/false-dopamine risk and emit emergency brake in [0, 1]."""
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
        if device != self.threat_gain.device:
            raise ValueError(
                f"Device mismatch: hidden_state on {device}, AmygdalaHomeostaticShield on {self.threat_gain.device}"
            )

        if packet is not None:
            if not isinstance(packet, SynapticPacket):
                raise TypeError(f"packet must be SynapticPacket or None, got {type(packet).__name__}")
            if packet.batch_size != batch_size:
                raise ValueError(
                    f"Batch mismatch: hidden_state has {batch_size}, packet has {packet.batch_size}"
                )
            if packet.d_meta != self.d_meta:
                raise ValueError(f"d_meta mismatch: expected {self.d_meta}, got {packet.d_meta}")
            if packet.device != device:
                raise ValueError(f"Device mismatch: packet on {packet.device}, expected {device}")

        inspect_tensor = hidden_state if raw_signal is None else raw_signal
        should_update = self.training if update_baseline is None else bool(update_baseline)

        with _autocast_disabled(device):
            raw_fp32 = inspect_tensor.float()
            nonfinite_mask = ~torch.isfinite(raw_fp32)
            nonfinite_frac = nonfinite_mask.float().flatten(start_dim=1).mean(dim=1, keepdim=True)

            finite_vals = torch.where(nonfinite_mask, torch.zeros_like(raw_fp32), raw_fp32)
            finite_clamped = torch.clamp(finite_vals, -1e4, 1e4)
            raw_flat = finite_clamped.flatten(start_dim=1)
            raw_rms = torch.sqrt(raw_flat.pow(2).mean(dim=1, keepdim=True) + self.eps)
            max_abs = raw_flat.abs().amax(dim=1, keepdim=True)

            h_clean = torch.clamp(
                torch.nan_to_num(hidden_state.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            h_summary = h_clean.mean(dim=1) if h_clean.dim() == 3 else h_clean

            # Snapshot O(1) running buffers before in-place EMA updates so autograd versions stay intact
            mu = self.running_mean.detach().float().clone().unsqueeze(0)
            baseline_rms = torch.clamp(self.running_rms.detach().float().clone(), min=0.5, max=1e3)
            hb_prev = self.has_baseline.detach().float().clone()

            # Activation norm spike detector
            norm_spike = torch.clamp(
                (raw_rms - self.spike_rms_limit) / (self.spike_rms_limit + raw_rms),
                0.0,
                1.0,
            )
            abs_spike = torch.clamp((max_abs - 25.0) / (25.0 + max_abs), 0.0, 1.0)
            rel_spike = hb_prev * torch.clamp(
                ((raw_rms / (baseline_rms + 1.0)) - 3.5) / 6.0,
                0.0,
                1.0,
            )
            spike_score = torch.clamp(
                torch.maximum(torch.maximum(norm_spike, abs_spike), rel_spike),
                0.0,
                1.0,
            )

            # Out-of-distribution deviation against O(1) running homeostatic centroid
            h_l2 = torch.sqrt(h_summary.pow(2).sum(dim=-1, keepdim=True) + self.eps)
            mu_l2 = torch.sqrt(mu.pow(2).sum(dim=-1, keepdim=True) + self.eps)
            dot = (h_summary * mu).sum(dim=-1, keepdim=True)
            cos_dist = torch.clamp(0.5 * (1.0 - dot / (h_l2 * mu_l2 + self.eps)), 0.0, 1.0)
            diff_l2 = torch.sqrt((h_summary - mu).pow(2).sum(dim=-1, keepdim=True) + self.eps)
            rel_l2 = torch.clamp(diff_l2 / (h_l2 + mu_l2 + 1.0), 0.0, 1.0)
            ood_raw = hb_prev * (0.5 * cos_dist + 0.5 * rel_l2)
            ood_base = torch.clamp(torch.maximum(ood_raw, 0.85 * spike_score), 0.0, 1.0)

            # Recurrent state norm anomaly across fixed O(1) state list
            state_tensors = self._collect_state_tensors(past_states)
            if state_tensors:
                st_rms_list: list[torch.Tensor] = []
                for st in state_tensors:
                    st_raw = st.to(device=device, dtype=torch.float32)
                    st_nf = (~torch.isfinite(st_raw)).float().flatten(start_dim=1).mean(dim=1, keepdim=True)
                    st_clean = torch.clamp(torch.nan_to_num(st_raw, nan=0.0, posinf=1e4, neginf=-1e4), -1e4, 1e4)
                    st_r = torch.sqrt(st_clean.flatten(start_dim=1).pow(2).mean(dim=1, keepdim=True) + self.eps)
                    st_anom = torch.clamp(
                        torch.maximum(st_nf, (st_r - 15.0) / (15.0 + st_r)),
                        0.0,
                        1.0,
                    )
                    if st_anom.size(0) == 1 and batch_size > 1:
                        st_anom = st_anom.expand(batch_size, 1)
                    st_rms_list.append(st_anom)
                state_anomaly = torch.stack(st_rms_list, dim=0).amax(dim=0)
            else:
                state_anomaly = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)

            if packet is not None:
                dopa = torch.clamp(torch.nan_to_num(packet.dopamine.float(), nan=0.5), 0.0, 1.0)
                surprise = torch.clamp(torch.nan_to_num(packet.surprise.float(), nan=0.0), 0.0, 1.0)
                unc = torch.clamp(torch.nan_to_num(packet.uncertainty.float(), nan=0.5), 0.0, 1.0)
                nora = torch.clamp(torch.nan_to_num(packet.noradrenaline.float(), nan=0.0), 0.0, 1.0)
                prev_meta = torch.clamp(
                    torch.nan_to_num(packet.meta_state.float(), nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                    -self.clamp_val,
                    self.clamp_val,
                )
            else:
                dopa = torch.full((batch_size, 1), 0.5, device=device, dtype=torch.float32)
                surprise = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
                unc = torch.full((batch_size, 1), 0.5, device=device, dtype=torch.float32)
                nora = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
                prev_meta = torch.zeros((batch_size, self.d_meta), device=device, dtype=torch.float32)

            # False-positive dopamine loop: high dopamine despite simultaneous high surprise or uncertainty
            conflict_signal = torch.maximum(surprise, torch.maximum(unc, nora))
            dopa_excess = torch.clamp((dopa - 0.65) / 0.30, 0.0, 1.0)
            conflict_excess = torch.clamp((conflict_signal - 0.45) / 0.35, 0.0, 1.0)
            dopa_loop_base = torch.clamp(dopa_excess * conflict_excess, 0.0, 1.0)

            # Update running baseline only on calm finite batches (branchless, zero host sync)
            if should_update:
                with torch.no_grad():
                    calm_mask = ((nonfinite_frac == 0.0) & (spike_score < 0.25)).float()
                    calm_count = calm_mask.sum()
                    has_calm = (calm_count > 0.0).float()
                    safe_h = (h_summary.detach() * calm_mask).sum(dim=0) / calm_count.clamp(min=1.0)
                    safe_r = (raw_rms.detach() * calm_mask).sum() / calm_count.clamp(min=1.0)
                    hb = self.has_baseline.float()
                    decay = (0.05 * hb + 1.0 * (1.0 - hb)) * has_calm
                    self.running_mean.mul_(1.0 - decay.squeeze(0)).add_(decay.squeeze(0) * safe_h)
                    self.running_rms.mul_(1.0 - decay.squeeze(0)).add_(decay.squeeze(0) * safe_r)
                    self.has_baseline.copy_(torch.maximum(hb, has_calm.view_as(hb)))

            # Low-rank learned security policy fusion
            h_low = _linear_fp32(self.hidden_down, self.hidden_norm(h_summary, keep_fp32=True))
            telemetry = torch.cat(
                [
                    nonfinite_frac,
                    spike_score,
                    ood_base,
                    state_anomaly,
                    dopa_loop_base,
                    dopa,
                    surprise,
                    unc,
                ],
                dim=-1,
            )
            fusion_in = self.fusion_norm(torch.cat([h_low, prev_meta, telemetry], dim=-1), keep_fp32=True)
            h_fused = F.silu(
                self.fusion_act_norm(_linear_fp32(self.fusion_fc1, fusion_in), keep_fp32=True)
            )
            shield_emb = self.shield_emb_norm(
                _linear_fp32(self.shield_emb_out, h_fused),
                keep_fp32=True,
            )
            shield_emb = torch.clamp(torch.tanh(shield_emb), -1.0, 1.0)

            learned_delta = torch.tanh(
                torch.clamp(
                    _linear_fp32(self.threat_head, h_fused),
                    -self.clamp_val,
                    self.clamp_val,
                )
            )
            gain = 0.12 * torch.tanh(
                torch.clamp(self.threat_gain.float(), -self.clamp_val, self.clamp_val)
            )

            ood_score = torch.clamp(ood_base + gain[0] * learned_delta[:, 0:1], 0.0, 1.0)
            dopa_loop_risk = torch.clamp(dopa_loop_base + gain[1] * learned_delta[:, 1:2], 0.0, 1.0)

            severe_nonfinite = torch.clamp(nonfinite_frac * 10.0, 0.0, 1.0)
            threat_raw = torch.maximum(
                torch.maximum(severe_nonfinite, torch.maximum(spike_score, state_anomaly)),
                torch.maximum(dopa_loop_risk, 0.70 * ood_score),
            )
            threat_score = torch.clamp(
                threat_raw + 0.5 * gain[2] * learned_delta[:, 2:3],
                0.0,
                1.0,
            )
            # Deterministic escalation guarantees nonfinite or hard spikes immediately fire brake
            threat_score = torch.maximum(threat_score, torch.maximum(severe_nonfinite, spike_score))

            brake_gate = torch.sigmoid(10.0 * (threat_score - self.brake_threshold))
            hard_brake = (threat_score >= self.brake_threshold).float()
            emergency_brake = torch.clamp(torch.maximum(hard_brake * threat_score, brake_gate * threat_score), 0.0, 1.0)

            needs_reset = (
                (nonfinite_frac > 0.0) | (threat_score >= self.reset_threshold)
            ).float()

        return ShieldOutput(
            threat_score=threat_score,
            ood_score=ood_score,
            dopamine_loop_risk=dopa_loop_risk,
            emergency_brake=emergency_brake,
            needs_homeostatic_reset=needs_reset,
            shield_embedding=shield_emb.to(hidden_state.dtype),
        )

    @torch.no_grad()
    def apply_homeostatic_reset(
        self,
        past_states: dict[str, Any],
        packet: SynapticPacket,
        expected_state: torch.Tensor,
        shield_out: ShieldOutput,
    ) -> tuple[dict[str, Any], SynapticPacket, torch.Tensor]:
        """Pull unstable recurrent states and neuromodulators safely back to homeostatic baseline."""
        device = expected_state.device
        batch_size = packet.batch_size
        pkt_dtype = packet.dtype
        exp_dtype = expected_state.dtype

        with _autocast_disabled(device):
            reset_mask = torch.clamp(
                torch.nan_to_num(shield_out.needs_homeostatic_reset.float(), nan=0.0),
                0.0,
                1.0,
            )
            reset_4d = reset_mask.view(batch_size, 1, 1, 1)

            def _calm_state_list(group: Optional[list[Optional[torch.Tensor]]]) -> Optional[list[Optional[torch.Tensor]]]:
                if group is None:
                    return None
                out_list: list[Optional[torch.Tensor]] = []
                for s in group:
                    if s is None:
                        out_list.append(None)
                    else:
                        s_clean = torch.clamp(
                            torch.nan_to_num(s.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e3, neginf=-1e3),
                            -1e3,
                            1e3,
                        )
                        out_list.append((1.0 - reset_4d) * s_clean)
                return out_list

            safe_past: dict[str, Any] = {
                "hippocampal_states": _calm_state_list(past_states.get("hippocampal_states")),
                "fast_weights": _calm_state_list(past_states.get("fast_weights")),
                "seq_len_seen": int(past_states.get("seq_len_seen", 0)),
            }

            surprise = torch.clamp(
                (1.0 - reset_mask) * torch.nan_to_num(packet.surprise.float(), nan=0.0),
                0.0,
                1.0,
            )
            dopamine = torch.clamp(
                (1.0 - reset_mask) * torch.nan_to_num(packet.dopamine.float(), nan=0.5)
                + reset_mask * 0.5,
                0.0,
                1.0,
            )
            noradrenaline = torch.clamp(
                (1.0 - reset_mask) * torch.nan_to_num(packet.noradrenaline.float(), nan=0.0),
                0.0,
                1.0,
            )
            uncertainty = torch.clamp(
                (1.0 - reset_mask) * torch.nan_to_num(packet.uncertainty.float(), nan=0.5)
                + reset_mask * 0.5,
                0.0,
                1.0,
            )
            cognitive_load = torch.clamp(
                (1.0 - reset_mask) * torch.nan_to_num(packet.cognitive_load.float(), nan=0.0),
                0.0,
                1.0,
            )
            meta_clean = torch.clamp(
                torch.nan_to_num(packet.meta_state.float(), nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                -self.clamp_val,
                self.clamp_val,
            )
            meta_state = (1.0 - reset_mask) * meta_clean

            exp_clean = torch.clamp(
                torch.nan_to_num(expected_state.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            mu = self.running_mean.to(device=device, dtype=torch.float32).unsqueeze(0)
            target_exp = mu * self.has_baseline.to(device=device, dtype=torch.float32)
            safe_expected = (1.0 - reset_mask) * exp_clean + reset_mask * target_exp

        safe_packet = SynapticPacket(
            surprise=surprise.to(pkt_dtype),
            dopamine=dopamine.to(pkt_dtype),
            noradrenaline=noradrenaline.to(pkt_dtype),
            uncertainty=uncertainty.to(pkt_dtype),
            cognitive_load=cognitive_load.to(pkt_dtype),
            meta_state=meta_state.to(pkt_dtype),
        )
        return safe_past, safe_packet, safe_expected.to(exp_dtype)
