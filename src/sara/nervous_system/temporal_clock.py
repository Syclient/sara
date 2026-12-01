"""O(1)-memory Circadian Temporal Clock for continuous biological trace decay."""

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


TimeSignal = Union[torch.Tensor, float, int, None]


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so circadian timing math runs in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


@dataclass
class TemporalClockOutput:
    """Fixed-size O(1) output emitted by CircadianTemporalClock."""

    phase_vector: torch.Tensor
    fast_weight_decay: torch.Tensor
    packet_decay: torch.Tensor
    delta_t_sec: torch.Tensor


class CircadianTemporalClock(nn.Module):
    """Lightweight (< 100K params) O(1) multi-scale temporal phase & biological trace-decay clock."""

    MAX_PARAM_BUDGET: int = 100_000

    def __init__(
        self,
        config: Optional[Union[SaraBrainConfig, int]] = None,
        *,
        d_meta: int = 32,
        n_freqs: int = 16,
        hidden_dim: int = 96,
        rms_norm_eps: Optional[float] = None,
        clamp_val: float = 10.0,
    ) -> None:
        super().__init__()

        ref_cfg = SaraBrainConfig() if (config is None or isinstance(config, int)) else config
        resolved_eps = (
            float(rms_norm_eps)
            if rms_norm_eps is not None
            else float(getattr(ref_cfg, "rms_norm_eps", 1e-6))
        )

        if d_meta <= 0:
            raise ValueError(f"d_meta must be positive, got {d_meta}")
        if n_freqs <= 0:
            raise ValueError(f"n_freqs must be positive, got {n_freqs}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if resolved_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {resolved_eps}")
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.d_meta = int(d_meta)
        self.n_freqs = int(n_freqs)
        self.hidden_dim = int(hidden_dim)
        self.eps = float(resolved_eps)
        self.clamp_val = float(clamp_val)

        # Log-spaced circadian / ultradian frequencies covering seconds to 24-hour cycles
        init_freqs = torch.linspace(-2.5, 2.5, self.n_freqs, dtype=torch.float32)
        self.log_freqs = nn.Parameter(init_freqs)

        # Learnable baseline biological half-life logits for fast weights and neuromodulator packet
        self.fast_decay_rate_logit = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.packet_decay_rate_logit = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

        time_feat_dim = 2 * self.n_freqs + 2
        self.time_norm = BusRMSNorm(time_feat_dim, eps=self.eps)
        self.time_fc1 = nn.Linear(time_feat_dim, self.hidden_dim, bias=True)
        self.hidden_norm = BusRMSNorm(self.hidden_dim, eps=self.eps)
        self.meta_proj = nn.Linear(self.d_meta, self.hidden_dim, bias=True)
        self.phase_out = nn.Linear(self.hidden_dim, self.d_meta, bias=True)
        self.phase_norm = BusRMSNorm(self.d_meta, eps=self.eps)
        self.decay_head = nn.Linear(self.hidden_dim, 2, bias=True)

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"CircadianTemporalClock parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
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
    ) -> CircadianTemporalClock:
        """Construct a CircadianTemporalClock aligned to SaraBrainConfig and optional NeuromodulatorBus."""
        if bus is not None:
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

    def _normalize_delta_t(
        self,
        delta_t: TimeSignal,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if delta_t is None:
            return torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
        if isinstance(delta_t, (int, float)) and not isinstance(delta_t, bool):
            val = float(delta_t)
            if not math.isfinite(val) or val < 0.0:
                val = 0.0
            return torch.full((batch_size, 1), min(val, 1e7), device=device, dtype=torch.float32)
        if not isinstance(delta_t, torch.Tensor):
            raise TypeError(
                f"delta_t must be Tensor, int, float, or None, got {type(delta_t).__name__}"
            )

        t = delta_t.to(device=device, dtype=torch.float32)
        t = torch.nan_to_num(t, nan=0.0, posinf=1e7, neginf=0.0)
        t = torch.clamp(t, 0.0, 1e7)

        if t.dim() == 0:
            return t.view(1, 1).expand(batch_size, 1)
        if t.size(0) not in (1, batch_size):
            raise ValueError(
                f"delta_t batch mismatch: expected {batch_size} or 1, got {t.size(0)}"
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
        delta_t: TimeSignal = None,
        packet: Optional[SynapticPacket] = None,
        *,
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> TemporalClockOutput:
        """Encode elapsed seconds into circadian phase vector and continuous trace decay factors."""
        ref_device = self.log_freqs.device
        target_device = packet.device if packet is not None else (ref_device if device is None else torch.device(device))
        if target_device != ref_device:
            raise ValueError(
                f"Device mismatch: inputs on {target_device}, CircadianTemporalClock on {ref_device}"
            )

        if packet is not None:
            if not isinstance(packet, SynapticPacket):
                raise TypeError(f"packet must be SynapticPacket or None, got {type(packet).__name__}")
            if packet.d_meta != self.d_meta:
                raise ValueError(
                    f"d_meta mismatch: expected {self.d_meta}, got {packet.d_meta}"
                )
            resolved_batch = packet.batch_size if batch_size is None else int(batch_size)
            if resolved_batch != packet.batch_size:
                raise ValueError(
                    f"Batch size mismatch: packet has {packet.batch_size}, got {resolved_batch}"
                )
            orig_dtype = packet.dtype if dtype is None else dtype
        else:
            if isinstance(delta_t, torch.Tensor) and delta_t.dim() >= 1:
                inferred_b = int(delta_t.size(0))
            else:
                inferred_b = 1
            resolved_batch = inferred_b if batch_size is None else int(batch_size)
            orig_dtype = self.log_freqs.dtype if dtype is None else dtype

        if resolved_batch < 1:
            raise ValueError(f"batch_size must be >= 1, got {resolved_batch}")

        with _autocast_disabled(target_device):
            dt_sec = self._normalize_delta_t(delta_t, resolved_batch, target_device)
            log_dt = torch.log1p(dt_sec)  # Exact 0.0 when delta_t == 0

            freqs = torch.exp(torch.clamp(self.log_freqs.float(), -5.0, 5.0)).unsqueeze(0)
            angles = log_dt * freqs
            time_feats = torch.cat(
                [
                    torch.sin(angles),
                    torch.cos(angles),
                    log_dt / 16.0,
                    torch.tanh(dt_sec / 300.0),
                ],
                dim=-1,
            )
            time_normed = self.time_norm(time_feats, keep_fp32=True)
            h_time = _linear_fp32(self.time_fc1, time_normed)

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
            else:
                prev_meta = torch.zeros(
                    (resolved_batch, self.d_meta),
                    device=target_device,
                    dtype=torch.float32,
                )

            h_fused = F.silu(
                self.hidden_norm(h_time + _linear_fp32(self.meta_proj, prev_meta), keep_fp32=True)
            )

            decay_mod = torch.clamp(
                torch.nan_to_num(
                    _linear_fp32(self.decay_head, h_fused),
                    nan=0.0,
                    posinf=self.clamp_val,
                    neginf=-self.clamp_val,
                ),
                -self.clamp_val,
                self.clamp_val,
            )
            base_fast_rate = F.softplus(
                torch.clamp(self.fast_decay_rate_logit.float(), -self.clamp_val, self.clamp_val)
            )
            base_pkt_rate = F.softplus(
                torch.clamp(self.packet_decay_rate_logit.float(), -self.clamp_val, self.clamp_val)
            )
            eff_fast_rate = torch.clamp(base_fast_rate * (0.5 + torch.sigmoid(decay_mod[:, 0:1])), 1e-4, 4.0)
            eff_pkt_rate = torch.clamp(base_pkt_rate * (0.5 + torch.sigmoid(decay_mod[:, 1:2])), 1e-4, 4.0)

            fast_weight_decay = torch.clamp(
                torch.exp(-eff_fast_rate * log_dt),
                min=1e-4,
                max=1.0,
            )
            packet_decay = torch.clamp(
                torch.exp(-eff_pkt_rate * log_dt),
                min=1e-4,
                max=1.0,
            )

            # Light coupling keeps decay parameters differentiable even when delta_t == 0
            rate_hint = 0.01 * torch.tanh(eff_fast_rate + eff_pkt_rate)
            phase_raw = self.phase_norm(
                _linear_fp32(self.phase_out, h_fused) + rate_hint,
                keep_fp32=True,
            )
            phase_vector = torch.clamp(
                torch.nan_to_num(
                    torch.tanh(phase_raw),
                    nan=0.0,
                    posinf=1.0,
                    neginf=-1.0,
                ),
                -1.0,
                1.0,
            )

        return TemporalClockOutput(
            phase_vector=phase_vector.to(orig_dtype),
            fast_weight_decay=fast_weight_decay,
            packet_decay=packet_decay,
            delta_t_sec=dt_sec,
        )

    def apply_temporal_decay(
        self,
        fast_weights: Optional[list[Optional[torch.Tensor]]],
        packet: SynapticPacket,
        clock_out: TemporalClockOutput,
    ) -> tuple[Optional[list[Optional[torch.Tensor]]], SynapticPacket]:
        """Decay transient fast weights and SynapticPacket traces according to elapsed time."""
        batch_size = packet.batch_size
        device = packet.device
        pkt_dtype = packet.dtype

        with _autocast_disabled(device):
            gamma_fast = torch.clamp(
                torch.nan_to_num(clock_out.fast_weight_decay.float(), nan=1.0, posinf=1.0, neginf=1e-4),
                1e-4,
                1.0,
            ).view(batch_size, 1, 1, 1)
            gamma_pkt = torch.clamp(
                torch.nan_to_num(clock_out.packet_decay.float(), nan=1.0, posinf=1.0, neginf=1e-4),
                1e-4,
                1.0,
            )

            decayed_fast: Optional[list[Optional[torch.Tensor]]] = None
            if fast_weights is not None:
                decayed_fast = [
                    (w.float() * gamma_fast) if w is not None else None
                    for w in fast_weights
                ]

            phase_fp32 = torch.clamp(
                torch.nan_to_num(clock_out.phase_vector.float(), nan=0.0, posinf=1.0, neginf=-1.0),
                -1.0,
                1.0,
            )
            surprise = torch.clamp(gamma_pkt * packet.surprise.float(), 0.0, 1.0)
            dopamine = torch.clamp(gamma_pkt * packet.dopamine.float() + (1.0 - gamma_pkt) * 0.5, 0.0, 1.0)
            noradrenaline = torch.clamp(gamma_pkt * packet.noradrenaline.float(), 0.0, 1.0)
            uncertainty = torch.clamp(gamma_pkt * packet.uncertainty.float() + (1.0 - gamma_pkt) * 0.5, 0.0, 1.0)
            cognitive_load = torch.clamp(gamma_pkt * packet.cognitive_load.float(), 0.0, 1.0)

            meta_base = torch.clamp(
                torch.nan_to_num(packet.meta_state.float(), nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                -self.clamp_val,
                self.clamp_val,
            )
            meta_state = torch.clamp(
                gamma_pkt * meta_base + (1.0 - gamma_pkt) * (0.10 * phase_fp32),
                -self.clamp_val,
                self.clamp_val,
            )

        decayed_packet = SynapticPacket(
            surprise=surprise.to(pkt_dtype),
            dopamine=dopamine.to(pkt_dtype),
            noradrenaline=noradrenaline.to(pkt_dtype),
            uncertainty=uncertainty.to(pkt_dtype),
            cognitive_load=cognitive_load.to(pkt_dtype),
            meta_state=meta_state.to(pkt_dtype),
        )
        return decayed_fast, decayed_packet
