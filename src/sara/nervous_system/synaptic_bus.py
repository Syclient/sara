"""O(1)-memory Neuromodulator Bus and fixed-size SynapticPacket for Sara-Brain."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.core.config import SaraBrainConfig


ScalarSignal = Union[torch.Tensor, float, int]
StateTensorInput = Union[torch.Tensor, Sequence[Optional[torch.Tensor]]]


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so neuromodulatory math executes in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


class BusRMSNorm(nn.Module):
    """Float32 RMSNorm with built-in NaN/Inf sanitization for mixed-precision stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"BusRMSNorm dim must be positive, got {dim}")
        if eps <= 0.0:
            raise ValueError(f"BusRMSNorm eps must be positive, got {eps}")
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, keep_fp32: bool = False) -> torch.Tensor:
        orig_dtype = x.dtype
        with _autocast_disabled(x.device):
            x_fp32 = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            x_fp32 = torch.clamp(x_fp32, -1e4, 1e4)
            rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            out = (x_fp32 * rms) * self.weight.float()
            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
        return out if keep_fp32 else out.to(orig_dtype)


@dataclass
class SynapticPacket:
    """Fixed-size O(1) neuromodulatory state packet independent of sequence length.

    All tensor fields are strictly rank-2 with batch-first dimensions:
    five ``[B, 1]`` neuromodulatory gates and one ``[B, d_meta]`` context state.
    """

    surprise: torch.Tensor
    dopamine: torch.Tensor
    noradrenaline: torch.Tensor
    uncertainty: torch.Tensor
    cognitive_load: torch.Tensor
    meta_state: torch.Tensor

    def __post_init__(self) -> None:
        scalar_fields = (
            ("surprise", self.surprise),
            ("dopamine", self.dopamine),
            ("noradrenaline", self.noradrenaline),
            ("uncertainty", self.uncertainty),
            ("cognitive_load", self.cognitive_load),
        )
        if not isinstance(self.meta_state, torch.Tensor):
            raise TypeError(f"meta_state must be a torch.Tensor, got {type(self.meta_state).__name__}")
        if self.meta_state.dim() != 2:
            raise ValueError(
                f"meta_state must be 2D [B, d_meta], got shape {tuple(self.meta_state.shape)}"
            )
        batch_size, d_meta = self.meta_state.shape
        if batch_size < 1 or d_meta < 1:
            raise ValueError(
                f"meta_state must have positive dimensions [B, d_meta], got {(batch_size, d_meta)}"
            )
        ref_device = self.meta_state.device

        for name, tensor in scalar_fields:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
            if tensor.dim() != 2 or tensor.size(0) != batch_size or tensor.size(1) != 1:
                raise ValueError(
                    f"{name} must have shape [{batch_size}, 1], got {tuple(tensor.shape)}"
                )
            if tensor.device != ref_device:
                raise ValueError(
                    f"{name} device {tensor.device} does not match meta_state device {ref_device}"
                )

    @property
    def batch_size(self) -> int:
        return int(self.meta_state.size(0))

    @property
    def d_meta(self) -> int:
        return int(self.meta_state.size(1))

    @property
    def device(self) -> torch.device:
        return self.meta_state.device

    @property
    def dtype(self) -> torch.dtype:
        return self.meta_state.dtype

    def nbytes(self) -> int:
        """Return total memory footprint in bytes across all fixed-size packet tensors."""
        return (
            self.surprise.numel() * self.surprise.element_size()
            + self.dopamine.numel() * self.dopamine.element_size()
            + self.noradrenaline.numel() * self.noradrenaline.element_size()
            + self.uncertainty.numel() * self.uncertainty.element_size()
            + self.cognitive_load.numel() * self.cognitive_load.element_size()
            + self.meta_state.numel() * self.meta_state.element_size()
        )

    def as_gate_vector(self) -> torch.Tensor:
        """Concatenate the 5 scalar neuromodulator gates into a ``[B, 5]`` tensor."""
        return torch.cat(
            [
                self.surprise,
                self.dopamine,
                self.noradrenaline,
                self.uncertainty,
                self.cognitive_load,
            ],
            dim=-1,
        )

    def detach(self) -> SynapticPacket:
        """Return a new packet detached from the autograd graph."""
        return SynapticPacket(
            surprise=self.surprise.detach(),
            dopamine=self.dopamine.detach(),
            noradrenaline=self.noradrenaline.detach(),
            uncertainty=self.uncertainty.detach(),
            cognitive_load=self.cognitive_load.detach(),
            meta_state=self.meta_state.detach(),
        )

    def clone(self) -> SynapticPacket:
        """Return a deep tensor clone of this packet."""
        return SynapticPacket(
            surprise=self.surprise.clone(),
            dopamine=self.dopamine.clone(),
            noradrenaline=self.noradrenaline.clone(),
            uncertainty=self.uncertainty.clone(),
            cognitive_load=self.cognitive_load.clone(),
            meta_state=self.meta_state.clone(),
        )

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> SynapticPacket:
        """Move and/or cast all packet tensors to the target device and dtype."""
        return SynapticPacket(
            surprise=self.surprise.to(device=device, dtype=dtype),
            dopamine=self.dopamine.to(device=device, dtype=dtype),
            noradrenaline=self.noradrenaline.to(device=device, dtype=dtype),
            uncertainty=self.uncertainty.to(device=device, dtype=dtype),
            cognitive_load=self.cognitive_load.to(device=device, dtype=dtype),
            meta_state=self.meta_state.to(device=device, dtype=dtype),
        )

    def is_finite(self) -> bool:
        """Return True iff every element in every tensor of the packet is finite."""
        return bool(
            torch.isfinite(self.surprise).all().item()
            and torch.isfinite(self.dopamine).all().item()
            and torch.isfinite(self.noradrenaline).all().item()
            and torch.isfinite(self.uncertainty).all().item()
            and torch.isfinite(self.cognitive_load).all().item()
            and torch.isfinite(self.meta_state).all().item()
        )


class NeuromodulatorBus(nn.Module):
    """Lightweight (< 50K params) O(1)-memory neuromodulatory bus aligned to SaraBrainConfig."""

    MAX_PARAM_BUDGET: int = 50_000

    def __init__(
        self,
        config: Optional[Union[SaraBrainConfig, int]] = None,
        *,
        d_model: Optional[int] = None,
        d_meta: int = 32,
        hidden_dim: int = 64,
        align_rank: Optional[int] = None,
        rms_norm_eps: Optional[float] = None,
        verifier_threshold: Optional[float] = None,
        ema_decay: float = 0.25,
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
        resolved_max_think_steps = int(getattr(ref_cfg, "max_think_steps", 8))

        if resolved_d_model <= 0:
            raise ValueError(f"d_model must be positive, got {resolved_d_model}")
        if d_meta <= 0:
            raise ValueError(f"d_meta must be positive, got {d_meta}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if resolved_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {resolved_eps}")
        if not (0.0 < resolved_threshold < 1.0):
            raise ValueError(f"verifier_threshold must be in (0, 1), got {resolved_threshold}")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.d_model = resolved_d_model
        self.d_meta = d_meta
        self.hidden_dim = hidden_dim
        self.eps = resolved_eps
        self.verifier_threshold = resolved_threshold
        self.max_think_steps = resolved_max_think_steps
        self.clamp_val = float(clamp_val)

        chem_in_dim = d_meta + 9
        chem_params = (
            chem_in_dim
            + (chem_in_dim * hidden_dim + hidden_dim)
            + hidden_dim
            + (hidden_dim * (d_meta + 5) + (d_meta + 5))
            + (hidden_dim * d_meta + d_meta)
            + d_meta
            + 5
            + 5
        )
        fixed_align_params = self.d_model + d_meta
        per_rank_params = 2 * self.d_model + 2 * d_meta + 1
        max_feasible_rank = (self.MAX_PARAM_BUDGET - 1 - chem_params - fixed_align_params) // per_rank_params

        if align_rank is None:
            if max_feasible_rank < 1:
                raise ValueError(
                    f"Cannot fit NeuromodulatorBus within {self.MAX_PARAM_BUDGET} parameters "
                    f"for d_model={self.d_model}, d_meta={d_meta}, hidden_dim={hidden_dim}"
                )
            resolved_rank = min(16, max_feasible_rank)
        else:
            if align_rank <= 0:
                raise ValueError(f"align_rank must be positive, got {align_rank}")
            resolved_rank = align_rank

        self.align_rank = resolved_rank

        # Bidirectional low-rank alignment with core d_model hidden states (O(1) per packet)
        self.hidden_norm = BusRMSNorm(self.d_model, eps=self.eps)
        self.hidden_down = nn.Linear(self.d_model, self.align_rank, bias=False)
        self.hidden_to_meta = nn.Linear(self.align_rank, self.d_meta, bias=True)
        self.meta_to_align = nn.Linear(self.d_meta, self.align_rank, bias=True)
        self.align_up = nn.Linear(self.align_rank, self.d_model, bias=False)

        # Compact neuromodulatory chemistry core
        self.input_norm = BusRMSNorm(chem_in_dim, eps=self.eps)
        self.chem_fc1 = nn.Linear(chem_in_dim, self.hidden_dim, bias=True)
        self.chem_norm = BusRMSNorm(self.hidden_dim, eps=self.eps)
        self.chem_fc2 = nn.Linear(self.hidden_dim, self.d_meta + 5, bias=True)
        self.meta_gate = nn.Linear(self.hidden_dim, self.d_meta, bias=True)
        self.meta_norm = BusRMSNorm(self.d_meta, eps=self.eps)

        clamped_decay = min(max(ema_decay, 1e-3), 1.0 - 1e-3)
        init_decay_logit = math.log(clamped_decay / (1.0 - clamped_decay))
        self.chem_decay_logit = nn.Parameter(torch.full((5,), init_decay_logit, dtype=torch.float32))
        self.chem_gain = nn.Parameter(torch.full((5,), 0.25, dtype=torch.float32))

        self._init_parameters()

        total_params = self.count_parameters(trainable_only=False)
        if total_params >= self.MAX_PARAM_BUDGET:
            raise ValueError(
                f"NeuromodulatorBus parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
            )

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.align_up.weight, mean=0.0, std=0.01)

    @classmethod
    def from_sara_config(cls, config: SaraBrainConfig, **kwargs: Any) -> NeuromodulatorBus:
        """Construct a NeuromodulatorBus aligned to a SaraBrainConfig instance."""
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

    def init_packet(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> SynapticPacket:
        """Create a neutral initial SynapticPacket of fixed [B, 1] and [B, d_meta] tensors."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        target_device = self.chem_gain.device if device is None else torch.device(device)
        target_dtype = self.chem_gain.dtype if dtype is None else dtype

        return SynapticPacket(
            surprise=torch.zeros(batch_size, 1, device=target_device, dtype=target_dtype),
            dopamine=torch.full((batch_size, 1), 0.5, device=target_device, dtype=target_dtype),
            noradrenaline=torch.zeros(batch_size, 1, device=target_device, dtype=target_dtype),
            uncertainty=torch.full((batch_size, 1), 0.5, device=target_device, dtype=target_dtype),
            cognitive_load=torch.zeros(batch_size, 1, device=target_device, dtype=target_dtype),
            meta_state=torch.zeros(batch_size, self.d_meta, device=target_device, dtype=target_dtype),
        )

    def _reduce_scalar_signal(
        self,
        signal: ScalarSignal,
        batch_size: int,
        device: torch.device,
        *,
        nan_fill: float,
        min_val: float,
        max_val: float,
    ) -> torch.Tensor:
        """Sanitize, clamp, and O(1)-reduce a scalar or sequence signal to float32 [B, 1]."""
        if isinstance(signal, torch.Tensor):
            t = signal.to(device=device, dtype=torch.float32)
        elif isinstance(signal, (int, float)) and not isinstance(signal, bool):
            t = torch.full((batch_size, 1), float(signal), device=device, dtype=torch.float32)
        else:
            raise TypeError(f"Expected Tensor, int, or float signal, got {type(signal).__name__}")

        t = torch.nan_to_num(t, nan=nan_fill, posinf=max_val, neginf=min_val)
        t = torch.clamp(t, min_val, max_val)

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

    def reduce_verifier_output(
        self,
        verifier_output: ScalarSignal,
        batch_size: Optional[int] = None,
        *,
        is_logits: bool = True,
    ) -> torch.Tensor:
        """Convert InternalVerifierHead logits or probabilities into bounded [B, 1] scores."""
        if isinstance(verifier_output, torch.Tensor):
            inferred_batch = int(verifier_output.size(0)) if verifier_output.dim() >= 1 else 1
            resolved_batch = inferred_batch if batch_size is None else batch_size
            device = verifier_output.device
        else:
            if batch_size is None:
                raise ValueError("batch_size must be provided when verifier_output is a Python scalar")
            resolved_batch = batch_size
            device = self.chem_gain.device

        with _autocast_disabled(device):
            if is_logits:
                logits = self._reduce_scalar_signal(
                    verifier_output,
                    batch_size=resolved_batch,
                    device=device,
                    nan_fill=0.0,
                    min_val=-self.clamp_val,
                    max_val=self.clamp_val,
                )
                return torch.sigmoid(logits)
            return self._reduce_scalar_signal(
                verifier_output,
                batch_size=resolved_batch,
                device=device,
                nan_fill=0.5,
                min_val=0.0,
                max_val=1.0,
            )

    def compute_state_saturation(
        self,
        hippocampal_states: StateTensorInput,
        fast_weights: Optional[StateTensorInput] = None,
    ) -> torch.Tensor:
        """Compute bounded [0, 1) O(1) memory saturation [B, 1] from recurrent state tensors."""
        tensors: list[torch.Tensor] = []
        for group in (hippocampal_states, fast_weights):
            if group is None:
                continue
            if isinstance(group, torch.Tensor):
                tensors.append(group)
            else:
                for item in group:
                    if item is not None:
                        tensors.append(item)

        if not tensors:
            raise ValueError("At least one non-None state tensor is required to compute saturation")

        batch_size = int(tensors[0].size(0))
        device = tensors[0].device
        with _autocast_disabled(device):
            rms_terms: list[torch.Tensor] = []
            for state in tensors:
                if state.dim() < 2 or state.size(0) != batch_size:
                    raise ValueError(
                        f"All state tensors must have batch dimension {batch_size} and rank >= 2, "
                        f"got {tuple(state.shape)}"
                    )
                s_fp32 = torch.nan_to_num(
                    state.to(device=device, dtype=torch.float32),
                    nan=0.0,
                    posinf=1e4,
                    neginf=-1e4,
                )
                s_fp32 = torch.clamp(s_fp32, -1e4, 1e4)
                mean_sq = s_fp32.flatten(start_dim=1).pow(2).mean(dim=1, keepdim=True)
                rms = torch.sqrt(mean_sq + self.eps)
                rms_terms.append(rms)

            mean_rms = torch.stack(rms_terms, dim=0).mean(dim=0)
            saturation = mean_rms / (1.0 + mean_rms)
            return torch.clamp(torch.nan_to_num(saturation, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    def encode_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project core hidden states [B, d_model] or [B, T, d_model] into bounded [B, d_meta]."""
        if hidden.dim() not in (2, 3):
            raise ValueError(f"hidden must be 2D or 3D, got shape {tuple(hidden.shape)}")
        if hidden.size(-1) != self.d_model:
            raise ValueError(f"Expected hidden last dim {self.d_model}, got {hidden.size(-1)}")

        with _autocast_disabled(hidden.device):
            h_fp32 = torch.nan_to_num(hidden.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            h_fp32 = torch.clamp(h_fp32, -1e4, 1e4)
            if h_fp32.dim() == 3:
                h_fp32 = h_fp32.mean(dim=1)
            h_normed = self.hidden_norm(h_fp32, keep_fp32=True)
            low_rank = F.silu(_linear_fp32(self.hidden_down, h_normed))
            meta_proj = _linear_fp32(self.hidden_to_meta, low_rank)
            meta_proj = torch.clamp(torch.nan_to_num(meta_proj, nan=0.0), -self.clamp_val, self.clamp_val)
            return torch.tanh(meta_proj)

    def modulate_hidden(self, hidden: torch.Tensor, packet: SynapticPacket) -> torch.Tensor:
        """Apply bounded O(1) neuromodulatory bias from SynapticPacket to [B, (T,) d_model] states."""
        if hidden.dim() not in (2, 3):
            raise ValueError(f"hidden must be 2D or 3D, got shape {tuple(hidden.shape)}")
        if hidden.size(0) != packet.batch_size:
            raise ValueError(
                f"Batch size mismatch: hidden has {hidden.size(0)}, packet has {packet.batch_size}"
            )
        if hidden.size(-1) != self.d_model:
            raise ValueError(f"Expected hidden last dim {self.d_model}, got {hidden.size(-1)}")

        orig_dtype = hidden.dtype
        with _autocast_disabled(hidden.device):
            meta_fp32 = torch.clamp(
                torch.nan_to_num(packet.meta_state.float(), nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                -self.clamp_val,
                self.clamp_val,
            )
            dopa = torch.clamp(torch.nan_to_num(packet.dopamine.float(), nan=0.5), 0.0, 1.0)
            nora = torch.clamp(torch.nan_to_num(packet.noradrenaline.float(), nan=0.0), 0.0, 1.0)
            gate_scale = torch.clamp(dopa - 0.5 * nora, -1.0, 1.0)

            aligned = F.silu(_linear_fp32(self.meta_to_align, meta_fp32))
            delta = gate_scale * _linear_fp32(self.align_up, aligned)
            delta = torch.clamp(
                torch.nan_to_num(delta, nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                -self.clamp_val,
                self.clamp_val,
            )
            if hidden.dim() == 3:
                delta = delta.unsqueeze(1)

            h_fp32 = torch.nan_to_num(hidden.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            out = h_fp32 + delta
        return out.to(orig_dtype)

    def compute_plasticity_scales(self, packet: SynapticPacket) -> dict[str, torch.Tensor]:
        """Derive fixed [B, 1] plasticity scalars for fast weights and memory sealing."""
        target_dtype = packet.dtype
        with _autocast_disabled(packet.device):
            dopa = torch.clamp(torch.nan_to_num(packet.dopamine.float(), nan=0.5), 0.0, 1.0)
            nora = torch.clamp(torch.nan_to_num(packet.noradrenaline.float(), nan=0.0), 0.0, 1.0)
            unc = torch.clamp(torch.nan_to_num(packet.uncertainty.float(), nan=0.5), 0.0, 1.0)
            load = torch.clamp(torch.nan_to_num(packet.cognitive_load.float(), nan=0.0), 0.0, 1.0)
            exploration = torch.clamp(1.0 + nora * unc, 1.0, 2.0)

        return {
            "consolidation_gate": dopa.to(target_dtype),
            "fast_weight_loosening": nora.to(target_dtype),
            "exploration_scale": exploration.to(target_dtype),
            "think_budget_pressure": load.to(target_dtype),
        }

    def update_chemistry(
        self,
        packet: SynapticPacket,
        verifier_score: ScalarSignal,
        state_saturation: ScalarSignal,
        *,
        surprise: Optional[ScalarSignal] = None,
        cognitive_load: Optional[ScalarSignal] = None,
        hidden_state: Optional[torch.Tensor] = None,
        verifier_is_logits: bool = False,
    ) -> SynapticPacket:
        """Deterministically update neuromodulators from verifier score and state saturation."""
        if not isinstance(packet, SynapticPacket):
            raise TypeError(f"packet must be a SynapticPacket, got {type(packet).__name__}")

        batch_size = packet.batch_size
        device = packet.device
        target_dtype = packet.dtype

        if device != self.chem_gain.device:
            raise ValueError(
                f"Device mismatch: packet is on {device}, NeuromodulatorBus is on {self.chem_gain.device}"
            )

        with _autocast_disabled(device):
            prev_gates = torch.clamp(
                torch.nan_to_num(
                    packet.as_gate_vector().float(),
                    nan=0.5,
                    posinf=1.0,
                    neginf=0.0,
                ),
                0.0,
                1.0,
            )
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

            v_clean = self.reduce_verifier_output(
                verifier_score,
                batch_size=batch_size,
                is_logits=verifier_is_logits,
            )
            sat_clean = self._reduce_scalar_signal(
                state_saturation,
                batch_size=batch_size,
                device=device,
                nan_fill=0.0,
                min_val=0.0,
                max_val=1.0,
            )

            error_signal = 1.0 - v_clean
            if surprise is not None:
                ext_surprise = self._reduce_scalar_signal(
                    surprise,
                    batch_size=batch_size,
                    device=device,
                    nan_fill=0.5,
                    min_val=0.0,
                    max_val=1.0,
                )
                surprise_drive = torch.clamp(0.5 * error_signal + 0.5 * ext_surprise, 0.0, 1.0)
            else:
                surprise_drive = error_signal

            dopamine_drive = torch.clamp(v_clean * (1.0 - 0.35 * sat_clean), 0.0, 1.0)
            noradrenaline_drive = torch.clamp(0.70 * surprise_drive + 0.30 * sat_clean, 0.0, 1.0)

            aleatoric_u = 4.0 * v_clean * (1.0 - v_clean)
            epistemic_u = 0.5 * error_signal + 0.5 * sat_clean
            uncertainty_drive = torch.clamp(0.55 * aleatoric_u + 0.45 * epistemic_u, 0.0, 1.0)

            if cognitive_load is not None:
                load_drive = self._reduce_scalar_signal(
                    cognitive_load,
                    batch_size=batch_size,
                    device=device,
                    nan_fill=0.0,
                    min_val=0.0,
                    max_val=1.0,
                )
            else:
                load_drive = torch.clamp(
                    0.50 * uncertainty_drive + 0.30 * noradrenaline_drive + 0.20 * sat_clean,
                    0.0,
                    1.0,
                )

            feat = torch.cat(
                [
                    prev_meta,
                    prev_gates,
                    v_clean,
                    v_clean - self.verifier_threshold,
                    sat_clean,
                    surprise_drive,
                ],
                dim=-1,
            )
            feat = self.input_norm(feat, keep_fp32=True)
            h_chem = F.silu(self.chem_norm(_linear_fp32(self.chem_fc1, feat), keep_fp32=True))
            chem_out = _linear_fp32(self.chem_fc2, h_chem)
            raw_meta_cand = chem_out[:, : self.d_meta]
            raw_gate_delta = chem_out[:, self.d_meta :]

            drives = torch.cat(
                [
                    surprise_drive,
                    dopamine_drive,
                    noradrenaline_drive,
                    uncertainty_drive,
                    load_drive,
                ],
                dim=-1,
            )
            drive_logit = torch.logit(torch.clamp(drives, 1e-4, 1.0 - 1e-4))
            gain = 0.35 * torch.tanh(torch.clamp(self.chem_gain.float(), -self.clamp_val, self.clamp_val))
            mod_logit = torch.clamp(
                drive_logit + gain * torch.tanh(torch.clamp(raw_gate_delta, -self.clamp_val, self.clamp_val)),
                -self.clamp_val,
                self.clamp_val,
            )
            instant_gates = torch.sigmoid(mod_logit)
            decay = torch.sigmoid(
                torch.clamp(self.chem_decay_logit.float(), -self.clamp_val, self.clamp_val)
            )
            new_gates = torch.clamp(decay * prev_gates + (1.0 - decay) * instant_gates, 0.0, 1.0)
            new_gates = torch.nan_to_num(new_gates, nan=0.5, posinf=1.0, neginf=0.0)

            z_meta = torch.sigmoid(
                torch.clamp(_linear_fp32(self.meta_gate, h_chem), -self.clamp_val, self.clamp_val)
            )
            cand_meta = torch.tanh(torch.clamp(raw_meta_cand, -self.clamp_val, self.clamp_val))
            if hidden_state is not None:
                cand_meta = torch.tanh(cand_meta + self.encode_hidden(hidden_state))
            new_meta = self.meta_norm((1.0 - z_meta) * prev_meta + z_meta * cand_meta, keep_fp32=True)
            new_meta = torch.clamp(
                torch.nan_to_num(new_meta, nan=0.0, posinf=self.clamp_val, neginf=-self.clamp_val),
                -self.clamp_val,
                self.clamp_val,
            )

        out_gates = new_gates.to(target_dtype)
        out_meta = new_meta.to(target_dtype)
        return SynapticPacket(
            surprise=out_gates[:, 0:1],
            dopamine=out_gates[:, 1:2],
            noradrenaline=out_gates[:, 2:3],
            uncertainty=out_gates[:, 3:4],
            cognitive_load=out_gates[:, 4:5],
            meta_state=out_meta,
        )

    def forward(
        self,
        packet: SynapticPacket,
        verifier_score: ScalarSignal,
        state_saturation: ScalarSignal,
        *,
        surprise: Optional[ScalarSignal] = None,
        cognitive_load: Optional[ScalarSignal] = None,
        hidden_state: Optional[torch.Tensor] = None,
        verifier_is_logits: bool = False,
    ) -> SynapticPacket:
        """Update the SynapticPacket chemistry state (alias for update_chemistry)."""
        return self.update_chemistry(
            packet=packet,
            verifier_score=verifier_score,
            state_saturation=state_saturation,
            surprise=surprise,
            cognitive_load=cognitive_load,
            hidden_state=hidden_state,
            verifier_is_logits=verifier_is_logits,
        )
