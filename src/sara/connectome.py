"""Unified O(1)-memory SaraConnectome orchestrating core, nervous_system, and lobes."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.lobes import (
    BasalGangliaLobe,
    BasalGangliaOutput,
    CognitiveAction,
    CuriosityOutput,
    IntrinsicCuriosityLobe,
    MetacognitiveLobe,
    PredictiveCortexLobe,
    SleepConsolidatorLobe,
    SleepCycleReport,
)
from sara.nervous_system import (
    AmygdalaHomeostaticShield,
    BusRMSNorm,
    CircadianTemporalClock,
    NeuromodulatorBus,
    ShieldOutput,
    SynapticPacket,
    TemporalClockOutput,
)
from sara.core import (
    HippocampalSelectiveCore,
    SaraBrainConfig,
    SaraBrainForCausalLM,
    SynapticFastWeights,
)


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Disable AMP autocast on CPU/CUDA so synaptic connectome math runs in float32."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _linear_fp32(layer: nn.Linear, x_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an nn.Linear layer in float32 regardless of parameter dtype."""
    bias = layer.bias.float() if layer.bias is not None else None
    return F.linear(x_fp32, layer.weight.float(), bias)


@dataclass
class ConnectomeState:
    """Fixed-size O(1) global state carried across chunks, tokens, and training steps."""

    past_states: dict[str, Any]
    packet: SynapticPacket
    expected_state: torch.Tensor
    last_thinking_budget: int = 1
    step_count: int = 0

    def state_nbytes(self) -> int:
        """Return total byte footprint of past_states, SynapticPacket, and expected_state."""
        hippo_bytes = sum(
            t.numel() * t.element_size()
            for t in (self.past_states.get("hippocampal_states") or [])
            if t is not None
        )
        fast_bytes = sum(
            t.numel() * t.element_size()
            for t in (self.past_states.get("fast_weights") or [])
            if t is not None
        )
        exp_bytes = self.expected_state.numel() * self.expected_state.element_size()
        return hippo_bytes + fast_bytes + self.packet.nbytes() + exp_bytes

    def detach(self) -> ConnectomeState:
        """Return a new ConnectomeState with all tensors detached from autograd."""
        hippo = [
            t.detach() if t is not None else None
            for t in (self.past_states.get("hippocampal_states") or [])
        ]
        fast_raw = self.past_states.get("fast_weights")
        fast = (
            [t.detach() if t is not None else None for t in fast_raw]
            if fast_raw is not None
            else None
        )
        detached_past = {
            "hippocampal_states": hippo,
            "fast_weights": fast,
            "seq_len_seen": int(self.past_states.get("seq_len_seen", 0)),
        }
        return ConnectomeState(
            past_states=detached_past,
            packet=self.packet.detach(),
            expected_state=self.expected_state.detach(),
            last_thinking_budget=self.last_thinking_budget,
            step_count=self.step_count,
        )

    def is_finite(self) -> bool:
        """Return True iff every tensor in past_states, packet, and expected_state is finite."""
        if not self.packet.is_finite():
            return False
        if not torch.isfinite(self.expected_state).all().item():
            return False
        for group_key in ("hippocampal_states", "fast_weights"):
            group = self.past_states.get(group_key) or []
            for t in group:
                if t is not None and not torch.isfinite(t).all().item():
                    return False
        return True


@dataclass
class ConnectomeOutput:
    """Unified output container returned by SaraConnectome.forward_step and forward."""

    logits: Optional[torch.Tensor]
    hidden_states: torch.Tensor
    state: ConnectomeState
    predictive_loss: torch.Tensor
    aux_metrics: dict[str, float]
    loss: Optional[torch.Tensor] = None
    lm_loss: Optional[torch.Tensor] = None
    ce_loss: Optional[torch.Tensor] = None
    action_probs: Optional[torch.Tensor] = None
    selected_action: Optional[torch.Tensor] = None
    emergency_brake: Optional[torch.Tensor] = None
    intrinsic_reward: Optional[torch.Tensor] = None
    curiosity_prompt_embeds: Optional[torch.Tensor] = None


class SaraConnectome(nn.Module):
    """Unified synaptic brain graph coupling Sara core, nervous system, and all cognitive lobes."""

    MAX_PARAM_BUDGET: int = 355_000_000
    MAX_NEW_CIRCUITS_BUDGET: int = 1_200_000

    def __init__(
        self,
        core: Optional[SaraBrainForCausalLM] = None,
        *,
        config: Optional[SaraBrainConfig] = None,
        d_meta: int = 32,
        max_replay_slots: int = 64,
        dopamine_seal_threshold: float = 0.65,
        surprise_push_threshold: float = 0.45,
        clamp_val: float = 10.0,
    ) -> None:
        super().__init__()

        if core is None:
            resolved_cfg = config if config is not None else SaraBrainConfig()
            core = SaraBrainForCausalLM(resolved_cfg)
        self.core: SaraBrainForCausalLM = core
        self.config: SaraBrainConfig = core.config

        if not (0.0 <= dopamine_seal_threshold <= 1.0):
            raise ValueError(
                f"dopamine_seal_threshold must be in [0, 1], got {dopamine_seal_threshold}"
            )
        if not (0.0 <= surprise_push_threshold <= 1.0):
            raise ValueError(
                f"surprise_push_threshold must be in [0, 1], got {surprise_push_threshold}"
            )
        if clamp_val <= 0.0:
            raise ValueError(f"clamp_val must be positive, got {clamp_val}")

        self.dopamine_seal_threshold = float(dopamine_seal_threshold)
        self.surprise_push_threshold = float(surprise_push_threshold)
        self.clamp_val = float(clamp_val)

        # Attach O(1) nervous system and cognitive lobes aligned to self.config
        self.neuromodulator_bus = NeuromodulatorBus.from_sara_config(
            self.config,
            d_meta=d_meta,
        )
        self.predictive_cortex = PredictiveCortexLobe.from_sara_config(
            self.config,
            bus=self.neuromodulator_bus,
        )
        self.metacognitive_lobe = MetacognitiveLobe.from_sara_config(
            self.config,
            bus=self.neuromodulator_bus,
        )
        self.sleep_consolidator = SleepConsolidatorLobe.from_sara_config(
            self.config,
            max_slots=max_replay_slots,
        )

        # Attach 4 complementary O(1) nervous_system and cognitive lobe circuits
        self.temporal_clock = CircadianTemporalClock.from_sara_config(
            self.config,
            bus=self.neuromodulator_bus,
        )
        self.amygdala_shield = AmygdalaHomeostaticShield.from_sara_config(
            self.config,
            bus=self.neuromodulator_bus,
        )
        self.basal_ganglia = BasalGangliaLobe.from_sara_config(
            self.config,
            bus=self.neuromodulator_bus,
        )
        self.curiosity_engine = IntrinsicCuriosityLobe.from_sara_config(
            self.config,
            bus=self.neuromodulator_bus,
        )

        # Compact synaptic interface gates
        self.plasticity_gate_proj = nn.Linear(4, 2, bias=True)
        self.seal_norm = BusRMSNorm(self.config.d_model, eps=self.config.rms_norm_eps)
        self._init_interface_gates()
        self._compiled_runner: Optional[CompiledStepRunner] = None

        new_circuits_params = (
            self.temporal_clock.count_parameters(trainable_only=False)
            + self.amygdala_shield.count_parameters(trainable_only=False)
            + self.basal_ganglia.count_parameters(trainable_only=False)
            + self.curiosity_engine.count_parameters(trainable_only=False)
        )
        assert new_circuits_params < self.MAX_NEW_CIRCUITS_BUDGET, (
            f"Complementary circuits budget exceeded: {new_circuits_params:,} >= {self.MAX_NEW_CIRCUITS_BUDGET:,}"
        )

        total_params = self.count_unique_parameters(trainable_only=False)
        assert total_params < self.MAX_PARAM_BUDGET, (
            f"SaraConnectome parameter budget exceeded: {total_params:,} >= {self.MAX_PARAM_BUDGET:,}"
        )

    @property
    def gradient_checkpointing(self) -> bool:
        """Whether layer-level gradient checkpointing is active on the core model."""
        return bool(self.core.gradient_checkpointing)

    def gradient_checkpointing_enable(self) -> None:
        """Enable layer-level gradient checkpointing on the underlying Sara core."""
        self.core.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self) -> None:
        """Disable layer-level gradient checkpointing on the underlying Sara core."""
        self.core.gradient_checkpointing_disable()

    def _init_interface_gates(self) -> None:
        nn.init.normal_(self.plasticity_gate_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.plasticity_gate_proj.bias)

    def count_unique_parameters(self, trainable_only: bool = True) -> int:
        """Count unique parameters deduplicated by storage pointer across core + lobes."""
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

    def total_state_nbytes(self, state: ConnectomeState) -> int:
        """Return total O(1) memory footprint of ConnectomeState plus sleep replay buffer."""
        return state.state_nbytes() + self.sleep_consolidator.buffer_nbytes()

    def init_brain_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> ConnectomeState:
        """Allocate initial fixed-size O(1) ConnectomeState."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        target_device = (
            self.core.embed_tokens.weight.device
            if device is None
            else torch.device(device)
        )
        target_dtype = (
            self.core.embed_tokens.weight.dtype
            if dtype is None
            else dtype
        )
        return ConnectomeState(
            past_states=self.core.init_past_states(batch_size=batch_size, device=target_device),
            packet=self.neuromodulator_bus.init_packet(
                batch_size=batch_size,
                device=target_device,
                dtype=target_dtype,
            ),
            expected_state=self.predictive_cortex.init_expected_state(
                batch_size=batch_size,
                device=target_device,
                dtype=target_dtype,
            ),
            last_thinking_budget=1,
            step_count=0,
        )

    @staticmethod
    def _compact_state_list(
        states: Optional[list[Optional[torch.Tensor]]],
    ) -> Optional[list[Optional[torch.Tensor]]]:
        """Materialize views that pin oversized micro-chunk scan storages into compact O(1) tensors."""
        if states is None:
            return None
        compacted: list[Optional[torch.Tensor]] = []
        for t in states:
            if t is None:
                compacted.append(None)
            elif t.untyped_storage().nbytes() > t.numel() * t.element_size():
                compacted.append(t.contiguous().clone())
            else:
                compacted.append(t)
        return compacted

    @staticmethod
    def _sanitize_state_list(
        states: Optional[list[Optional[torch.Tensor]]],
        device: torch.device,
    ) -> Optional[list[Optional[torch.Tensor]]]:
        """Sanitize recurrent float32 states against NaN/Inf without mutating input lists."""
        if states is None:
            return None
        cleaned: list[Optional[torch.Tensor]] = []
        for t in states:
            if t is None:
                cleaned.append(None)
            else:
                s = torch.nan_to_num(
                    t.to(device=device, dtype=torch.float32),
                    nan=0.0,
                    posinf=1e4,
                    neginf=-1e4,
                )
                cleaned.append(torch.clamp(s, -1e4, 1e4))
        return cleaned

    def forward_step(
        self,
        input_ids: Optional[torch.Tensor] = None,
        state: Optional[ConnectomeState] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        enable_rollback: bool = True,
        verifier_threshold: Optional[float] = None,
        aux_pred_weight: float = 0.1,
        allow_replay_push: bool = True,
        delta_t: Optional[Union[torch.Tensor, float, int]] = None,
        external_reward: Optional[Union[torch.Tensor, float, int]] = None,
    ) -> ConnectomeOutput:
        """Execute a complete temporal-shielded-predictive-core-action-curiosity O(1) step."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")

        core_dtype = self.core.embed_tokens.weight.dtype
        core_device = self.core.embed_tokens.weight.device

        if inputs_embeds is not None:
            if inputs_embeds.dim() != 3:
                raise ValueError(
                    f"inputs_embeds must be 3D [B, T, d_model], got {tuple(inputs_embeds.shape)}"
                )
            batch_size = int(inputs_embeds.size(0))
            device = inputs_embeds.device
            raw_signal_unclamped = inputs_embeds
            with _autocast_disabled(device):
                raw_embeds = torch.clamp(
                    torch.nan_to_num(
                        inputs_embeds.float(), nan=0.0, posinf=1e4, neginf=-1e4
                    ),
                    -1e4,
                    1e4,
                ).to(core_dtype)
        else:
            if input_ids.dim() != 2:
                raise ValueError(
                    f"input_ids must be 2D [B, T], got {tuple(input_ids.shape)}"
                )
            batch_size = int(input_ids.size(0))
            device = input_ids.device
            raw_embeds = self.core.embed_tokens(input_ids)
            raw_signal_unclamped = raw_embeds

        if device != core_device:
            raise ValueError(
                f"Device mismatch: inputs on {device}, SaraConnectome on {core_device}"
            )

        if state is None:
            state = self.init_brain_state(batch_size=batch_size, device=device, dtype=core_dtype)

        # 0. CircadianTemporalClock: apply biological trace decay for elapsed delta_t
        clock_out = self.temporal_clock(delta_t, packet=state.packet)
        clean_hippo_raw = self._sanitize_state_list(
            state.past_states.get("hippocampal_states"),
            device=device,
        )
        clean_fast_raw = self._sanitize_state_list(
            state.past_states.get("fast_weights"),
            device=device,
        )
        decayed_fast, pkt_after_clock = self.temporal_clock.apply_temporal_decay(
            clean_fast_raw,
            state.packet,
            clock_out,
        )
        work_past: dict[str, Any] = {
            "hippocampal_states": clean_hippo_raw,
            "fast_weights": decayed_fast,
            "seq_len_seen": int(state.past_states.get("seq_len_seen", 0)),
        }

        # 0.5 AmygdalaHomeostaticShield: inspect raw activations/states/dopamine loops BEFORE forward
        shield_out = self.amygdala_shield(
            raw_embeds,
            past_states={
                "hippocampal_states": state.past_states.get("hippocampal_states"),
                "fast_weights": state.past_states.get("fast_weights"),
            },
            packet=pkt_after_clock,
            raw_signal=raw_signal_unclamped,
        )
        work_expected = state.expected_state
        if bool((shield_out.needs_homeostatic_reset >= 0.5).any().item()):
            safe_past, pkt_after_clock, work_expected = self.amygdala_shield.apply_homeostatic_reset(
                work_past,
                pkt_after_clock,
                state.expected_state,
                shield_out,
            )
            clean_hippo = safe_past.get("hippocampal_states")
            clean_fast = safe_past.get("fast_weights")
        else:
            clean_hippo = clean_hippo_raw
            clean_fast = decayed_fast

        clean_past: dict[str, Any] = {
            "hippocampal_states": clean_hippo,
            "fast_weights": clean_fast,
            "seq_len_seen": work_past["seq_len_seen"],
        }

        # 1. Predictive Coding Lobe: compute surprise, next_expected_state, and predictive_loss
        pred_out = self.predictive_cortex(
            raw_embeds,
            work_expected,
            packet=pkt_after_clock,
        )
        pkt_after_pred = pred_out.packet if pred_out.packet is not None else pkt_after_clock

        scales = self.neuromodulator_bus.compute_plasticity_scales(pkt_after_pred)
        with _autocast_disabled(device):
            scale_vec = torch.cat(
                [
                    scales["consolidation_gate"].float(),
                    scales["fast_weight_loosening"].float(),
                    scales["exploration_scale"].float(),
                    scales["think_budget_pressure"].float(),
                ],
                dim=-1,
            )
            gate_logits = torch.clamp(
                torch.nan_to_num(
                    _linear_fp32(self.plasticity_gate_proj, scale_vec),
                    nan=0.0,
                    posinf=self.clamp_val,
                    neginf=-self.clamp_val,
                ),
                -self.clamp_val,
                self.clamp_val,
            )
            gate_probs = torch.sigmoid(gate_logits)
            loosen_gain = gate_probs[:, 0:1]
            seal_gain = gate_probs[:, 1:2]

            surprise_fp32 = torch.clamp(
                torch.nan_to_num(pred_out.surprise.float(), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            nora_fp32 = torch.clamp(
                torch.nan_to_num(
                    scales["fast_weight_loosening"].float(), nan=0.0, posinf=1.0, neginf=0.0
                ),
                0.0,
                1.0,
            )
            brake_fp32 = torch.clamp(
                torch.nan_to_num(shield_out.emergency_brake.float(), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            # Amygdala brake throttles fast-weight plasticity directly under threat/instability
            plasticity_brake = torch.clamp(1.0 - 0.85 * brake_fp32, 0.05, 1.0)
            loosen_factor = (
                torch.clamp(
                    1.0 - 0.25 * loosen_gain * nora_fp32 * surprise_fp32,
                    0.5,
                    1.0,
                )
                * plasticity_brake
            ).view(batch_size, 1, 1, 1)

        modulated_past_fast: Optional[list[Optional[torch.Tensor]]] = None
        if clean_fast is not None:
            modulated_past_fast = [
                (w * loosen_factor) if w is not None else None for w in clean_fast
            ]
        modulated_past: dict[str, Any] = {
            "hippocampal_states": clean_hippo,
            "fast_weights": modulated_past_fast,
            "seq_len_seen": clean_past["seq_len_seen"],
        }

        modulated_embeds = self.neuromodulator_bus.modulate_hidden(raw_embeds, pkt_after_pred)
        with _autocast_disabled(device):
            embed_scale = (1.0 - 0.02 * loosen_gain * (0.1 + nora_fp32)).unsqueeze(1)
            modulated_embeds = torch.clamp(
                torch.nan_to_num(
                    modulated_embeds.float() * embed_scale, nan=0.0, posinf=1e4, neginf=-1e4
                ),
                -1e4,
                1e4,
            ).to(core_dtype)

        # 3. Dynamic PrefrontalThinkingLoop budget & core forward
        metacog_pre = self.metacognitive_lobe(
            modulated_embeds,
            clean_past,
            verifier_score=1.0 - surprise_fp32,
            packet=pkt_after_pred,
            is_verifier_logits=False,
        )
        base_budget = self.predictive_cortex.compute_thinking_budget(
            surprise=pred_out.surprise,
            uncertainty=metacog_pre.epistemic_uncertainty,
            min_loops=1,
            max_loops=self.config.max_think_steps,
        )
        budget_int = int(base_budget.max().item())
        if bool((metacog_pre.should_escalate.float() > 0.65).any().item()):
            budget_int = min(self.config.max_think_steps, budget_int + 1)
        budget_int = max(1, min(budget_int, self.config.max_think_steps))

        core_out = self.core(
            input_ids=None,
            inputs_embeds=modulated_embeds,
            labels=labels,
            past_states=modulated_past,
            use_cache=True,
            enable_rollback=enable_rollback,
            verifier_threshold=verifier_threshold,
            max_think_steps=budget_int,
            return_hidden_states=True,
        )

        # 4. InternalVerifierHead reduction, MetacognitiveLobe & NeuromodulatorBus update
        h_core = core_out.last_hidden_state
        if h_core is None:
            h_core = modulated_embeds

        if core_out.verifier_logits:
            v_logits = core_out.verifier_logits[-1]
        elif self.core.verifier_head is not None:
            v_logits = self.core.verifier_head(modulated_embeds, h_core)
        else:
            v_prob_scalar = min(max(float(core_out.avg_verifier_score), 1e-4), 1.0 - 1e-4)
            v_logits = torch.full(
                (batch_size, 1),
                math.log(v_prob_scalar / (1.0 - v_prob_scalar)),
                device=device,
                dtype=torch.float32,
            )

        v_score = self.neuromodulator_bus.reduce_verifier_output(
            v_logits,
            batch_size=batch_size,
            is_logits=True,
        )
        metacog_post = self.metacognitive_lobe(
            h_core,
            core_out.past_states,
            verifier_score=v_logits,
            packet=pkt_after_pred,
            is_verifier_logits=True,
        )

        think_load = min(
            1.0,
            float(core_out.avg_think_steps) / float(max(self.config.max_think_steps, 1)),
        )
        escalate_fp32 = torch.clamp(
            torch.nan_to_num(metacog_post.should_escalate.float(), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        combined_load = torch.clamp(0.5 * think_load + 0.5 * escalate_fp32, 0.0, 1.0)
        next_packet = self.neuromodulator_bus.update_chemistry(
            metacog_post.packet if metacog_post.packet is not None else pkt_after_pred,
            verifier_score=v_score,
            state_saturation=metacog_post.state_saturation,
            surprise=pred_out.surprise,
            cognitive_load=combined_load,
            hidden_state=h_core,
            verifier_is_logits=False,
        )

        # Optional concrete external feedback signal processed by BasalGangliaLobe
        if external_reward is not None:
            next_packet = self.basal_ganglia.ingest_external_feedback(
                next_packet,
                external_reward,
                bus=self.neuromodulator_bus,
                state_saturation=metacog_post.state_saturation,
                hidden_state=h_core,
            )

        # 5. Dopamine-gated hippocampal trace sealing (locked by Amygdala emergency brake)
        with _autocast_disabled(device):
            dopa_fp32 = torch.clamp(
                torch.nan_to_num(next_packet.dopamine.float(), nan=0.5, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            seal_alpha = (0.10 * seal_gain * dopa_fp32 * plasticity_brake).unsqueeze(1)
            h_core_fp32 = torch.clamp(
                torch.nan_to_num(h_core.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            h_sealed_fp32 = h_core_fp32 + seal_alpha * (
                self.seal_norm(h_core_fp32, keep_fp32=True) - h_core_fp32
            )
            sealed_hidden = torch.clamp(h_sealed_fp32, -1e4, 1e4).to(core_dtype)

        next_past_states = core_out.past_states
        brake_locked = bool((brake_fp32 >= self.amygdala_shield.brake_threshold).any().item())
        dopamine_sealed = bool((dopa_fp32 >= self.dopamine_seal_threshold).any().item()) and (not brake_locked)
        if next_past_states is not None and clean_hippo is not None and dopamine_sealed:
            raw_next_hippo = next_past_states.get("hippocampal_states") or []
            if len(raw_next_hippo) == len(clean_hippo):
                with _autocast_disabled(device):
                    seal_w = (0.15 * seal_gain * dopa_fp32 * plasticity_brake).view(batch_size, 1, 1, 1)
                    sealed_hippo = [
                        torch.clamp(
                            torch.nan_to_num(
                                (1.0 - seal_w) * s_new.float() + seal_w * s_old.float(),
                                nan=0.0,
                                posinf=1e4,
                                neginf=-1e4,
                            ),
                            -1e4,
                            1e4,
                        )
                        if (s_new is not None and s_old is not None)
                        else s_new
                        for s_new, s_old in zip(raw_next_hippo, clean_hippo)
                    ]
                next_past_states = {
                    "hippocampal_states": sealed_hippo,
                    "fast_weights": next_past_states.get("fast_weights"),
                    "seq_len_seen": int(next_past_states.get("seq_len_seen", 0)),
                }

        # 6. BasalGangliaLobe action selection & IntrinsicCuriosityLobe self-challenge assessment
        bg_out = self.basal_ganglia(
            sealed_hidden,
            next_packet,
            state_saturation=metacog_post.state_saturation,
            threat_score=shield_out.threat_score,
        )
        curiosity_out = self.curiosity_engine(
            sealed_hidden,
            epistemic_uncertainty=metacog_post.epistemic_uncertainty,
            surprise=pred_out.surprise,
            packet=next_packet,
        )

        pushed_slots = 0
        if allow_replay_push and not brake_locked:
            pushed_slots = self.sleep_consolidator.push_high_surprise(
                sealed_hidden,
                next_packet.surprise,
                surprise_threshold=self.surprise_push_threshold,
            )

        with _autocast_disabled(device):
            post_mod = self.neuromodulator_bus.modulate_hidden(sealed_hidden, next_packet)
            v_target = torch.clamp(
                torch.nan_to_num(v_score.detach().float(), nan=0.5, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            err_target = 1.0 - v_target
            calib_u = F.smooth_l1_loss(next_packet.uncertainty.float(), err_target)
            calib_d = F.smooth_l1_loss(next_packet.dopamine.float(), v_target)
            calib_n = F.smooth_l1_loss(next_packet.noradrenaline.float(), err_target)
            calib_s = F.smooth_l1_loss(
                next_packet.surprise.float(),
                torch.clamp(pred_out.surprise.detach().float(), 0.0, 1.0),
            )
            calib_l = F.smooth_l1_loss(
                next_packet.cognitive_load.float(),
                torch.clamp(metacog_post.should_escalate.detach().float(), 0.0, 1.0),
            )
            calib_mod = F.smooth_l1_loss(
                torch.clamp(
                    torch.nan_to_num(post_mod.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                    -1e4,
                    1e4,
                ),
                h_core_fp32.detach(),
            )
            calib_clock = 0.05 * clock_out.phase_vector.float().pow(2).mean()
            calib_shield = 0.05 * (
                shield_out.shield_embedding.float().pow(2).mean()
                + shield_out.ood_score.float().mean()
                + shield_out.dopamine_loop_risk.float().mean()
                + shield_out.threat_score.float().mean()
            )
            calib_bg = 0.05 * (
                F.smooth_l1_loss(bg_out.value_estimate.float(), v_target)
                + (bg_out.action_probs * torch.log(bg_out.action_probs.clamp(min=1e-6))).mean()
                + 0.01 * bg_out.action_logits.float().pow(2).mean()
            )
            calib_curiosity = 0.05 * curiosity_out.curiosity_loss.float()
            connectome_calib = 0.10 * (
                calib_u + calib_d + calib_n + calib_s + calib_l + calib_mod
                + calib_clock + calib_shield + calib_bg + calib_curiosity
            )
            pred_loss = torch.clamp(
                torch.nan_to_num(
                    pred_out.predictive_loss.float() + connectome_calib,
                    nan=0.0,
                    posinf=1e4,
                    neginf=0.0,
                ),
                0.0,
                1e4,
            )
            lm_loss: Optional[torch.Tensor] = None
            ce_loss: Optional[torch.Tensor] = None
            total_loss: Optional[torch.Tensor] = None
            if core_out.loss is not None:
                lm_loss = torch.clamp(
                    torch.nan_to_num(core_out.loss.float(), nan=0.0, posinf=1e4, neginf=0.0),
                    0.0,
                    1e4,
                )
                total_loss = lm_loss + float(aux_pred_weight) * pred_loss
            if core_out.ce_loss is not None:
                ce_loss = torch.clamp(
                    torch.nan_to_num(core_out.ce_loss.float(), nan=0.0, posinf=1e4, neginf=0.0),
                    0.0,
                    1e4,
                )

        logits_out = core_out.logits
        if logits_out is not None:
            with _autocast_disabled(device):
                if not torch.isfinite(logits_out).all():
                    logits_out = torch.clamp(
                        torch.nan_to_num(logits_out.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                        -1e4,
                        1e4,
                    ).to(core_out.logits.dtype)

        if next_past_states is not None:
            next_past_states = {
                "hippocampal_states": self._compact_state_list(
                    next_past_states.get("hippocampal_states")
                ),
                "fast_weights": self._compact_state_list(
                    next_past_states.get("fast_weights")
                ),
                "seq_len_seen": int(next_past_states.get("seq_len_seen", 0)),
            }

        next_state = ConnectomeState(
            past_states=next_past_states
            if next_past_states is not None
            else clean_past,
            packet=next_packet,
            expected_state=pred_out.next_expected_state,
            last_thinking_budget=budget_int,
            step_count=state.step_count + 1,
        )

        aux_metrics: dict[str, float] = {
            "surprise": float(next_packet.surprise.float().mean().item()),
            "dopamine": float(next_packet.dopamine.float().mean().item()),
            "noradrenaline": float(next_packet.noradrenaline.float().mean().item()),
            "uncertainty": float(next_packet.uncertainty.float().mean().item()),
            "cognitive_load": float(next_packet.cognitive_load.float().mean().item()),
            "state_saturation": float(metacog_post.state_saturation.float().mean().item()),
            "should_escalate": float(metacog_post.should_escalate.float().mean().item()),
            "verifier_score": float(v_score.float().mean().item()),
            "thinking_budget": float(budget_int),
            "avg_think_steps": float(core_out.avg_think_steps),
            "rollback_count": float(core_out.rollback_count),
            "predictive_loss": float(pred_loss.item()),
            "pushed_replay_slots": float(pushed_slots),
            "dopamine_sealed": 1.0 if dopamine_sealed else 0.0,
            "fast_weight_decay": float(clock_out.fast_weight_decay.float().mean().item()),
            "packet_decay": float(clock_out.packet_decay.float().mean().item()),
            "emergency_brake": float(shield_out.emergency_brake.float().mean().item()),
            "threat_score": float(shield_out.threat_score.float().mean().item()),
            "ood_score": float(shield_out.ood_score.float().mean().item()),
            "dopamine_loop_risk": float(shield_out.dopamine_loop_risk.float().mean().item()),
            "homeostatic_reset": float(shield_out.needs_homeostatic_reset.float().max().item()),
            "selected_action": float(bg_out.selected_action.float().mean().item()),
            "value_estimate": float(bg_out.value_estimate.float().mean().item()),
            "intrinsic_reward": float(curiosity_out.intrinsic_reward.float().mean().item()),
            "weakness_score": float(curiosity_out.weakness_score.float().mean().item()),
            "curiosity_loss": float(curiosity_out.curiosity_loss.float().item()),
        }

        return ConnectomeOutput(
            logits=logits_out,
            hidden_states=sealed_hidden,
            state=next_state,
            predictive_loss=pred_loss,
            aux_metrics=aux_metrics,
            loss=total_loss,
            lm_loss=lm_loss,
            ce_loss=ce_loss,
            action_probs=bg_out.action_probs,
            selected_action=bg_out.selected_action,
            emergency_brake=shield_out.emergency_brake,
            intrinsic_reward=curiosity_out.intrinsic_reward,
            curiosity_prompt_embeds=curiosity_out.curiosity_prompt_embeds,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        state: Optional[ConnectomeState] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        enable_rollback: bool = True,
        verifier_threshold: Optional[float] = None,
        aux_pred_weight: float = 0.1,
        allow_replay_push: bool = True,
        delta_t: Optional[Union[torch.Tensor, float, int]] = None,
        external_reward: Optional[Union[torch.Tensor, float, int]] = None,
    ) -> ConnectomeOutput:
        """Forward pass alias for forward_step."""
        return self.forward_step(
            input_ids=input_ids,
            state=state,
            inputs_embeds=inputs_embeds,
            labels=labels,
            enable_rollback=enable_rollback,
            verifier_threshold=verifier_threshold,
            aux_pred_weight=aux_pred_weight,
            allow_replay_push=allow_replay_push,
            delta_t=delta_t,
            external_reward=external_reward,
        )

    def ingest_external_feedback(
        self,
        state: ConnectomeState,
        external_reward: Union[torch.Tensor, float, int],
        *,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> ConnectomeState:
        """Update ConnectomeState neuromodulators from an external task/verification reward."""
        updated_packet = self.basal_ganglia.ingest_external_feedback(
            state.packet,
            external_reward,
            bus=self.neuromodulator_bus,
            state_saturation=state.packet.cognitive_load,
            hidden_state=hidden_state,
        )
        return ConnectomeState(
            past_states=state.past_states,
            packet=updated_packet,
            expected_state=state.expected_state,
            last_thinking_budget=state.last_thinking_budget,
            step_count=state.step_count,
        )

    def run_curiosity_sleep_phase(
        self,
        state: Optional[ConnectomeState] = None,
        *,
        seed_hidden: Optional[torch.Tensor] = None,
        num_challenges: int = 4,
        run_sleep: bool = True,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scale: float = 0.05,
        replay_batch_size: int = 16,
        layer_index: int = -1,
    ) -> dict[str, Any]:
        """Self-learning loop: synthesize intrinsic challenges in weak regions and consolidate via sleep."""
        ep_u: Any = state.packet.uncertainty if state is not None else 0.85
        surp: Any = state.packet.surprise if state is not None else 0.80
        pkt = state.packet if state is not None else None

        curiosity_out = self.curiosity_engine.synthesize_sleep_challenges(
            self.sleep_consolidator,
            epistemic_uncertainty=ep_u,
            surprise=surp,
            batch_size=num_challenges,
            packet=pkt,
            seed_hidden=seed_hidden,
            push_to_buffer=True,
        )
        sleep_report: Optional[SleepCycleReport] = None
        if run_sleep:
            sleep_report = self.trigger_sleep_consolidation(
                optimizer=optimizer,
                lr_scale=lr_scale,
                replay_batch_size=replay_batch_size,
                layer_index=layer_index,
            )
        return {
            "curiosity_output": curiosity_out,
            "sleep_report": sleep_report,
        }

    def _discover_consolidation_modules(
        self,
        layer_index: int = -1,
    ) -> tuple[HippocampalSelectiveCore, Optional[SynapticFastWeights]]:
        """Auto-discover HippocampalSelectiveCore and SynapticFastWeights submodules inside core."""
        hippo_modules = [
            mod for mod in self.core.modules() if isinstance(mod, HippocampalSelectiveCore)
        ]
        fast_modules = [
            mod for mod in self.core.modules() if isinstance(mod, SynapticFastWeights)
        ]
        if not hippo_modules:
            raise RuntimeError("No HippocampalSelectiveCore submodule found inside SaraConnectome.core")
        idx = layer_index if -len(hippo_modules) <= layer_index < len(hippo_modules) else -1
        hippo_mod = hippo_modules[idx]
        fast_mod: Optional[SynapticFastWeights] = None
        if fast_modules:
            f_idx = idx if -len(fast_modules) <= idx < len(fast_modules) else -1
            fast_mod = fast_modules[f_idx]
        return hippo_mod, fast_mod

    def trigger_sleep_consolidation(
        self,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scale: float = 0.05,
        replay_batch_size: int = 16,
        layer_index: int = -1,
    ) -> SleepCycleReport:
        """Run offline sleep consolidation across auto-discovered core hippocampal/fast modules."""
        hippo_mod, fast_mod = self._discover_consolidation_modules(layer_index=layer_index)
        return self.sleep_consolidator.run_sleep_cycle(
            hippocampus_module=hippo_mod,
            fast_weights_module=fast_mod,
            optimizer=optimizer,
            lr_scale=lr_scale,
            replay_batch_size=replay_batch_size,
        )

    def _re_tie_core_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.core.lm_head.weight = self.core.embed_tokens.weight
        for layer in self.core.layers:
            if layer.fast_weights is not None:
                layer.fast_weights.out_proj.weight = layer.core.out_proj.weight

    def load_core_checkpoint(
        self,
        checkpoint_or_state_dict: Union[str, Path, dict[str, Any]],
        strict: bool = False,
        map_location: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Backward-compatible loader for legacy SaraBrainForCausalLM or Connectome checkpoints."""
        if isinstance(checkpoint_or_state_dict, (str, Path)):
            loc = self.core.embed_tokens.weight.device if map_location is None else map_location
            payload = torch.load(checkpoint_or_state_dict, map_location=loc, weights_only=False)
        else:
            payload = checkpoint_or_state_dict

        if isinstance(payload, dict) and "connectome_state_dict" in payload:
            missing, unexpected = self.load_state_dict(
                payload["connectome_state_dict"],
                strict=strict,
            )
            self._re_tie_core_weights()
            return {
                "mode": "connectome",
                "missing_keys": list(missing),
                "unexpected_keys": list(unexpected),
                "step": int(payload.get("step", 0)),
            }

        state_dict = (
            payload["model_state_dict"]
            if isinstance(payload, dict) and "model_state_dict" in payload
            else payload
        )
        if not isinstance(state_dict, dict):
            raise TypeError(
                f"Expected checkpoint dict or state_dict, got {type(state_dict).__name__}"
            )

        has_core_prefix = any(k.startswith("core.") for k in state_dict.keys())
        if has_core_prefix:
            missing, unexpected = self.load_state_dict(state_dict, strict=strict)
            mode = "connectome_prefixed"
        else:
            missing, unexpected = self.core.load_state_dict(state_dict, strict=strict)
            mode = "legacy_core"

        self._re_tie_core_weights()
        return {
            "mode": mode,
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
            "step": int(payload.get("step", 0)) if isinstance(payload, dict) else 0,
        }

    def save_connectome_checkpoint(
        self,
        ckpt_path: Union[str, Path],
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        step: int = 0,
        vocab_size: Optional[int] = None,
    ) -> Path:
        """Save both full connectome state_dict and backward-compatible core model_state_dict."""
        path = Path(ckpt_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "connectome_state_dict": self.state_dict(),
            "model_state_dict": self.core.state_dict(),
            "step": int(step),
            "config": self.config,
            "vocab_size": int(self.config.vocab_size if vocab_size is None else vocab_size),
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(payload, path)
        return path

    @torch.no_grad()
    def _static_pre_step(
        self,
        input_ids: torch.Tensor,
        hippo_states: list[torch.Tensor],
        fast_states: Optional[list[torch.Tensor]],
        packet_fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        expected_state: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        Optional[list[torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """CUDA-Graph-safe pre-core temporal, shield, predictive, and metacognitive step."""
        device = input_ids.device
        core_dtype = self.core.embed_tokens.weight.dtype
        batch_size = int(input_ids.size(0))

        pkt_in = SynapticPacket(
            surprise=packet_fields[0],
            dopamine=packet_fields[1],
            noradrenaline=packet_fields[2],
            uncertainty=packet_fields[3],
            cognitive_load=packet_fields[4],
            meta_state=packet_fields[5],
        )
        raw_embeds = self.core.embed_tokens(input_ids)

        clock_out = self.temporal_clock(None, packet=pkt_in)
        clean_hippo = [
            torch.clamp(
                torch.nan_to_num(t.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            for t in hippo_states
        ]
        clean_fast: Optional[list[torch.Tensor]] = None
        if fast_states is not None:
            clean_fast = [
                torch.clamp(
                    torch.nan_to_num(t.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e4, neginf=-1e4),
                    -1e4,
                    1e4,
                )
                for t in fast_states
            ]

        decayed_fast, pkt_after_clock = self.temporal_clock.apply_temporal_decay(
            clean_fast, pkt_in, clock_out
        )
        shield_out = self.amygdala_shield(
            raw_embeds,
            past_states={"hippocampal_states": hippo_states, "fast_weights": fast_states},
            packet=pkt_after_clock,
            raw_signal=raw_embeds,
            update_baseline=False,
        )

        pred_out = self.predictive_cortex(raw_embeds, expected_state, packet=pkt_after_clock)
        pkt_after_pred = pred_out.packet if pred_out.packet is not None else pkt_after_clock

        scales = self.neuromodulator_bus.compute_plasticity_scales(pkt_after_pred)
        with _autocast_disabled(device):
            scale_vec = torch.cat(
                [
                    scales["consolidation_gate"].float(),
                    scales["fast_weight_loosening"].float(),
                    scales["exploration_scale"].float(),
                    scales["think_budget_pressure"].float(),
                ],
                dim=-1,
            )
            gate_logits = torch.clamp(
                torch.nan_to_num(
                    _linear_fp32(self.plasticity_gate_proj, scale_vec),
                    nan=0.0,
                    posinf=self.clamp_val,
                    neginf=-self.clamp_val,
                ),
                -self.clamp_val,
                self.clamp_val,
            )
            gate_probs = torch.sigmoid(gate_logits)
            loosen_gain = gate_probs[:, 0:1]
            seal_gain = gate_probs[:, 1:2]

            surprise_fp32 = torch.clamp(
                torch.nan_to_num(pred_out.surprise.float(), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            nora_fp32 = torch.clamp(
                torch.nan_to_num(scales["fast_weight_loosening"].float(), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            brake_fp32 = torch.clamp(
                torch.nan_to_num(shield_out.emergency_brake.float(), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            plasticity_brake = torch.clamp(1.0 - 0.85 * brake_fp32, 0.05, 1.0)
            loosen_factor = (
                torch.clamp(1.0 - 0.25 * loosen_gain * nora_fp32 * surprise_fp32, 0.5, 1.0)
                * plasticity_brake
            ).view(batch_size, 1, 1, 1)

            embed_scale = (1.0 - 0.02 * loosen_gain * (0.1 + nora_fp32)).unsqueeze(1)

        modulated_fast: Optional[list[torch.Tensor]] = None
        if decayed_fast is not None:
            modulated_fast = [w * loosen_factor for w in decayed_fast]

        modulated_embeds = self.neuromodulator_bus.modulate_hidden(raw_embeds, pkt_after_pred)
        with _autocast_disabled(device):
            modulated_embeds = torch.clamp(
                torch.nan_to_num(modulated_embeds.float() * embed_scale, nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            ).to(core_dtype)

        clean_past: dict[str, Any] = {
            "hippocampal_states": clean_hippo,
            "fast_weights": decayed_fast,
            "seq_len_seen": 0,
        }
        metacog_pre = self.metacognitive_lobe(
            modulated_embeds,
            clean_past,
            verifier_score=1.0 - surprise_fp32,
            packet=pkt_after_pred,
            is_verifier_logits=False,
        )
        base_budget = self.predictive_cortex.compute_thinking_budget(
            surprise=pred_out.surprise,
            uncertainty=metacog_pre.epistemic_uncertainty,
            min_loops=1,
            max_loops=self.config.max_think_steps,
        )
        esc_inc = (metacog_pre.should_escalate.float() > 0.65).any().to(torch.long)
        budget_tensor = torch.clamp(
            base_budget.max() + esc_inc,
            1,
            self.config.max_think_steps,
        ).view(1)

        pkt_fields = (
            pkt_after_pred.surprise,
            pkt_after_pred.dopamine,
            pkt_after_pred.noradrenaline,
            pkt_after_pred.uncertainty,
            pkt_after_pred.cognitive_load,
            pkt_after_pred.meta_state,
        )
        return (
            modulated_embeds,
            clean_hippo,
            modulated_fast,
            pkt_fields,
            surprise_fp32,
            loosen_gain,
            seal_gain,
            pred_out.next_expected_state,
            pred_out.predictive_loss.float(),
            budget_tensor,
            brake_fp32,
            shield_out.threat_score.float(),
        )

    @torch.no_grad()
    def _static_post_step(
        self,
        modulated_embeds: torch.Tensor,
        clean_hippo: list[torch.Tensor],
        modulated_fast: Optional[list[torch.Tensor]],
        pkt_fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        surprise_fp32: torch.Tensor,
        seal_gain: torch.Tensor,
        next_expected_state: torch.Tensor,
        base_pred_loss: torch.Tensor,
        fixed_budget: int,
        brake_fp32: Optional[torch.Tensor] = None,
        threat_fp32: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        Optional[list[torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """CUDA-Graph-safe core + thinking loop + post-core sealing step."""
        device = modulated_embeds.device
        core_dtype = self.core.embed_tokens.weight.dtype
        batch_size = int(modulated_embeds.size(0))

        pkt_after_pred = SynapticPacket(
            surprise=pkt_fields[0],
            dopamine=pkt_fields[1],
            noradrenaline=pkt_fields[2],
            uncertainty=pkt_fields[3],
            cognitive_load=pkt_fields[4],
            meta_state=pkt_fields[5],
        )

        split_idx = (
            self.config.think_start_layer
            if self.core.thinking_loop is not None
            else self.config.n_layers
        )
        hidden_states = modulated_embeds
        next_hippo: list[torch.Tensor] = []
        next_fast: list[torch.Tensor] = []

        for idx in range(split_idx):
            f_in = modulated_fast[idx] if modulated_fast is not None else None
            hidden_states, new_s, new_f = self.core.layers[idx](
                hidden_states,
                layer_state=clean_hippo[idx],
                fast_weight_state=f_in,
            )
            next_hippo.append(new_s)
            if new_f is not None:
                next_fast.append(new_f)

        if self.core.thinking_loop is not None and self.core.verifier_head is not None:
            think_layers = nn.ModuleList(self.core.layers[split_idx:])
            init_think_hippo = [clean_hippo[idx] for idx in range(split_idx, self.config.n_layers)]
            init_think_fast: list[Optional[torch.Tensor]] = [
                modulated_fast[idx] if modulated_fast is not None else None
                for idx in range(split_idx, self.config.n_layers)
            ]
            h_final, think_hippo, think_fast, avg_think_tensor, v_logits = (
                self.core.thinking_loop.forward_static(
                    hidden_states,
                    think_layers=think_layers,
                    init_hippo_states=init_think_hippo,
                    init_fast_states=init_think_fast,
                    verifier_head=self.core.verifier_head,
                    fixed_steps=fixed_budget,
                )
            )
            next_hippo.extend(think_hippo)
            if self.config.use_fast_weights:
                for fw in think_fast:
                    if fw is not None:
                        next_fast.append(fw)
        else:
            h_final = hidden_states
            avg_think_tensor = torch.ones((), device=device, dtype=torch.float32)
            v_logits = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)

        h_core = self.core.final_norm(h_final)
        logits = self.core.lm_head(h_core)

        out_fast: Optional[list[torch.Tensor]] = (
            next_fast if self.config.use_fast_weights else None
        )
        next_past_states: dict[str, Any] = {
            "hippocampal_states": next_hippo,
            "fast_weights": out_fast,
            "seq_len_seen": 0,
        }

        v_score = self.neuromodulator_bus.reduce_verifier_output(
            v_logits,
            batch_size=batch_size,
            is_logits=True,
        )
        metacog_post = self.metacognitive_lobe(
            h_core,
            next_past_states,
            verifier_score=v_logits,
            packet=pkt_after_pred,
            is_verifier_logits=True,
        )

        think_load = torch.clamp(
            avg_think_tensor.float() / float(max(self.config.max_think_steps, 1)),
            0.0,
            1.0,
        )
        escalate_fp32 = torch.clamp(
            torch.nan_to_num(metacog_post.should_escalate.float(), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        combined_load = torch.clamp(0.5 * think_load + 0.5 * escalate_fp32, 0.0, 1.0)
        next_packet = self.neuromodulator_bus.update_chemistry(
            metacog_post.packet if metacog_post.packet is not None else pkt_after_pred,
            verifier_score=v_score,
            state_saturation=metacog_post.state_saturation,
            surprise=surprise_fp32,
            cognitive_load=combined_load,
            hidden_state=h_core,
            verifier_is_logits=False,
        )

        with _autocast_disabled(device):
            brake_vec = (
                torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
                if brake_fp32 is None
                else brake_fp32
            )
            threat_vec = (
                torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
                if threat_fp32 is None
                else threat_fp32
            )
            plasticity_brake = torch.clamp(1.0 - 0.85 * brake_vec, 0.05, 1.0)
            seal_allowed = (brake_vec < self.amygdala_shield.brake_threshold).all().float()

            dopa_fp32 = torch.clamp(
                torch.nan_to_num(next_packet.dopamine.float(), nan=0.5, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            seal_alpha = (0.10 * seal_gain * dopa_fp32 * plasticity_brake).unsqueeze(1)
            h_core_fp32 = torch.clamp(
                torch.nan_to_num(h_core.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            )
            h_sealed_fp32 = h_core_fp32 + seal_alpha * (
                self.seal_norm(h_core_fp32, keep_fp32=True) - h_core_fp32
            )
            sealed_hidden = torch.clamp(h_sealed_fp32, -1e4, 1e4).to(core_dtype)

            dopa_sealed_flag = (dopa_fp32 >= self.dopamine_seal_threshold).any().float() * seal_allowed
            seal_w = (0.15 * seal_gain * dopa_fp32 * plasticity_brake).view(batch_size, 1, 1, 1) * dopa_sealed_flag
            sealed_hippo = [
                torch.clamp(
                    torch.nan_to_num(
                        (1.0 - seal_w) * s_new.float() + seal_w * s_old.float(),
                        nan=0.0,
                        posinf=1e4,
                        neginf=-1e4,
                    ),
                    -1e4,
                    1e4,
                )
                for s_new, s_old in zip(next_hippo, clean_hippo)
            ]

            bg_out = self.basal_ganglia(
                sealed_hidden,
                next_packet,
                state_saturation=metacog_post.state_saturation,
                threat_score=threat_vec,
            )
            curiosity_out = self.curiosity_engine(
                sealed_hidden,
                epistemic_uncertainty=metacog_post.epistemic_uncertainty,
                surprise=surprise_fp32,
                packet=next_packet,
            )

            post_mod = self.neuromodulator_bus.modulate_hidden(sealed_hidden, next_packet)
            v_target = torch.clamp(
                torch.nan_to_num(v_score.float(), nan=0.5, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            err_target = 1.0 - v_target
            calib_u = F.smooth_l1_loss(next_packet.uncertainty.float(), err_target)
            calib_d = F.smooth_l1_loss(next_packet.dopamine.float(), v_target)
            calib_n = F.smooth_l1_loss(next_packet.noradrenaline.float(), err_target)
            calib_s = F.smooth_l1_loss(next_packet.surprise.float(), surprise_fp32)
            calib_l = F.smooth_l1_loss(
                next_packet.cognitive_load.float(),
                torch.clamp(metacog_post.should_escalate.float(), 0.0, 1.0),
            )
            calib_mod = F.smooth_l1_loss(
                torch.clamp(torch.nan_to_num(post_mod.float(), nan=0.0, posinf=1e4, neginf=-1e4), -1e4, 1e4),
                h_core_fp32,
            )
            calib_bg = 0.05 * (
                F.smooth_l1_loss(bg_out.value_estimate.float(), v_target)
                + (bg_out.action_probs * torch.log(bg_out.action_probs.clamp(min=1e-6))).mean()
                + 0.01 * bg_out.action_logits.float().pow(2).mean()
            )
            calib_curiosity = 0.05 * curiosity_out.curiosity_loss.float()
            connectome_calib = 0.10 * (
                calib_u + calib_d + calib_n + calib_s + calib_l + calib_mod + calib_bg + calib_curiosity
            )
            pred_loss = torch.clamp(
                torch.nan_to_num(base_pred_loss + connectome_calib, nan=0.0, posinf=1e4, neginf=0.0),
                0.0,
                1e4,
            )

            logits_clean = torch.clamp(
                torch.nan_to_num(logits.float(), nan=0.0, posinf=1e4, neginf=-1e4),
                -1e4,
                1e4,
            ).to(logits.dtype)

            aux_vec = torch.stack(
                [
                    next_packet.surprise.float().mean(),
                    next_packet.dopamine.float().mean(),
                    next_packet.noradrenaline.float().mean(),
                    next_packet.uncertainty.float().mean(),
                    next_packet.cognitive_load.float().mean(),
                    metacog_post.state_saturation.float().mean(),
                    metacog_post.should_escalate.float().mean(),
                    v_score.float().mean(),
                    avg_think_tensor.float(),
                    pred_loss.float(),
                    dopa_sealed_flag.float(),
                ]
            )

        out_pkt_fields = (
            next_packet.surprise,
            next_packet.dopamine,
            next_packet.noradrenaline,
            next_packet.uncertainty,
            next_packet.cognitive_load,
            next_packet.meta_state,
        )
        return (
            logits_clean,
            sealed_hidden,
            sealed_hippo,
            out_fast,
            out_pkt_fields,
            next_expected_state,
            pred_loss,
            aux_vec,
        )

    def compile_for_inference(
        self,
        mode: str = "reduce-overhead",
        *,
        batch_size: int = 1,
        warmup_budgets: Optional[list[int]] = None,
    ) -> CompiledStepRunner:
        """Prepare low-overhead single-token O(1) decode runner (Inductor -> CUDA Graph -> Eager)."""
        self.eval()
        runner = CompiledStepRunner(
            self,
            mode=mode,
            batch_size=batch_size,
            warmup_budgets=warmup_budgets,
        )
        self._compiled_runner = runner
        return runner

    def disable_compiled_inference(self) -> None:
        """Release any compiled inference graphs and static GPU scratch buffers."""
        self._compiled_runner = None

    @torch.no_grad()
    def generate_with_thinking(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: int = 2,
        enable_rollback: bool = True,
        sleep_every_tokens: int = 0,
    ) -> dict[str, Any]:
        """Generate tokens autoregressively via core.generate_with_thinking with ConnectomeState."""
        return self.core.generate_with_thinking(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
            enable_rollback=enable_rollback,
            connectome=self,
            sleep_every_tokens=sleep_every_tokens,
        )


class CompiledStepRunner:
    """Zero-parameter CUDA Graph / torch.compile runner over O(1) ConnectomeState buffers."""

    _AUX_NAMES: tuple[str, ...] = (
        "surprise",
        "dopamine",
        "noradrenaline",
        "uncertainty",
        "cognitive_load",
        "state_saturation",
        "should_escalate",
        "verifier_score",
        "avg_think_steps",
        "predictive_loss",
        "dopamine_sealed",
    )

    def __init__(
        self,
        connectome: SaraConnectome,
        mode: str = "reduce-overhead",
        *,
        batch_size: int = 1,
        warmup_budgets: Optional[list[int]] = None,
    ) -> None:
        self.connectome = connectome
        self.mode = mode
        self.batch_size = int(batch_size)
        self.device = connectome.core.embed_tokens.weight.device
        self.dtype = connectome.core.embed_tokens.weight.dtype

        self.backend: str = "eager"
        self._is_cuda = self.device.type == "cuda"
        self._graph_pool: Optional[Any] = (
            torch.cuda.graph_pool_handle() if self._is_cuda else None
        )
        self._capture_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if self._is_cuda else None
        )

        # Static O(1) buffers initialized lazily for active batch_size
        self._buf_batch_size: int = 0
        self._static_input_ids: Optional[torch.Tensor] = None
        self._static_hippo: list[torch.Tensor] = []
        self._static_fast: Optional[list[torch.Tensor]] = None
        self._static_pkt: Optional[tuple[torch.Tensor, ...]] = None
        self._static_expected: Optional[torch.Tensor] = None
        self._static_logits: Optional[torch.Tensor] = None
        self._static_hidden: Optional[torch.Tensor] = None
        self._static_pred_loss: Optional[torch.Tensor] = None
        self._static_aux_vec: Optional[torch.Tensor] = None

        # Pre-graph static handoff buffers
        self._pre_mod_embeds: Optional[torch.Tensor] = None
        self._pre_clean_hippo: list[torch.Tensor] = []
        self._pre_mod_fast: Optional[list[torch.Tensor]] = None
        self._pre_pkt: Optional[tuple[torch.Tensor, ...]] = None
        self._pre_surprise: Optional[torch.Tensor] = None
        self._pre_loosen_gain: Optional[torch.Tensor] = None
        self._pre_seal_gain: Optional[torch.Tensor] = None
        self._pre_expected: Optional[torch.Tensor] = None
        self._pre_pred_loss: Optional[torch.Tensor] = None
        self._pre_budget_tensor: Optional[torch.Tensor] = None
        self._pre_brake: Optional[torch.Tensor] = None
        self._pre_threat: Optional[torch.Tensor] = None

        # Captured CUDA graphs & compiled callables keyed by fixed thinking budget k
        self._pre_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._post_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._full_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._compiled_fns: dict[int, Any] = {}

        self._allocate_buffers(self.batch_size)
        self._select_backend(warmup_budgets=warmup_budgets)

    def _allocate_buffers(self, batch_size: int) -> None:
        cfg = self.connectome.config
        dev = self.device
        dt = self.dtype
        d_meta = self.connectome.neuromodulator_bus.d_meta

        self._buf_batch_size = int(batch_size)
        self._static_input_ids = torch.zeros((batch_size, 1), device=dev, dtype=torch.long)
        self._static_hippo = [
            torch.zeros((batch_size, cfg.n_heads, cfg.head_dim, cfg.state_dim), device=dev, dtype=torch.float32)
            for _ in range(cfg.n_layers)
        ]
        self._static_fast = (
            [
                torch.zeros(
                    (batch_size, cfg.n_heads, cfg.fast_val_dim, cfg.fast_key_dim),
                    device=dev,
                    dtype=torch.float32,
                )
                for _ in range(cfg.n_layers)
            ]
            if cfg.use_fast_weights
            else None
        )
        self._static_pkt = (
            torch.zeros((batch_size, 1), device=dev, dtype=dt),
            torch.full((batch_size, 1), 0.5, device=dev, dtype=dt),
            torch.zeros((batch_size, 1), device=dev, dtype=dt),
            torch.full((batch_size, 1), 0.5, device=dev, dtype=dt),
            torch.zeros((batch_size, 1), device=dev, dtype=dt),
            torch.zeros((batch_size, d_meta), device=dev, dtype=dt),
        )
        self._static_expected = torch.zeros((batch_size, cfg.d_model), device=dev, dtype=dt)
        self._static_logits = torch.zeros((batch_size, 1, cfg.vocab_size), device=dev, dtype=dt)
        self._static_hidden = torch.zeros((batch_size, 1, cfg.d_model), device=dev, dtype=dt)
        self._static_pred_loss = torch.zeros((), device=dev, dtype=torch.float32)
        self._static_aux_vec = torch.zeros((len(self._AUX_NAMES),), device=dev, dtype=torch.float32)

        self._pre_mod_embeds = torch.zeros((batch_size, 1, cfg.d_model), device=dev, dtype=dt)
        self._pre_clean_hippo = [
            torch.zeros((batch_size, cfg.n_heads, cfg.head_dim, cfg.state_dim), device=dev, dtype=torch.float32)
            for _ in range(cfg.n_layers)
        ]
        self._pre_mod_fast = (
            [
                torch.zeros(
                    (batch_size, cfg.n_heads, cfg.fast_val_dim, cfg.fast_key_dim),
                    device=dev,
                    dtype=torch.float32,
                )
                for _ in range(cfg.n_layers)
            ]
            if cfg.use_fast_weights
            else None
        )
        self._pre_pkt = (
            torch.zeros((batch_size, 1), device=dev, dtype=dt),
            torch.full((batch_size, 1), 0.5, device=dev, dtype=dt),
            torch.zeros((batch_size, 1), device=dev, dtype=dt),
            torch.full((batch_size, 1), 0.5, device=dev, dtype=dt),
            torch.zeros((batch_size, 1), device=dev, dtype=dt),
            torch.zeros((batch_size, d_meta), device=dev, dtype=dt),
        )
        self._pre_surprise = torch.zeros((batch_size, 1), device=dev, dtype=torch.float32)
        self._pre_loosen_gain = torch.zeros((batch_size, 1), device=dev, dtype=torch.float32)
        self._pre_seal_gain = torch.zeros((batch_size, 1), device=dev, dtype=torch.float32)
        self._pre_expected = torch.zeros((batch_size, cfg.d_model), device=dev, dtype=dt)
        self._pre_pred_loss = torch.zeros((), device=dev, dtype=torch.float32)
        self._pre_budget_tensor = torch.ones((1,), device=dev, dtype=torch.long)
        self._pre_brake = torch.zeros((batch_size, 1), device=dev, dtype=torch.float32)
        self._pre_threat = torch.zeros((batch_size, 1), device=dev, dtype=torch.float32)

        self._pre_graphs.clear()
        self._post_graphs.clear()
        self._full_graphs.clear()
        self._compiled_fns.clear()

    def _run_pre_into_buffers(self) -> None:
        assert self._static_input_ids is not None
        assert self._static_pkt is not None
        assert self._static_expected is not None
        assert self._pre_mod_embeds is not None
        assert self._pre_pkt is not None
        assert self._pre_surprise is not None
        assert self._pre_loosen_gain is not None
        assert self._pre_seal_gain is not None
        assert self._pre_expected is not None
        assert self._pre_pred_loss is not None
        assert self._pre_budget_tensor is not None
        assert self._pre_brake is not None
        assert self._pre_threat is not None

        (
            mod_embeds,
            clean_hippo,
            mod_fast,
            pkt_fields,
            surprise_fp32,
            loosen_gain,
            seal_gain,
            next_exp,
            pred_loss,
            budget_t,
            brake_fp32,
            threat_fp32,
        ) = self.connectome._static_pre_step(
            self._static_input_ids,
            self._static_hippo,
            self._static_fast,
            self._static_pkt,
            self._static_expected,
        )

        self._pre_mod_embeds.copy_(mod_embeds)
        for dst, src in zip(self._pre_clean_hippo, clean_hippo):
            dst.copy_(src)
        if self._pre_mod_fast is not None and mod_fast is not None:
            for dst, src in zip(self._pre_mod_fast, mod_fast):
                dst.copy_(src)
        for dst, src in zip(self._pre_pkt, pkt_fields):
            dst.copy_(src)
        self._pre_surprise.copy_(surprise_fp32)
        self._pre_loosen_gain.copy_(loosen_gain)
        self._pre_seal_gain.copy_(seal_gain)
        self._pre_expected.copy_(next_exp)
        self._pre_pred_loss.copy_(pred_loss)
        self._pre_budget_tensor.copy_(budget_t)
        self._pre_brake.copy_(brake_fp32)
        self._pre_threat.copy_(threat_fp32)

    def _copy_post_outputs_to_static(
        self,
        logits: torch.Tensor,
        sealed_hidden: torch.Tensor,
        sealed_hippo: list[torch.Tensor],
        out_fast: Optional[list[torch.Tensor]],
        out_pkt: tuple[torch.Tensor, ...],
        next_exp: torch.Tensor,
        pred_loss: torch.Tensor,
        aux_vec: torch.Tensor,
    ) -> None:
        assert self._static_logits is not None
        assert self._static_hidden is not None
        assert self._static_pkt is not None
        assert self._static_expected is not None
        assert self._static_pred_loss is not None
        assert self._static_aux_vec is not None

        self._static_logits.copy_(logits)
        self._static_hidden.copy_(sealed_hidden)
        for dst, src in zip(self._static_hippo, sealed_hippo):
            dst.copy_(src)
        if self._static_fast is not None and out_fast is not None:
            for dst, src in zip(self._static_fast, out_fast):
                dst.copy_(src)
        for dst, src in zip(self._static_pkt, out_pkt):
            dst.copy_(src)
        self._static_expected.copy_(next_exp)
        self._static_pred_loss.copy_(pred_loss)
        self._static_aux_vec.copy_(aux_vec)

    def _run_post_into_static(self, fixed_budget: int) -> None:
        assert self._pre_mod_embeds is not None
        assert self._pre_pkt is not None
        assert self._pre_surprise is not None
        assert self._pre_seal_gain is not None
        assert self._pre_expected is not None
        assert self._pre_pred_loss is not None
        assert self._pre_brake is not None
        assert self._pre_threat is not None

        res = self.connectome._static_post_step(
            self._pre_mod_embeds,
            self._pre_clean_hippo,
            self._pre_mod_fast,
            self._pre_pkt,
            self._pre_surprise,
            self._pre_seal_gain,
            self._pre_expected,
            self._pre_pred_loss,
            fixed_budget=fixed_budget,
            brake_fp32=self._pre_brake,
            threat_fp32=self._pre_threat,
        )
        self._copy_post_outputs_to_static(*res)

    def _run_full_fixed_step(self, fixed_budget: int) -> None:
        assert self._static_input_ids is not None
        assert self._static_pkt is not None
        assert self._static_expected is not None

        (
            mod_embeds,
            clean_hippo,
            mod_fast,
            pkt_fields,
            surprise_fp32,
            _loosen_gain,
            seal_gain,
            next_exp,
            base_pred_loss,
            _budget_t,
            brake_fp32,
            threat_fp32,
        ) = self.connectome._static_pre_step(
            self._static_input_ids,
            self._static_hippo,
            self._static_fast,
            self._static_pkt,
            self._static_expected,
        )
        res = self.connectome._static_post_step(
            mod_embeds,
            clean_hippo,
            mod_fast,
            pkt_fields,
            surprise_fp32,
            seal_gain,
            next_exp,
            base_pred_loss,
            fixed_budget=fixed_budget,
            brake_fp32=brake_fp32,
            threat_fp32=threat_fp32,
        )
        self._copy_post_outputs_to_static(*res)

    def _snapshot_static_state(self) -> tuple[Any, ...]:
        hippo_snap = [t.clone() for t in self._static_hippo]
        fast_snap = [t.clone() for t in self._static_fast] if self._static_fast is not None else None
        pkt_snap = tuple(t.clone() for t in self._static_pkt) if self._static_pkt is not None else None
        exp_snap = self._static_expected.clone() if self._static_expected is not None else None
        return (hippo_snap, fast_snap, pkt_snap, exp_snap)

    def _restore_static_state(self, snap: tuple[Any, ...]) -> None:
        hippo_snap, fast_snap, pkt_snap, exp_snap = snap
        for dst, src in zip(self._static_hippo, hippo_snap):
            dst.copy_(src)
        if self._static_fast is not None and fast_snap is not None:
            for dst, src in zip(self._static_fast, fast_snap):
                dst.copy_(src)
        if self._static_pkt is not None and pkt_snap is not None:
            for dst, src in zip(self._static_pkt, pkt_snap):
                dst.copy_(src)
        if self._static_expected is not None and exp_snap is not None:
            self._static_expected.copy_(exp_snap)

    def _ensure_pre_graph(self) -> torch.cuda.CUDAGraph:
        max_steps_key = int(self.connectome.config.max_think_steps)
        if max_steps_key not in self._pre_graphs:
            assert self._capture_stream is not None
            snap = self._snapshot_static_state()
            torch.cuda.synchronize(self.device)
            with torch.cuda.stream(self._capture_stream):
                for _ in range(3):
                    self._run_pre_into_buffers()
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool, stream=self._capture_stream):
                self._run_pre_into_buffers()
            torch.cuda.synchronize(self.device)
            self._restore_static_state(snap)
            self._pre_graphs[max_steps_key] = g
        return self._pre_graphs[max_steps_key]

    def _ensure_post_graph(self, fixed_budget: int) -> torch.cuda.CUDAGraph:
        k = int(fixed_budget)
        if k not in self._post_graphs:
            assert self._capture_stream is not None
            self._ensure_pre_graph()
            snap = self._snapshot_static_state()
            torch.cuda.synchronize(self.device)
            with torch.cuda.stream(self._capture_stream):
                for _ in range(3):
                    self._run_post_into_static(k)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool, stream=self._capture_stream):
                self._run_post_into_static(k)
            torch.cuda.synchronize(self.device)
            self._restore_static_state(snap)
            self._post_graphs[k] = g
        return self._post_graphs[k]

    def _ensure_full_graph(self, fixed_budget: int) -> torch.cuda.CUDAGraph:
        k = int(fixed_budget)
        if k not in self._full_graphs:
            assert self._capture_stream is not None
            snap = self._snapshot_static_state()
            torch.cuda.synchronize(self.device)
            with torch.cuda.stream(self._capture_stream):
                for _ in range(3):
                    self._run_full_fixed_step(k)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool, stream=self._capture_stream):
                self._run_full_fixed_step(k)
            torch.cuda.synchronize(self.device)
            self._restore_static_state(snap)
            self._full_graphs[k] = g
        return self._full_graphs[k]

    def _select_backend(self, warmup_budgets: Optional[list[int]] = None) -> None:
        budgets = warmup_budgets if warmup_budgets else [1]
        # 1. Try torch.compile(..., mode=self.mode) when Inductor/Triton is available
        if hasattr(torch, "compile"):
            try:
                def _probe_fn(x: torch.Tensor) -> torch.Tensor:
                    return (torch.sigmoid(x) * F.silu(x)).sum(dim=-1, keepdim=True)

                compiled_probe = torch.compile(_probe_fn, mode=self.mode, fullgraph=False)
                probe_in = torch.ones((1, 16, 16), device=self.device, dtype=self.dtype)
                out_probe = compiled_probe(probe_in)
                if self._is_cuda:
                    torch.cuda.synchronize(self.device)
                del out_probe, probe_in, compiled_probe
                self._compiled_fns[budgets[0]] = torch.compile(
                    lambda k=budgets[0]: self._run_full_fixed_step(k),
                    mode=self.mode,
                    fullgraph=False,
                )
                self._compiled_fns[budgets[0]]()
                if self._is_cuda:
                    torch.cuda.synchronize(self.device)
                self.backend = "inductor"
                return
            except Exception:
                self._compiled_fns.clear()
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()

        # 2. Native CUDA Graph capture & replay (Windows RTX 3060 zero-overhead path)
        if self._is_cuda:
            try:
                for b in budgets:
                    k = max(1, min(int(b), self.connectome.config.max_think_steps))
                    self._ensure_full_graph(k)
                    if self.connectome.config.max_think_steps > 1:
                        self._ensure_post_graph(k)
                self.backend = "cuda_graph"
                return
            except Exception:
                self._pre_graphs.clear()
                self._post_graphs.clear()
                self._full_graphs.clear()

        # 3. Fallback: torch.compile(backend="cudagraphs")
        if hasattr(torch, "compile") and self._is_cuda:
            try:
                b0 = max(1, min(int(budgets[0]), self.connectome.config.max_think_steps))
                fn = torch.compile(
                    lambda k=b0: self._run_full_fixed_step(k),
                    backend="cudagraphs",
                    fullgraph=False,
                )
                fn()
                torch.cuda.synchronize(self.device)
                self._compiled_fns[b0] = fn
                self.backend = "compile_cudagraphs"
                return
            except Exception:
                self._compiled_fns.clear()
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()

        # 4. Eager static fallback
        self.backend = "eager"

    def _sync_input_state(self, input_ids: torch.Tensor, state: ConnectomeState) -> None:
        assert self._static_input_ids is not None
        assert self._static_pkt is not None
        assert self._static_expected is not None

        self._static_input_ids.copy_(input_ids)
        src_hippo = state.past_states.get("hippocampal_states") or []
        for dst, src in zip(self._static_hippo, src_hippo):
            if src is not None and src.data_ptr() != dst.data_ptr():
                dst.copy_(src.to(device=self.device, dtype=torch.float32))
        src_fast = state.past_states.get("fast_weights")
        if self._static_fast is not None and src_fast is not None:
            for dst, src in zip(self._static_fast, src_fast):
                if src is not None and src.data_ptr() != dst.data_ptr():
                    dst.copy_(src.to(device=self.device, dtype=torch.float32))

        pkt_srcs = (
            state.packet.surprise,
            state.packet.dopamine,
            state.packet.noradrenaline,
            state.packet.uncertainty,
            state.packet.cognitive_load,
            state.packet.meta_state,
        )
        for dst, src in zip(self._static_pkt, pkt_srcs):
            if src.data_ptr() != dst.data_ptr():
                dst.copy_(src.to(device=self.device, dtype=self.dtype))

        if state.expected_state.data_ptr() != self._static_expected.data_ptr():
            self._static_expected.copy_(state.expected_state.to(device=self.device, dtype=self.dtype))

    @torch.no_grad()
    def step(
        self,
        input_ids: torch.Tensor,
        state: Optional[ConnectomeState] = None,
        *,
        fixed_budget: Optional[int] = None,
        return_aux_metrics: bool = True,
    ) -> ConnectomeOutput:
        """Execute one O(1) single-token decode step using the compiled/CUDA-graphed runtime."""
        if input_ids.dim() != 2 or input_ids.size(1) != 1:
            raise ValueError(
                f"CompiledStepRunner.step expects shape [B, 1], got {tuple(input_ids.shape)}"
            )
        batch_size = int(input_ids.size(0))
        if batch_size != self._buf_batch_size:
            self._allocate_buffers(batch_size)

        was_training = self.connectome.training
        if was_training:
            self.connectome.eval()

        if state is None:
            state = self.connectome.init_brain_state(
                batch_size=batch_size, device=self.device, dtype=self.dtype
            )

        self._sync_input_state(input_ids, state)

        resolved_budget: Optional[int] = None
        if fixed_budget is not None:
            resolved_budget = max(1, min(int(fixed_budget), self.connectome.config.max_think_steps))
        elif self.connectome.config.max_think_steps == 1 or self.connectome.core.thinking_loop is None:
            resolved_budget = 1

        if self.backend == "cuda_graph":
            if resolved_budget is not None:
                self._ensure_full_graph(resolved_budget).replay()
                budget_used = resolved_budget
            else:
                self._ensure_pre_graph().replay()
                assert self._pre_budget_tensor is not None
                budget_used = max(
                    1,
                    min(int(self._pre_budget_tensor.item()), self.connectome.config.max_think_steps),
                )
                self._ensure_post_graph(budget_used).replay()
        elif self.backend in ("inductor", "compile_cudagraphs"):
            if resolved_budget is None:
                self._run_pre_into_buffers()
                assert self._pre_budget_tensor is not None
                budget_used = max(
                    1,
                    min(int(self._pre_budget_tensor.item()), self.connectome.config.max_think_steps),
                )
            else:
                budget_used = resolved_budget
            if budget_used not in self._compiled_fns:
                compile_backend = "inductor" if self.backend == "inductor" else "cudagraphs"
                kwargs = (
                    {"mode": self.mode, "fullgraph": False}
                    if compile_backend == "inductor"
                    else {"backend": "cudagraphs", "fullgraph": False}
                )
                self._compiled_fns[budget_used] = torch.compile(
                    lambda k=budget_used: self._run_full_fixed_step(k),
                    **kwargs,
                )
            self._compiled_fns[budget_used]()
        else:
            if resolved_budget is None:
                self._run_pre_into_buffers()
                assert self._pre_budget_tensor is not None
                budget_used = max(
                    1,
                    min(int(self._pre_budget_tensor.item()), self.connectome.config.max_think_steps),
                )
                self._run_post_into_static(budget_used)
            else:
                budget_used = resolved_budget
                self._run_full_fixed_step(budget_used)

        assert self._static_pkt is not None
        assert self._static_expected is not None
        assert self._static_logits is not None
        assert self._static_hidden is not None
        assert self._static_pred_loss is not None
        assert self._static_aux_vec is not None

        next_packet = SynapticPacket(
            surprise=self._static_pkt[0],
            dopamine=self._static_pkt[1],
            noradrenaline=self._static_pkt[2],
            uncertainty=self._static_pkt[3],
            cognitive_load=self._static_pkt[4],
            meta_state=self._static_pkt[5],
        )
        next_state = ConnectomeState(
            past_states={
                "hippocampal_states": self._static_hippo,
                "fast_weights": self._static_fast,
                "seq_len_seen": int(state.past_states.get("seq_len_seen", 0)) + 1,
            },
            packet=next_packet,
            expected_state=self._static_expected,
            last_thinking_budget=budget_used,
            step_count=state.step_count + 1,
        )

        if return_aux_metrics:
            vals = self._static_aux_vec.tolist()
            aux_metrics: dict[str, float] = {
                name: float(val) for name, val in zip(self._AUX_NAMES, vals)
            }
            aux_metrics["thinking_budget"] = float(budget_used)
            aux_metrics["rollback_count"] = 0.0
            aux_metrics["pushed_replay_slots"] = 0.0
            pred_loss_out = self._static_pred_loss.clone()
        else:
            aux_metrics = {"thinking_budget": float(budget_used)}
            pred_loss_out = self._static_pred_loss

        return ConnectomeOutput(
            logits=self._static_logits.clone(),
            hidden_states=self._static_hidden.clone(),
            state=next_state,
            predictive_loss=pred_loss_out,
            aux_metrics=aux_metrics,
            loss=None,
            lm_loss=None,
            ce_loss=None,
        )
