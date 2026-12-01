"""Comprehensive unit and integration tests for the 4 complementary brain circuits."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sara.connectome import ConnectomeOutput, ConnectomeState, SaraConnectome
from sara.lobes import (
    BasalGangliaLobe,
    CognitiveAction,
    CuriosityOutput,
    IntrinsicCuriosityLobe,
    SleepConsolidatorLobe,
)
from sara.nervous_system import (
    AmygdalaHomeostaticShield,
    CircadianTemporalClock,
    NeuromodulatorBus,
    SynapticPacket,
)
from sara.core import SaraBrainConfig


def _compact_config() -> SaraBrainConfig:
    return SaraBrainConfig(
        vocab_size=1024,
        d_model=256,
        n_layers=2,
        n_heads=4,
        head_dim=64,
        state_dim=32,
        ffn_hidden_dim=512,
        gate_rank=128,
        chunk_size=64,
        scan_chunk_size=16,
        fast_bottleneck_dim=64,
        fast_key_dim=32,
        fast_val_dim=64,
        think_start_layer=1,
        max_think_steps=6,
        halting_hidden_dim=64,
        verifier_hidden_dim=128,
    )


def test_parameter_budgets_full_scale() -> None:
    """All 4 complementary circuits stay strictly within individual (<100K/150K/450K/450K) and combined (<1.2M) budgets."""
    cfg = SaraBrainConfig()
    bus = NeuromodulatorBus.from_sara_config(cfg, d_meta=32)
    clock = CircadianTemporalClock.from_sara_config(cfg, bus=bus)
    shield = AmygdalaHomeostaticShield.from_sara_config(cfg, bus=bus)
    bg = BasalGangliaLobe.from_sara_config(cfg, bus=bus)
    curiosity = IntrinsicCuriosityLobe.from_sara_config(cfg, bus=bus)

    p_clock = clock.count_parameters(trainable_only=False)
    p_shield = shield.count_parameters(trainable_only=False)
    p_bg = bg.count_parameters(trainable_only=False)
    p_cur = curiosity.count_parameters(trainable_only=False)

    assert p_clock < 100_000
    assert p_shield < 150_000
    assert p_bg < 450_000
    assert p_cur < 450_000
    assert (p_clock + p_shield + p_bg + p_cur) < 1_200_000

    connectome = SaraConnectome(config=cfg)
    assert connectome.count_unique_parameters(trainable_only=False) < 355_000_000


def test_circadian_temporal_clock_monotonic_decay_and_nan_safety() -> None:
    """CircadianTemporalClock preserves state at delta_t=0 and decays traces monotonically over long waits."""
    cfg = _compact_config()
    bus = NeuromodulatorBus.from_sara_config(cfg, d_meta=32)
    clock = CircadianTemporalClock.from_sara_config(cfg, bus=bus)

    pkt = bus.init_packet(2)
    pkt.surprise.fill_(0.85)
    pkt.noradrenaline.fill_(0.75)
    fast = [torch.ones(2, 4, 64, 32)]

    out_zero = clock(0.0, packet=pkt)
    out_short = clock(5.0, packet=pkt)
    out_long = clock(7200.0, packet=pkt)
    out_nan = clock(torch.tensor([[float("nan")], [float("inf")]]), packet=pkt)

    assert torch.allclose(out_zero.fast_weight_decay, torch.ones_like(out_zero.fast_weight_decay))
    assert torch.allclose(out_zero.packet_decay, torch.ones_like(out_zero.packet_decay))

    assert (0.0 < out_long.fast_weight_decay).all()
    assert (out_long.fast_weight_decay < out_short.fast_weight_decay).all()
    assert (out_short.fast_weight_decay < out_zero.fast_weight_decay).all()
    assert (0.0 < out_long.packet_decay).all()
    assert (out_long.packet_decay < out_short.packet_decay).all()

    assert torch.isfinite(out_nan.phase_vector).all()
    assert torch.isfinite(out_nan.fast_weight_decay).all()

    decayed_fast_0, decayed_pkt_0 = clock.apply_temporal_decay(fast, pkt, out_zero)
    decayed_fast_long, decayed_pkt_long = clock.apply_temporal_decay(fast, pkt, out_long)

    assert torch.allclose(decayed_fast_0[0], fast[0])
    assert torch.allclose(decayed_pkt_0.surprise, pkt.surprise)
    assert (decayed_fast_long[0] < fast[0]).all()
    assert (decayed_pkt_long.surprise < pkt.surprise).all()
    assert (decayed_pkt_long.noradrenaline < pkt.noradrenaline).all()


def test_amygdala_shield_spike_ood_dopamine_loop_and_reset() -> None:
    """AmygdalaHomeostaticShield stays calm on normal inputs and brakes/resets on spikes, OOD, false dopamine, or NaNs."""
    cfg = _compact_config()
    bus = NeuromodulatorBus.from_sara_config(cfg, d_meta=32)
    shield = AmygdalaHomeostaticShield.from_sara_config(cfg, bus=bus)

    # Establish calm baseline during training
    shield.train()
    calm_h = torch.randn(2, 8, cfg.d_model) * 0.5
    calm_pkt = bus.init_packet(2)
    calm_pkt.dopamine.fill_(0.8)
    calm_pkt.surprise.fill_(0.05)
    calm_pkt.uncertainty.fill_(0.10)
    calm_out = shield(calm_h, packet=calm_pkt)
    assert float(calm_out.emergency_brake.max().item()) < shield.brake_threshold
    assert float(calm_out.needs_homeostatic_reset.max().item()) == 0.0

    # Activation norm spike -> emergency brake fires
    shield.eval()
    spike_h = torch.full((2, 8, cfg.d_model), 55.0)
    spike_out = shield(spike_h, packet=calm_pkt, raw_signal=spike_h)
    assert float(spike_out.emergency_brake.min().item()) >= shield.brake_threshold

    # False-positive dopamine loop (high dopamine despite high surprise/uncertainty)
    loop_pkt = bus.init_packet(2)
    loop_pkt.dopamine.fill_(0.98)
    loop_pkt.surprise.fill_(0.95)
    loop_pkt.uncertainty.fill_(0.92)
    loop_out = shield(calm_h, packet=loop_pkt)
    assert float(loop_out.dopamine_loop_risk.min().item()) > 0.70
    assert float(loop_out.emergency_brake.min().item()) >= shield.brake_threshold

    # Non-finite input -> reset signal + homeostatic reset sanitization
    bad_h = torch.full((2, 8, cfg.d_model), float("nan"))
    nan_out = shield(torch.zeros_like(calm_h), packet=loop_pkt, raw_signal=bad_h)
    assert float(nan_out.needs_homeostatic_reset.min().item()) == 1.0
    assert float(nan_out.emergency_brake.min().item()) >= shield.brake_threshold

    past_states = {
        "hippocampal_states": [torch.full((2, 4, 64, 32), 999.0)],
        "fast_weights": [torch.full((2, 4, 64, 32), float("inf"))],
        "seq_len_seen": 10,
    }
    safe_past, safe_pkt, safe_exp = shield.apply_homeostatic_reset(
        past_states, loop_pkt, torch.full((2, cfg.d_model), float("inf")), nan_out
    )
    assert torch.isfinite(safe_past["hippocampal_states"][0]).all()
    assert torch.isfinite(safe_past["fast_weights"][0]).all()
    assert safe_pkt.is_finite()
    assert torch.isfinite(safe_exp).all()


def test_basal_ganglia_action_policy_and_external_feedback() -> None:
    """BasalGangliaLobe emits valid 4-action probabilities and modulates bus chemistry from external rewards."""
    cfg = _compact_config()
    bus = NeuromodulatorBus.from_sara_config(cfg, d_meta=32)
    bg = BasalGangliaLobe.from_sara_config(cfg, bus=bus).eval()
    hidden = torch.randn(1, 8, cfg.d_model) * 0.1

    # High uncertainty -> CONTINUE_THINKING
    pkt_uncertain = bus.init_packet(1)
    pkt_uncertain.uncertainty.fill_(0.95)
    pkt_uncertain.cognitive_load.fill_(0.90)
    pkt_uncertain.dopamine.fill_(0.20)
    out_think = bg(hidden, pkt_uncertain, state_saturation=0.05, threat_score=0.05)
    assert out_think.action_probs.shape == (1, 4)
    assert torch.allclose(out_think.action_probs.sum(dim=-1), torch.ones(1), atol=1e-5)
    assert int(out_think.selected_action.item()) == int(CognitiveAction.CONTINUE_THINKING)

    # High surprise + threat -> EXECUTE_VERIFICATION
    pkt_verify = bus.init_packet(1)
    pkt_verify.surprise.fill_(0.95)
    pkt_verify.noradrenaline.fill_(0.90)
    pkt_verify.dopamine.fill_(0.20)
    out_verify = bg(hidden, pkt_verify, state_saturation=0.10, threat_score=0.80)
    assert int(out_verify.selected_action.item()) == int(CognitiveAction.EXECUTE_VERIFICATION)

    # High dopamine + low uncertainty/surprise -> EMIT_RESPONSE
    pkt_emit = bus.init_packet(1)
    pkt_emit.dopamine.fill_(0.95)
    pkt_emit.uncertainty.fill_(0.05)
    pkt_emit.surprise.fill_(0.05)
    pkt_emit.noradrenaline.fill_(0.05)
    out_emit = bg(hidden, pkt_emit, state_saturation=0.05, threat_score=0.02)
    assert int(out_emit.selected_action.item()) == int(CognitiveAction.EMIT_RESPONSE)

    # High saturation -> TRIGGER_CONSOLIDATION
    pkt_sleep = bus.init_packet(1)
    pkt_sleep.dopamine.fill_(0.60)
    pkt_sleep.uncertainty.fill_(0.40)
    pkt_sleep.surprise.fill_(0.20)
    out_sleep = bg(hidden, pkt_sleep, state_saturation=0.98, threat_score=0.05)
    assert int(out_sleep.selected_action.item()) == int(CognitiveAction.TRIGGER_CONSOLIDATION)

    # External reward ingestion with and without bus
    pkt_base = bus.init_packet(2)
    pkt_pos = bg.ingest_external_feedback(pkt_base, 2.0, bus=bus, hidden_state=hidden.expand(2, 8, cfg.d_model))
    pkt_neg = bg.ingest_external_feedback(pkt_base, -2.0, bus=bus, hidden_state=hidden.expand(2, 8, cfg.d_model))
    assert (pkt_pos.dopamine > pkt_neg.dopamine).all()
    assert (pkt_neg.noradrenaline > pkt_pos.noradrenaline).all()

    pkt_pos_direct = bg.ingest_external_feedback(pkt_base, 1.5, bus=None)
    assert pkt_pos_direct.is_finite()
    assert (pkt_pos_direct.dopamine > pkt_base.dopamine).all()


def test_intrinsic_curiosity_and_sleep_consolidator_coupling() -> None:
    """IntrinsicCuriosityLobe targets high-uncertainty states and populates SleepConsolidatorLobe with O(1) bounds."""
    cfg = _compact_config()
    bus = NeuromodulatorBus.from_sara_config(cfg, d_meta=32)
    curiosity = IntrinsicCuriosityLobe.from_sara_config(cfg, bus=bus)
    sleep_lobe = SleepConsolidatorLobe.from_sara_config(cfg, max_slots=64)

    hidden = torch.randn(2, 8, cfg.d_model)
    out_low = curiosity(hidden, epistemic_uncertainty=0.05, surprise=0.05)
    out_high = curiosity(hidden, epistemic_uncertainty=0.90, surprise=0.80)

    assert isinstance(out_high, CuriosityOutput)
    assert out_high.curiosity_prompt_embeds.shape == (2, cfg.d_model)
    assert out_high.intrinsic_reward.shape == (2, 1)
    assert (out_high.intrinsic_reward > out_low.intrinsic_reward).all()
    assert (out_high.weakness_score > out_low.weakness_score).all()
    assert torch.isfinite(out_high.curiosity_loss)

    buf_before = sleep_lobe.buffer_nbytes()
    sleep_challenges = curiosity.synthesize_sleep_challenges(
        sleep_lobe, epistemic_uncertainty=0.85, surprise=0.80, batch_size=4, push_to_buffer=True
    )
    assert sleep_challenges.curiosity_prompt_embeds.shape == (4, cfg.d_model)
    assert sleep_lobe.replay_valid_mask.sum().item() == 4
    assert sleep_lobe.buffer_nbytes() == buf_before


def test_connectome_full_integration_gradients_o1_and_checkpoint() -> None:
    """SaraConnectome integrates all 4 new circuits end-to-end with gradients, O(1) state, and checkpoint compat."""
    torch.manual_seed(99)
    cfg = _compact_config()
    connectome = SaraConnectome(config=cfg)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    state = connectome.init_brain_state(2)
    with torch.no_grad():
        state = connectome.forward_step(input_ids, state=state, allow_replay_push=False).state.detach()

    # Full forward + backward step with non-zero delta_t and external_reward
    connectome.train()
    out = connectome.forward_step(
        input_ids,
        state=state,
        labels=input_ids,
        delta_t=12.0,
        external_reward=1.0,
        allow_replay_push=False,
    )
    assert isinstance(out, ConnectomeOutput)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.action_probs is not None and out.selected_action is not None
    assert out.emergency_brake is not None and out.intrinsic_reward is not None
    assert out.curiosity_prompt_embeds is not None

    out.loss.backward()
    for prefix in ("temporal_clock.", "amygdala_shield.", "basal_ganglia.", "curiosity_engine."):
        matching = [(n, p.grad) for n, p in connectome.named_parameters() if n.startswith(prefix)]
        assert matching
        for name, grad in matching:
            assert grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(grad).all(), f"Non-finite gradient for {name}"
            assert grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    # Verify amygdala brake locks hippocampal sealing and curiosity-sleep phase works cleanly
    connectome.eval()
    spike_embeds = torch.full((1, 8, cfg.d_model), 50.0)
    spike_state = connectome.init_brain_state(1)
    spike_state.packet.dopamine.fill_(0.95)
    spike_state.packet.surprise.fill_(0.90)
    with torch.no_grad():
        spike_out = connectome.forward_step(inputs_embeds=spike_embeds, state=spike_state, enable_rollback=False)
    assert float(spike_out.emergency_brake.item()) >= connectome.amygdala_shield.brake_threshold
    assert spike_out.aux_metrics["dopamine_sealed"] == 0.0

    # O(1) state byte invariance across multi-step decode
    s_cur = connectome.init_brain_state(1)
    base_bytes = connectome.total_state_nbytes(s_cur)
    with torch.no_grad():
        for step_i in range(6):
            step_out = connectome.forward_step(
                torch.randint(0, cfg.vocab_size, (1, 1)),
                state=s_cur,
                delta_t=float(step_i * 10),
                enable_rollback=False,
            )
            s_cur = step_out.state
            assert connectome.total_state_nbytes(s_cur) == base_bytes
            assert isinstance(s_cur, ConnectomeState)
            assert s_cur.is_finite()

    phase_res = connectome.run_curiosity_sleep_phase(s_cur, num_challenges=3, run_sleep=True)
    assert phase_res["sleep_report"].replayed_slots > 0

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Path(tmpdir) / "connectome_full.pt"
        connectome.save_connectome_checkpoint(ckpt, step=5)
        restored = SaraConnectome(config=cfg)
        info = restored.load_core_checkpoint(ckpt, strict=True)
        assert info["mode"] == "connectome"
        assert info["step"] == 5
