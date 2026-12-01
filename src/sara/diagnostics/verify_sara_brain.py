"""Full-scale RTX 3060 hardware & cognitive architecture verification for SaraConnectome (~351.4M)."""

from __future__ import annotations

import gc
import math
import argparse
from typing import Any, Optional

import torch

from sara.connectome import ConnectomeState, SaraConnectome
from sara.lobes import SleepCycleReport
from sara.core import SaraBrainConfig


def _unique_param_count(module: torch.nn.Module) -> int:
    seen_ptrs: set[int] = set()
    total = 0
    for param in module.parameters():
        ptr = param.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total += param.numel()
    return total


def _past_states_nbytes(past_states: dict[str, Any]) -> int:
    hippo_bytes = sum(
        t.numel() * t.element_size()
        for t in (past_states.get("hippocampal_states") or [])
        if t is not None
    )
    fast_bytes = sum(
        t.numel() * t.element_size()
        for t in (past_states.get("fast_weights") or [])
        if t is not None
    )
    return hippo_bytes + fast_bytes


def test_1_parameter_and_architecture_audit(connectome: SaraConnectome) -> dict[str, int]:
    print("\n[TEST 1] Tam Olcekli Parametre ve Mimari Butce Denetimi (~351.4M)")
    assert connectome.core.lm_head.weight.data_ptr() == connectome.core.embed_tokens.weight.data_ptr(), (
        "lm_head.weight must remain tied to embed_tokens.weight"
    )

    core_params = connectome.core.count_unique_parameters(trainable_only=False)
    bus_params = connectome.neuromodulator_bus.count_parameters(trainable_only=False)
    pred_params = connectome.predictive_cortex.count_parameters(trainable_only=False)
    meta_params = connectome.metacognitive_lobe.count_parameters(trainable_only=False)
    sleep_params = connectome.sleep_consolidator.count_parameters(trainable_only=False)
    clock_params = connectome.temporal_clock.count_parameters(trainable_only=False)
    shield_params = connectome.amygdala_shield.count_parameters(trainable_only=False)
    bg_params = connectome.basal_ganglia.count_parameters(trainable_only=False)
    curiosity_params = connectome.curiosity_engine.count_parameters(trainable_only=False)
    new_circuits_params = clock_params + shield_params + bg_params + curiosity_params
    gate_params = (
        _unique_param_count(connectome.plasticity_gate_proj)
        + _unique_param_count(connectome.seal_norm)
    )
    total_params = connectome.count_unique_parameters(trainable_only=False)

    assert core_params == 349_436_162, f"Expected 349,436,162 core params, got {core_params:,}"
    assert bus_params == 42_184, f"Expected 42,184 NeuromodulatorBus params, got {bus_params:,}"
    assert pred_params == 979_843, f"Expected 979,843 PredictiveCortexLobe params, got {pred_params:,}"
    assert meta_params == 249_004, f"Expected 249,004 MetacognitiveLobe params, got {meta_params:,}"
    assert sleep_params == 741_025, f"Expected 741,025 SleepConsolidatorLobe params, got {sleep_params:,}"
    assert clock_params < 100_000, f"Expected < 100,000 CircadianTemporalClock params, got {clock_params:,}"
    assert shield_params < 150_000, f"Expected < 150,000 AmygdalaHomeostaticShield params, got {shield_params:,}"
    assert bg_params < 450_000, f"Expected < 450,000 BasalGangliaLobe params, got {bg_params:,}"
    assert curiosity_params < 450_000, f"Expected < 450,000 IntrinsicCuriosityLobe params, got {curiosity_params:,}"
    assert new_circuits_params < 1_200_000, (
        f"Expected < 1,200,000 combined 4 new circuit params, got {new_circuits_params:,}"
    )
    assert total_params == (
        core_params + bus_params + pred_params + meta_params + sleep_params + new_circuits_params + gate_params
    )
    assert total_params < 355_000_000, f"Total params {total_params:,} >= 355,000,000"

    breakdown = {
        "core": core_params,
        "neuromodulator_bus": bus_params,
        "predictive_cortex": pred_params,
        "metacognitive_lobe": meta_params,
        "sleep_consolidator": sleep_params,
        "temporal_clock": clock_params,
        "amygdala_shield": shield_params,
        "basal_ganglia": bg_params,
        "curiosity_engine": curiosity_params,
        "new_4_circuits": new_circuits_params,
        "interface_gates": gate_params,
        "total": total_params,
    }
    print(f"  SaraBrainForCausalLM     : {core_params:>12,d} (tied embeddings OK)")
    print(f"  NeuromodulatorBus        : {bus_params:>12,d} (< 50,000)")
    print(f"  PredictiveCortexLobe     : {pred_params:>12,d} (< 1,200,000)")
    print(f"  MetacognitiveLobe        : {meta_params:>12,d} (< 300,000)")
    print(f"  SleepConsolidatorLobe    : {sleep_params:>12,d} (< 800,000)")
    print(f"  CircadianTemporalClock   : {clock_params:>12,d} (< 100,000)")
    print(f"  AmygdalaHomeostaticShield: {shield_params:>12,d} (< 150,000)")
    print(f"  BasalGangliaLobe         : {bg_params:>12,d} (< 450,000)")
    print(f"  IntrinsicCuriosityLobe   : {curiosity_params:>12,d} (< 450,000)")
    print(f"  4 Complementary Total    : {new_circuits_params:>12,d} (< 1,200,000)")
    print(f"  Connectome Gates         : {gate_params:>12,d}")
    print(f"  TOTAL SaraConnectome     : {total_params:>12,d} (< 355,000,000)")
    print("  PASS: Full-scale parameter audit and weight tying verified.")
    return breakdown


def test_2_o1_memory_and_vram_invariance(
    connectome: SaraConnectome,
    device: torch.device,
) -> dict[str, float]:
    print("\n[TEST 2] Kati O(1) Bellek ve VRAM Degismezligi (1 Token -> 4,096 Token)")
    connectome.eval()
    chunk_size = connectome.config.chunk_size
    vocab_size = connectome.config.vocab_size

    # Warmup CUDA allocator & kernels
    with torch.no_grad():
        w_state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
        w_ids = torch.randint(0, vocab_size, (1, chunk_size), device=device)
        w_out = connectome.forward_step(w_ids, state=w_state, enable_rollback=False)
        _ = connectome.forward_step(
            torch.randint(0, vocab_size, (1, 1), device=device),
            state=w_out.state,
            enable_rollback=False,
        )
        del w_state, w_ids, w_out
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()

    # Step 1: 1-token decode baseline at t = 1
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    baseline_past_b = _past_states_nbytes(state.past_states)
    baseline_pkt_b = state.packet.nbytes()
    baseline_exp_b = state.expected_state.numel() * state.expected_state.element_size()
    baseline_buf_b = connectome.sleep_consolidator.buffer_nbytes()
    baseline_total_b = connectome.total_state_nbytes(state)

    with torch.no_grad():
        tok1 = torch.randint(0, vocab_size, (1, 1), device=device)
        out1 = connectome.forward_step(tok1, state=state, enable_rollback=False)
        state = out1.state
        del tok1, out1
    torch.cuda.synchronize(device)
    peak_1tok_start_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    assert _past_states_nbytes(state.past_states) == baseline_past_b == 9 * 1024 * 1024
    assert state.packet.nbytes() == baseline_pkt_b
    assert connectome.sleep_consolidator.buffer_nbytes() == baseline_buf_b == 262_464
    assert connectome.total_state_nbytes(state) == baseline_total_b

    # Stream from token 1 -> 512 (ending on chunk boundary) and measure streaming peak VRAM
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    processed = 1
    with torch.no_grad():
        while processed < 512:
            cur_len = min(chunk_size, 512 - processed)
            chunk = torch.randint(0, vocab_size, (1, cur_len), device=device)
            out_c = connectome.forward_step(chunk, state=state, enable_rollback=False)
            state = out_c.state
            processed += cur_len
            del chunk, out_c
    torch.cuda.synchronize(device)
    peak_512_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    assert connectome.total_state_nbytes(state) == baseline_total_b

    # Continue streaming from 512 -> 4095 tokens
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        while processed < 4095:
            cur_len = min(chunk_size, 4095 - processed)
            chunk = torch.randint(0, vocab_size, (1, cur_len), device=device)
            out_c = connectome.forward_step(chunk, state=state, enable_rollback=False)
            state = out_c.state
            processed += cur_len
            del chunk, out_c
    torch.cuda.synchronize(device)
    peak_4095_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    # Measure 1-token decode step at t = 4096 after clearing transient chunk temporaries
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        tok4096 = torch.randint(0, vocab_size, (1, 1), device=device)
        out4096 = connectome.forward_step(tok4096, state=state, enable_rollback=False)
        state = out4096.state
        processed += 1
        del tok4096, out4096
    torch.cuda.synchronize(device)
    peak_1tok_end_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    end_past_b = _past_states_nbytes(state.past_states)
    end_pkt_b = state.packet.nbytes()
    end_exp_b = state.expected_state.numel() * state.expected_state.element_size()
    end_buf_b = connectome.sleep_consolidator.buffer_nbytes()
    end_total_b = connectome.total_state_nbytes(state)

    assert processed == 4096
    assert state.past_states["seq_len_seen"] == 4096
    assert end_past_b == baseline_past_b
    assert end_pkt_b == baseline_pkt_b
    assert end_exp_b == baseline_exp_b
    assert end_buf_b == baseline_buf_b
    assert end_total_b == baseline_total_b
    assert state.is_finite()

    delta_1tok_mb = abs(peak_1tok_end_mb - peak_1tok_start_mb)
    delta_stream_mb = abs(peak_4095_mb - peak_512_mb)
    assert delta_1tok_mb < 2.0, f"1-token peak VRAM delta (4096 vs 1) = {delta_1tok_mb:.3f} MB >= 2.0 MB"
    assert delta_stream_mb < 2.0, f"Streaming peak VRAM delta (4095 vs 512) = {delta_stream_mb:.3f} MB >= 2.0 MB"

    print(
        f"  O(1) State Footprint : {end_total_b:,} B ({end_total_b / (1024.0 * 1024.0):.4f} MB) | "
        f"past_states={end_past_b / (1024.0 * 1024.0):.2f} MB | "
        f"packet={end_pkt_b} B | exp={end_exp_b} B | sleep_buf={end_buf_b:,} B (0 B delta)"
    )
    print(
        f"  1-Token Peak VRAM    : t=1 -> {peak_1tok_start_mb:.2f} MB | t=4096 -> {peak_1tok_end_mb:.2f} MB "
        f"(delta={delta_1tok_mb:.3f} MB)"
    )
    print(
        f"  Stream Peak VRAM     : T=512 -> {peak_512_mb:.2f} MB | T=4096 -> {peak_4095_mb:.2f} MB "
        f"(delta={delta_stream_mb:.3f} MB)"
    )
    print("  PASS: Strict O(1) memory and < 2.0 MB peak VRAM delta verified across 4,096 tokens.")

    del state
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "total_state_bytes": float(end_total_b),
        "sleep_buffer_bytes": float(end_buf_b),
        "peak_1tok_start_mb": peak_1tok_start_mb,
        "peak_1tok_end_mb": peak_1tok_end_mb,
        "peak_stream_4096_mb": peak_4095_mb,
        "delta_1tok_mb": delta_1tok_mb,
        "delta_stream_mb": delta_stream_mb,
    }


def test_3_dynamic_surprise_escalation(
    connectome: SaraConnectome,
    device: torch.device,
) -> None:
    print("\n[TEST 3] Surpriz Odakli Dinamik Bilissel Eskalasyon (Refleks vs Derin Dusunme)")
    connectome.eval()
    d_model = connectome.config.d_model

    base_vec = torch.randn(1, 1, d_model, device=device, dtype=torch.bfloat16)
    calm_embeds = base_vec.expand(1, 32, d_model).clone()
    calm_state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    calm_state.expected_state.copy_(base_vec.squeeze(1))

    chaos_embeds = (-base_vec + 2.5 * torch.randn(1, 32, d_model, device=device, dtype=torch.bfloat16))
    chaos_state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    chaos_state.expected_state.copy_(base_vec.squeeze(1))
    chaos_state.past_states["hippocampal_states"] = [
        torch.full_like(s, 5.0) for s in chaos_state.past_states["hippocampal_states"]
    ]

    with torch.no_grad():
        out_reflex = connectome.forward_step(
            inputs_embeds=calm_embeds,
            state=calm_state,
            enable_rollback=False,
        )
        out_deep = connectome.forward_step(
            inputs_embeds=chaos_embeds,
            state=chaos_state,
            enable_rollback=False,
        )

    reflex_budget = out_reflex.state.last_thinking_budget
    deep_budget = out_deep.state.last_thinking_budget
    reflex_steps = out_reflex.aux_metrics["avg_think_steps"]
    deep_steps = out_deep.aux_metrics["avg_think_steps"]

    assert reflex_budget == 1, f"Expected reflex budget == 1, got {reflex_budget}"
    assert reflex_steps == 1.0, f"Expected avg_think_steps == 1.0 in reflex mode, got {reflex_steps}"
    assert 2 <= deep_budget <= connectome.config.max_think_steps, (
        f"Expected escalated budget in [2, {connectome.config.max_think_steps}], got {deep_budget}"
    )
    assert deep_steps > 1.0, f"Expected multi-step PrefrontalThinkingLoop > 1.0, got {deep_steps}"
    assert out_deep.aux_metrics["surprise"] > out_reflex.aux_metrics["surprise"]

    print(
        f"  Reflex Mode : surprise={out_reflex.aux_metrics['surprise']:.4f} | "
        f"budget={reflex_budget} | avg_think_steps={reflex_steps:.2f}"
    )
    print(
        f"  Deep Mode   : surprise={out_deep.aux_metrics['surprise']:.4f} | "
        f"budget={deep_budget} | avg_think_steps={deep_steps:.2f}"
    )
    print("  PASS: Reflex (1 step) vs escalated multi-step thinking (2..8) verified.")

    del calm_embeds, chaos_embeds, calm_state, chaos_state, out_reflex, out_deep
    gc.collect()
    torch.cuda.empty_cache()


def test_4_autonomous_neuromodulator_chemistry_and_sealing(
    connectome: SaraConnectome,
    device: torch.device,
) -> None:
    print("\n[TEST 4] Otonom Noromodulator Kimya ve Hipokampal Muhurleme Tepkisi")
    connectome.eval()
    d_model = connectome.config.d_model
    verifier_bias = connectome.core.verifier_head.net[2].bias
    orig_bias = verifier_bias.detach().clone()

    base_vec = torch.randn(1, 1, d_model, device=device, dtype=torch.bfloat16)
    embeds_calm = base_vec.expand(1, 24, d_model).clone()
    embeds_err = (-base_vec + 2.0 * torch.randn(1, 24, d_model, device=device, dtype=torch.bfloat16))

    state_low = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    state_low.expected_state.copy_(base_vec.squeeze(1))
    state_low.past_states["hippocampal_states"] = [
        torch.full_like(s, 4.0) for s in state_low.past_states["hippocampal_states"]
    ]

    state_high = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    state_high.expected_state.copy_(base_vec.squeeze(1))

    try:
        with torch.no_grad():
            # Low verifier confidence -> noradrenaline spike & fast-weight loosening
            verifier_bias.fill_(-3.5)
            out_low = connectome.forward_step(
                inputs_embeds=embeds_err,
                state=state_low,
                enable_rollback=False,
            )
            scales_low = connectome.neuromodulator_bus.compute_plasticity_scales(out_low.state.packet)

            # High verifier confidence -> dopamine gate opens & hippocampal sealing triggers
            verifier_bias.fill_(3.5)
            out_high = connectome.forward_step(
                inputs_embeds=embeds_calm,
                state=state_high,
                enable_rollback=False,
            )
            scales_high = connectome.neuromodulator_bus.compute_plasticity_scales(out_high.state.packet)
    finally:
        with torch.no_grad():
            verifier_bias.copy_(orig_bias)

    nora_low = out_low.aux_metrics["noradrenaline"]
    nora_high = out_high.aux_metrics["noradrenaline"]
    dopa_low = out_low.aux_metrics["dopamine"]
    dopa_high = out_high.aux_metrics["dopamine"]
    loosen_low = float(scales_low["fast_weight_loosening"].float().item())
    loosen_high = float(scales_high["fast_weight_loosening"].float().item())
    explore_low = float(scales_low["exploration_scale"].float().item())
    explore_high = float(scales_high["exploration_scale"].float().item())

    assert nora_low > nora_high, f"Expected noradrenaline higher on error ({nora_low} <= {nora_high})"
    assert loosen_low > loosen_high, (
        f"Expected fast_weight_loosening higher on error ({loosen_low} <= {loosen_high})"
    )
    assert explore_low > explore_high, (
        f"Expected exploration_scale higher on error ({explore_low} <= {explore_high})"
    )
    assert dopa_high > dopa_low, f"Expected dopamine higher on verified confidence ({dopa_high} <= {dopa_low})"
    assert dopa_high >= connectome.dopamine_seal_threshold, (
        f"Expected dopamine >= {connectome.dopamine_seal_threshold}, got {dopa_high}"
    )
    assert out_high.aux_metrics["dopamine_sealed"] == 1.0
    assert out_low.aux_metrics["dopamine_sealed"] == 0.0

    print(
        f"  Low Confidence  : verifier={out_low.aux_metrics['verifier_score']:.4f} | "
        f"nora={nora_low:.4f} | loosen={loosen_low:.4f} | explore={explore_low:.4f} | "
        f"dopa={dopa_low:.4f} | sealed={out_low.aux_metrics['dopamine_sealed']:.0f}"
    )
    print(
        f"  High Confidence : verifier={out_high.aux_metrics['verifier_score']:.4f} | "
        f"nora={nora_high:.4f} | loosen={loosen_high:.4f} | explore={explore_high:.4f} | "
        f"dopa={dopa_high:.4f} | sealed={out_high.aux_metrics['dopamine_sealed']:.0f}"
    )
    print("  PASS: Noradrenaline loosening and dopamine hippocampal sealing verified.")

    del embeds_calm, embeds_err, state_low, state_high, out_low, out_high
    gc.collect()
    torch.cuda.empty_cache()


def test_5_offline_episodic_sleep_consolidation(
    connectome: SaraConnectome,
    device: torch.device,
) -> None:
    print("\n[TEST 5] Cevrimdisi Epizodik Uyku Konsolidasyonu")
    # Reset buffer to deterministic empty state, then push 32 high-surprise episodes
    with torch.no_grad():
        connectome.sleep_consolidator.episodic_replay_buffer.zero_()
        connectome.sleep_consolidator.replay_surprises.zero_()
        connectome.sleep_consolidator.replay_valid_mask.zero_()

    expected_buf_bytes = 64 * connectome.config.d_model * 4 + 64 * 4 + 64
    assert connectome.sleep_consolidator.buffer_nbytes() == expected_buf_bytes == 262_464

    total_pushed = 0
    for batch_idx in range(8):
        h_ep = torch.randn(4, 16, connectome.config.d_model, device=device, dtype=torch.bfloat16)
        s_ep = torch.linspace(0.55, 0.95, steps=4, device=device)
        total_pushed += connectome.sleep_consolidator.push_high_surprise(
            h_ep,
            s_ep,
            surprise_threshold=0.45,
        )
    assert total_pushed == 32
    assert connectome.sleep_consolidator.buffer_nbytes() == 262_464

    report: SleepCycleReport = connectome.trigger_sleep_consolidation(
        optimizer=None,
        lr_scale=0.05,
        replay_batch_size=16,
    )
    assert report.replayed_slots == 16
    assert report.mean_surprise_after < report.mean_surprise_before
    assert math.isfinite(report.consolidation_delta_norm) and report.consolidation_delta_norm > 0.0
    assert connectome.sleep_consolidator.buffer_nbytes() == 262_464

    for name, param in connectome.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite parameter after sleep cycle: {name}"

    print(
        f"  replayed_slots={report.replayed_slots} | occupancy={report.buffer_occupancy}/64 | "
        f"surprise: {report.mean_surprise_before:.4f} -> {report.mean_surprise_after:.4f} | "
        f"delta_norm={report.consolidation_delta_norm:.6f} | buffer={connectome.sleep_consolidator.buffer_nbytes():,} B"
    )
    print("  PASS: Offline sleep replay reduced surprise priority with zero NaN/Inf and fixed 262,464 B buffer.")

    gc.collect()
    torch.cuda.empty_cache()


def test_6_tabula_rasa_training_step_and_generation(
    connectome: SaraConnectome,
    device: torch.device,
) -> dict[str, float]:
    print("\n[TEST 6] Verisiz (Tabula Rasa) Uctan Uca Egitim Adimi & generate_with_thinking")
    vocab_size = connectome.config.vocab_size

    # Prime 1 detached context step so past_states & meta_state are populated
    connectome.eval()
    with torch.no_grad():
        ctx_ids = torch.randint(0, vocab_size, (1, 32), device=device)
        ctx_out = connectome.forward_step(ctx_ids, allow_replay_push=False)
        ctx_state: ConnectomeState = ctx_out.state.detach()
        del ctx_ids, ctx_out

    # Full training step (lm_loss + aux_pred_weight * predictive_loss -> backward -> CPU-offloaded AdamW)
    connectome.train()
    connectome.zero_grad(set_to_none=True)

    train_ids = torch.randint(0, vocab_size, (1, 64), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        train_out = connectome.forward_step(
            train_ids,
            state=ctx_state,
            labels=train_ids,
            aux_pred_weight=0.1,
            allow_replay_push=False,
        )

    assert train_out.lm_loss is not None and torch.isfinite(train_out.lm_loss)
    assert torch.isfinite(train_out.predictive_loss)
    assert train_out.loss is not None and torch.isfinite(train_out.loss)

    train_out.loss.backward()

    nan_grads = 0
    inf_grads = 0
    group_norms: dict[str, float] = {
        "core": 0.0,
        "neuromodulator_bus": 0.0,
        "predictive_cortex": 0.0,
        "metacognitive_lobe": 0.0,
        "temporal_clock": 0.0,
        "amygdala_shield": 0.0,
        "basal_ganglia": 0.0,
        "curiosity_engine": 0.0,
        "interface_gates": 0.0,
    }

    for name, param in connectome.named_parameters():
        if param.grad is None:
            continue
        if torch.isnan(param.grad).any():
            nan_grads += 1
        if torch.isinf(param.grad).any():
            inf_grads += 1
        g_norm_sq = float(param.grad.detach().float().pow(2).sum().item())
        if name.startswith("core."):
            group_norms["core"] += g_norm_sq
        elif name.startswith("neuromodulator_bus."):
            group_norms["neuromodulator_bus"] += g_norm_sq
        elif name.startswith("predictive_cortex."):
            group_norms["predictive_cortex"] += g_norm_sq
        elif name.startswith("metacognitive_lobe."):
            group_norms["metacognitive_lobe"] += g_norm_sq
        elif name.startswith("temporal_clock."):
            group_norms["temporal_clock"] += g_norm_sq
        elif name.startswith("amygdala_shield."):
            group_norms["amygdala_shield"] += g_norm_sq
        elif name.startswith("basal_ganglia."):
            group_norms["basal_ganglia"] += g_norm_sq
        elif name.startswith("curiosity_engine."):
            group_norms["curiosity_engine"] += g_norm_sq
        elif name.startswith("plasticity_gate_proj.") or name.startswith("seal_norm."):
            group_norms["interface_gates"] += g_norm_sq

    assert nan_grads == 0 and inf_grads == 0, f"Detected NaN={nan_grads}, Inf={inf_grads} grads"
    for grp_name, sq_sum in group_norms.items():
        grp_norm = math.sqrt(sq_sum)
        assert grp_norm > 0.0, f"Parameter group {grp_name} received zero gradient norm!"
        group_norms[grp_name] = grp_norm

    # CPU-offloaded AdamW optimizer step matching train_mag1.py --cpu-offload
    model_params = list(connectome.parameters())
    master_params = [
        p.detach().to(device="cpu", dtype=torch.float32).requires_grad_(True)
        for p in model_params
    ]
    for p_gpu, p_cpu in zip(model_params, master_params):
        p_cpu.grad = (
            p_gpu.grad.detach().to(device="cpu", dtype=torch.float32)
            if p_gpu.grad is not None
            else None
        )
    connectome.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(master_params, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
    total_grad_norm = float(torch.nn.utils.clip_grad_norm_(master_params, max_norm=1.0).item())
    optimizer.step()
    with torch.no_grad():
        for p_gpu, p_cpu in zip(model_params, master_params):
            p_gpu.data.copy_(p_cpu.data)
            p_cpu.grad = None
    del optimizer, master_params, train_ids, ctx_state

    for name, param in connectome.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite parameter after AdamW step: {name}"

    train_peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    print(
        f"  Train Step Losses : total={train_out.loss.item():.4f} "
        f"(lm={train_out.lm_loss.item():.4f}, pred={train_out.predictive_loss.item():.4f}) | "
        f"clipped_grad_norm={total_grad_norm:.4f} | NaN=0 | Inf=0"
    )
    print(
        f"  Group Grad Norms  : core={group_norms['core']:.4f} | "
        f"bus={group_norms['neuromodulator_bus']:.4f} | "
        f"pred={group_norms['predictive_cortex']:.4f} | "
        f"metacog={group_norms['metacognitive_lobe']:.4f} | "
        f"clock={group_norms['temporal_clock']:.4f} | "
        f"shield={group_norms['amygdala_shield']:.4f} | "
        f"bg={group_norms['basal_ganglia']:.4f} | "
        f"curiosity={group_norms['curiosity_engine']:.4f} | "
        f"gates={group_norms['interface_gates']:.4f}"
    )

    # Multi-step generate_with_thinking smoke test
    connectome.eval()
    prompt_ids = torch.randint(0, vocab_size, (1, 16), device=device)
    gen_out = connectome.generate_with_thinking(
        prompt_ids,
        max_new_tokens=8,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=99999,
        enable_rollback=True,
        sleep_every_tokens=4,
    )
    assert gen_out["generated_ids"].size(1) == 8
    assert gen_out["brain_state"].is_finite()
    assert len(gen_out["thinking_budgets"]) >= 8
    assert len(gen_out["sleep_reports"]) == 2
    assert connectome.total_state_nbytes(gen_out["brain_state"]) == 9_701_770

    print(
        f"  Generation Smoke  : generated={gen_out['generated_ids'].size(1)} tokens | "
        f"budgets={gen_out['thinking_budgets']} | sleep_cycles={len(gen_out['sleep_reports'])} | "
        f"peak_VRAM={gen_out['peak_vram_mb']:.2f} MB"
    )
    print("  PASS: Tabula-rasa training step and generate_with_thinking completed cleanly.")

    del train_out, prompt_ids, gen_out
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "train_peak_vram_mb": train_peak_vram_mb,
        **group_norms,
    }


def test_7_complementary_four_circuits(
    connectome: SaraConnectome,
    device: torch.device,
) -> None:
    print("\n[TEST 7] 4 Tamamlayici Beyin Devresi Dogrulamasi (Clock, Shield, BasalGanglia, Curiosity)")
    connectome.eval()
    d_model = connectome.config.d_model

    # (a) CircadianTemporalClock: monotonic biological trace decay across delta_t
    st_t = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    st_t.packet.surprise.fill_(0.9)
    st_t.past_states["fast_weights"] = [
        torch.ones_like(w) for w in st_t.past_states["fast_weights"]
    ]
    with torch.no_grad():
        c0 = connectome.temporal_clock(0.0, packet=st_t.packet)
        c1h = connectome.temporal_clock(3600.0, packet=st_t.packet)
        decayed_fast, decayed_pkt = connectome.temporal_clock.apply_temporal_decay(
            st_t.past_states["fast_weights"], st_t.packet, c1h
        )
    assert abs(float(c0.fast_weight_decay.item()) - 1.0) < 1e-5
    assert 0.0 < float(c1h.fast_weight_decay.item()) < float(c0.fast_weight_decay.item())
    assert float(decayed_fast[0].mean().item()) < 1.0
    assert float(decayed_pkt.surprise.item()) < 0.9

    # (b) AmygdalaHomeostaticShield: activation spike + false dopamine loop -> brake & sealing lock
    threat_embeds = torch.full((1, 8, d_model), 60.0, device=device, dtype=torch.bfloat16)
    threat_state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    threat_state.packet.dopamine.fill_(0.95)
    threat_state.packet.surprise.fill_(0.90)
    with torch.no_grad():
        shield_out = connectome.forward_step(
            inputs_embeds=threat_embeds,
            state=threat_state,
            enable_rollback=False,
        )
    assert shield_out.emergency_brake is not None
    assert float(shield_out.emergency_brake.mean().item()) >= connectome.amygdala_shield.brake_threshold
    assert shield_out.aux_metrics["dopamine_sealed"] == 0.0
    assert shield_out.state.is_finite()

    # (c) BasalGangliaLobe: 4-action policy & external reward feedback
    assert shield_out.action_probs is not None
    assert shield_out.action_probs.shape == (1, 4)
    assert abs(float(shield_out.action_probs.sum().item()) - 1.0) < 1e-4
    assert 0 <= int(shield_out.selected_action.item()) < 4
    fb_pos = connectome.ingest_external_feedback(st_t, external_reward=2.0)
    fb_neg = connectome.ingest_external_feedback(st_t, external_reward=-2.0)
    assert float(fb_pos.packet.dopamine.item()) > float(fb_neg.packet.dopamine.item())
    assert float(fb_neg.packet.noradrenaline.item()) > float(fb_pos.packet.noradrenaline.item())

    # (d) IntrinsicCuriosityLobe + SleepConsolidatorLobe self-learning phase
    cycle_res = connectome.run_curiosity_sleep_phase(st_t, num_challenges=4, run_sleep=True)
    cur_out = cycle_res["curiosity_output"]
    sleep_rep = cycle_res["sleep_report"]
    assert cur_out.curiosity_prompt_embeds.shape == (4, d_model)
    assert torch.isfinite(cur_out.curiosity_prompt_embeds).all()
    assert 0.0 <= float(cur_out.intrinsic_reward.min().item()) <= float(cur_out.intrinsic_reward.max().item()) <= 1.0
    assert sleep_rep.replayed_slots > 0
    assert connectome.sleep_consolidator.buffer_nbytes() == 262_464

    print(
        f"  Clock(0s->3600s): decay={c1h.fast_weight_decay.item():.4f} | "
        f"Shield Brake={shield_out.aux_metrics['emergency_brake']:.4f} | "
        f"BG Action={int(shield_out.selected_action.item())} | "
        f"Curiosity Reward={cur_out.intrinsic_reward.mean().item():.4f} | "
        f"Sleep Replayed={sleep_rep.replayed_slots}"
    )
    print("  PASS: All 4 complementary circuits verified on full-scale SaraConnectome.")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for SaraConnectome hardware/CPU verification."""
    parser = argparse.ArgumentParser(
        description="Verify SaraConnectome architecture, O(1) memory, and cognitive circuits."
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Execution device (default: auto; falls back to CPU when CUDA is unavailable).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args(argv)


def test_cpu_architecture_and_cognitive_smoke(device: torch.device) -> dict[str, Any]:
    """Run compact O(1) memory, surprise escalation, chemistry, sleep, and 4-circuit checks on CPU."""
    print("\n[CPU SMOKE] Compact O(1) Memory, Surprise Escalation, Chemistry, Sleep & 4 Circuits")
    compact_cfg = SaraBrainConfig(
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
        use_fast_weights=True,
        use_thinking_loop=True,
    )
    connectome = SaraConnectome(config=compact_cfg, dopamine_seal_threshold=0.0).to(device=device).eval()

    # 1. O(1) state footprint invariance across multi-chunk streaming
    state = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    baseline_total_b = connectome.total_state_nbytes(state)
    baseline_buf_b = connectome.sleep_consolidator.buffer_nbytes()
    with torch.no_grad():
        for step_len in (64, 64, 1):
            toks = torch.randint(0, compact_cfg.vocab_size, (1, step_len), device=device)
            out = connectome.forward_step(toks, state=state, enable_rollback=False)
            state = out.state
    assert connectome.total_state_nbytes(state) == baseline_total_b
    assert connectome.sleep_consolidator.buffer_nbytes() == baseline_buf_b
    assert state.is_finite()

    # 2. Dynamic surprise escalation (calm reflex vs chaotic multi-step)
    base_vec = torch.randn(1, 1, compact_cfg.d_model, device=device)
    calm_embeds = base_vec.expand(1, 16, compact_cfg.d_model).clone()
    calm_state = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    calm_state.expected_state.copy_(base_vec.squeeze(1))

    chaos_embeds = -base_vec + 2.5 * torch.randn(1, 16, compact_cfg.d_model, device=device)
    chaos_state = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    chaos_state.expected_state.copy_(base_vec.squeeze(1))
    chaos_state.past_states["hippocampal_states"] = [
        torch.full_like(s, 5.0) for s in chaos_state.past_states["hippocampal_states"]
    ]
    with torch.no_grad():
        out_calm = connectome.forward_step(inputs_embeds=calm_embeds, state=calm_state, enable_rollback=False)
        out_chaos = connectome.forward_step(inputs_embeds=chaos_embeds, state=chaos_state, enable_rollback=False)
    assert out_calm.state.last_thinking_budget == 1
    assert 2 <= out_chaos.state.last_thinking_budget <= compact_cfg.max_think_steps
    assert out_chaos.aux_metrics["surprise"] > out_calm.aux_metrics["surprise"]
    assert out_calm.aux_metrics["dopamine_sealed"] == 1.0

    # 3. Complementary circuits: Clock, Shield, BasalGanglia, Curiosity + Sleep
    st_t = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    st_t.packet.surprise.fill_(0.9)
    with torch.no_grad():
        c0 = connectome.temporal_clock(0.0, packet=st_t.packet)
        c1h = connectome.temporal_clock(3600.0, packet=st_t.packet)
    assert 0.0 < float(c1h.fast_weight_decay.item()) < float(c0.fast_weight_decay.item())

    threat_embeds = torch.full((1, 8, compact_cfg.d_model), 60.0, device=device)
    threat_state = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    threat_state.packet.dopamine.fill_(0.95)
    threat_state.packet.surprise.fill_(0.90)
    with torch.no_grad():
        shield_out = connectome.forward_step(inputs_embeds=threat_embeds, state=threat_state, enable_rollback=False)
    assert shield_out.emergency_brake is not None
    assert float(shield_out.emergency_brake.mean().item()) >= connectome.amygdala_shield.brake_threshold
    assert shield_out.aux_metrics["dopamine_sealed"] == 0.0
    assert shield_out.action_probs is not None and shield_out.action_probs.shape == (1, 4)

    cycle_res = connectome.run_curiosity_sleep_phase(st_t, num_challenges=4, run_sleep=True)
    sleep_rep: SleepCycleReport = cycle_res["sleep_report"]
    assert sleep_rep.replayed_slots > 0
    assert sleep_rep.mean_surprise_after < sleep_rep.mean_surprise_before

    # 4. Autoregressive generate_with_thinking
    prompt_ids = torch.randint(0, compact_cfg.vocab_size, (1, 8), device=device)
    gen_out = connectome.generate_with_thinking(
        prompt_ids,
        max_new_tokens=4,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=99999,
        enable_rollback=True,
    )
    assert gen_out["generated_ids"].size(1) == 4
    assert gen_out["brain_state"].is_finite()

    print(
        f"  Compact O(1) State : {baseline_total_b:,} B (sleep_buf={baseline_buf_b:,} B)\n"
        f"  Escalation         : calm_budget={out_calm.state.last_thinking_budget} -> chaos_budget={out_chaos.state.last_thinking_budget}\n"
        f"  Clock / Shield / BG: decay={c1h.fast_weight_decay.item():.4f} | brake={shield_out.aux_metrics['emergency_brake']:.4f} | action={int(shield_out.selected_action.item())}\n"
        f"  Sleep & Gen        : replayed={sleep_rep.replayed_slots} | generated={gen_out['generated_ids'].size(1)} tokens"
    )
    print("  PASS: CPU O(1) state, escalation, chemistry, sleep, 4 circuits, and generation verified.")
    return {
        "compact_state_bytes": baseline_total_b,
        "sleep_buffer_bytes": baseline_buf_b,
        "replayed_slots": sleep_rep.replayed_slots,
    }


def main(argv: Optional[list[str]] = None) -> int:
    """Run full CUDA verification when GPU is available, or CPU architecture + smoke verification."""
    args = parse_args(argv)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but CUDA is unavailable.")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        print("=" * 78)
        print(f"SARA-BRAIN FULL-SCALE HARDWARE VERIFICATION | {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
        print("=" * 78)

        config = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=True)
        connectome = SaraConnectome(config=config).to(device=device, dtype=torch.bfloat16)

        param_summary = test_1_parameter_and_architecture_audit(connectome)
        mem_summary = test_2_o1_memory_and_vram_invariance(connectome, device)
        test_3_dynamic_surprise_escalation(connectome, device)
        test_4_autonomous_neuromodulator_chemistry_and_sealing(connectome, device)
        test_5_offline_episodic_sleep_consolidation(connectome, device)
        train_summary = test_6_tabula_rasa_training_step_and_generation(connectome, device)
        test_7_complementary_four_circuits(connectome, device)

        print("\n" + "=" * 78)
        print("FINAL HARDWARE & COGNITIVE READINESS SUMMARY")
        print("=" * 78)
        print(f"  Total Unique Parameters : {param_summary['total']:,} (< 355,000,000)")
        print(f"  4 Complementary Circuits: {param_summary['new_4_circuits']:,} (< 1,200,000)")
        print(f"  Fixed O(1) State Bytes  : {int(mem_summary['total_state_bytes']):,} B ({mem_summary['total_state_bytes'] / (1024.0 * 1024.0):.4f} MB)")
        print(f"  Fixed Sleep Buffer      : {int(mem_summary['sleep_buffer_bytes']):,} B (64 slots)")
        print(f"  Stream Peak VRAM (4096) : {mem_summary['peak_stream_4096_mb']:.2f} MB (delta={mem_summary['delta_stream_mb']:.3f} MB)")
        print(f"  Train Step Peak VRAM    : {train_summary['train_peak_vram_mb']:.2f} MB")
        print("  ALL 7 FULL-SCALE HARDWARE & COGNITIVE VERIFICATION TESTS PASSED.")
        return 0

    print("=" * 78)
    print(f"SARA-BRAIN CPU ARCHITECTURE & COGNITIVE VERIFICATION | PyTorch {torch.__version__}")
    print("=" * 78)
    config = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=True)
    connectome = SaraConnectome(config=config)
    param_summary = test_1_parameter_and_architecture_audit(connectome)
    full_state = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    full_state_bytes = connectome.total_state_nbytes(full_state)
    full_sleep_bytes = connectome.sleep_consolidator.buffer_nbytes()
    del full_state, connectome
    gc.collect()

    test_cpu_architecture_and_cognitive_smoke(device)

    print("\n" + "=" * 78)
    print("FINAL CPU ARCHITECTURE & COGNITIVE READINESS SUMMARY")
    print("=" * 78)
    print(f"  Total Unique Parameters : {param_summary['total']:,} (< 355,000,000)")
    print(f"  4 Complementary Circuits: {param_summary['new_4_circuits']:,} (< 1,200,000)")
    print(f"  Full-Scale O(1) State   : {full_state_bytes:,} B ({full_state_bytes / (1024.0 * 1024.0):.4f} MB)")
    print(f"  Full-Scale Sleep Buffer : {full_sleep_bytes:,} B (64 slots)")
    print("  CPU PARAMETER AUDIT & COGNITIVE SMOKE VERIFICATION PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
