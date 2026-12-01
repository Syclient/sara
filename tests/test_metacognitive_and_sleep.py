"""Comprehensive tests for MetacognitiveLobe and SleepConsolidatorLobe on CPU and RTX 3060 CUDA."""

from __future__ import annotations

import gc

import pytest
import torch

from sara.lobes import (
    MetacognitiveLobe,
    MetacognitiveOutput,
    PredictiveCortexLobe,
    SleepConsolidatorLobe,
    SleepCycleReport,
)
from sara.nervous_system import NeuromodulatorBus, SynapticPacket
from sara.core import (
    HippocampalSelectiveCore,
    InternalVerifierHead,
    SaraBrainConfig,
    SynapticFastWeights,
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for GPU tests")
    return torch.device("cuda")


def test_parameter_budget_locks_and_auto_alignment() -> None:
    cfg = SaraBrainConfig()
    bus = NeuromodulatorBus.from_sara_config(cfg)

    meta_default = MetacognitiveLobe()
    meta_cfg = MetacognitiveLobe.from_sara_config(cfg, bus=bus)
    sleep_default = SleepConsolidatorLobe()
    sleep_cfg = SleepConsolidatorLobe.from_sara_config(cfg)

    assert meta_default.d_model == meta_cfg.d_model == cfg.d_model == 1024
    assert meta_default.d_meta == meta_cfg.d_meta == bus.d_meta == 32
    assert meta_default.eps == cfg.rms_norm_eps == 1e-6
    assert meta_default.verifier_threshold == cfg.verifier_threshold == 0.45

    assert sleep_default.d_model == sleep_cfg.d_model == cfg.d_model == 1024
    assert sleep_default.eps == cfg.rms_norm_eps == 1e-6
    assert sleep_default.max_slots == 64

    assert 0 < meta_cfg.count_parameters(trainable_only=False) < 300_000
    assert 0 < sleep_cfg.count_parameters(trainable_only=False) < 800_000

    for d_model in (256, 512, 1024, 2048):
        m = MetacognitiveLobe(d_model=d_model)
        s = SleepConsolidatorLobe(d_model=d_model)
        assert 0 < m.count_parameters(trainable_only=False) < 300_000
        assert 0 < s.count_parameters(trainable_only=False) < 800_000

    with pytest.raises(AssertionError, match="parameter budget exceeded"):
        MetacognitiveLobe(d_model=1024, bottleneck_dim=512)

    with pytest.raises(AssertionError, match="parameter budget exceeded"):
        SleepConsolidatorLobe(d_model=1024, bottleneck_dim=512)


def test_metacognitive_saturation_and_epistemic_escalation() -> None:
    torch.manual_seed(11)
    cfg = SaraBrainConfig()
    bus = NeuromodulatorBus.from_sara_config(cfg).eval()
    lobe = MetacognitiveLobe.from_sara_config(cfg, bus=bus).eval()

    batch_size = 2
    h_state = torch.randn(batch_size, 16, cfg.d_model)

    # Empty / calm past_states vs saturated past_states (dict matching SaraBrainForCausalLM)
    calm_past = {
        "hippocampal_states": [
            0.02 * torch.randn(batch_size, cfg.n_heads, cfg.head_dim, cfg.state_dim)
            for _ in range(2)
        ],
        "fast_weights": [
            0.02 * torch.randn(batch_size, cfg.n_heads, cfg.fast_val_dim, cfg.fast_key_dim)
            for _ in range(2)
        ],
        "seq_len_seen": 128,
    }
    saturated_past = {
        "hippocampal_states": [
            torch.full((batch_size, cfg.n_heads, cfg.head_dim, cfg.state_dim), 8.0)
            for _ in range(2)
        ],
        "fast_weights": [
            torch.full((batch_size, cfg.n_heads, cfg.fast_val_dim, cfg.fast_key_dim), 6.0)
            for _ in range(2)
        ],
        "seq_len_seen": 16384,
    }

    # Test single tensor and sequence inputs to measure_saturation
    sat_single = lobe.measure_saturation(calm_past["hippocampal_states"][0])
    sat_list = lobe.measure_saturation(saturated_past["hippocampal_states"])
    assert sat_single.shape == (batch_size, 1)
    assert sat_list.shape == (batch_size, 1)
    assert (sat_list > sat_single).all()

    pkt = bus.init_packet(batch_size=batch_size)
    pkt_high_surprise = SynapticPacket(
        surprise=torch.full((batch_size, 1), 0.90),
        dopamine=pkt.dopamine,
        noradrenaline=pkt.noradrenaline,
        uncertainty=pkt.uncertainty,
        cognitive_load=pkt.cognitive_load,
        meta_state=pkt.meta_state,
    )

    with torch.no_grad():
        calm_out = lobe(
            h_state,
            calm_past,
            verifier_score=torch.full((batch_size, 16, 1), 3.0),
            packet=pkt,
            is_verifier_logits=True,
        )
        stressed_out = lobe(
            h_state,
            saturated_past,
            verifier_score=torch.full((batch_size, 16, 1), -3.0),
            packet=pkt_high_surprise,
            is_verifier_logits=True,
        )
        prob_out = lobe(
            h_state,
            saturated_past,
            verifier_score=0.05,
            packet=None,
            is_verifier_logits=False,
        )

    assert isinstance(calm_out, MetacognitiveOutput)
    assert calm_out.state_saturation.shape == (batch_size, 1)
    assert calm_out.epistemic_uncertainty.shape == (batch_size, 1)
    assert calm_out.should_escalate.shape == (batch_size, 1)
    assert calm_out.metacog_embedding.shape == (batch_size, bus.d_meta)
    assert calm_out.packet is not None and calm_out.packet.is_finite()
    assert torch.equal(calm_out.packet.uncertainty, calm_out.epistemic_uncertainty)
    assert torch.equal(calm_out.packet.meta_state, calm_out.metacog_embedding)
    assert prob_out.packet is None

    # Saturated past_states + low verifier confidence must escalate strongly
    assert (stressed_out.state_saturation > calm_out.state_saturation).all()
    assert (stressed_out.epistemic_uncertainty > calm_out.epistemic_uncertainty).all()
    assert (stressed_out.should_escalate > calm_out.should_escalate).all()


def test_sleep_consolidator_with_real_core_rtx3060() -> None:
    device = _require_cuda()
    torch.manual_seed(33)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=False)
    core = HippocampalSelectiveCore(cfg).to(device=device, dtype=torch.bfloat16)
    fast = SynapticFastWeights(cfg).to(device=device, dtype=torch.bfloat16)
    sleep = SleepConsolidatorLobe.from_sara_config(cfg).to(device=device, dtype=torch.bfloat16)

    # Empty buffer cycle should safely return zeros
    empty_report = sleep.run_sleep_cycle(core, fast_weights_module=fast)
    assert isinstance(empty_report, SleepCycleReport)
    assert empty_report.replayed_slots == 0
    assert empty_report.buffer_occupancy == 0

    # Push high-surprise states
    for step in range(20):
        h_batch = torch.randn(4, 16, cfg.d_model, device=device, dtype=torch.bfloat16)
        surprises = torch.linspace(0.40, 0.95, steps=4, device=device)
        sleep.push_high_surprise(h_batch, surprises, surprise_threshold=0.45)

    assert int(sleep.replay_valid_mask.sum().item()) > 0

    # 1. Direct consolidation (optimizer=None)
    report_direct = sleep.run_sleep_cycle(
        hippocampus_module=core,
        fast_weights_module=fast,
        optimizer=None,
        lr_scale=0.05,
        replay_batch_size=16,
    )
    assert report_direct.replayed_slots == 16
    assert report_direct.mean_surprise_after < report_direct.mean_surprise_before
    assert report_direct.consolidation_delta_norm > 0.0

    # 2. Optimizer-backed consolidation (AdamW)
    opt = torch.optim.AdamW(core.parameters(), lr=1e-4)
    report_opt = sleep.run_sleep_cycle(
        hippocampus_module=core,
        fast_weights_module=fast,
        optimizer=opt,
        lr_scale=0.05,
        replay_batch_size=16,
    )
    assert report_opt.replayed_slots == 16
    assert report_opt.mean_surprise_after < report_opt.mean_surprise_before
    assert report_opt.consolidation_delta_norm > 0.0

    # Verify core still produces finite outputs and zero NaN/Inf weights
    with torch.no_grad():
        probe = torch.randn(1, 32, cfg.d_model, device=device, dtype=torch.bfloat16)
        y_core, s_core = core(probe)
        assert torch.isfinite(y_core).all()
        assert torch.isfinite(s_core).all()
    for p in core.parameters():
        assert torch.isfinite(p).all()

    del core, fast, sleep, opt, probe, y_core, s_core
    gc.collect()
    torch.cuda.empty_cache()


def test_o1_memory_and_1000_pushes_rtx3060() -> None:
    device = _require_cuda()
    torch.manual_seed(42)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=False)
    core = HippocampalSelectiveCore(cfg).to(device=device, dtype=torch.bfloat16).eval()
    fast = SynapticFastWeights(cfg).to(device=device, dtype=torch.bfloat16).eval()
    verifier = InternalVerifierHead(cfg).to(device=device, dtype=torch.bfloat16).eval()
    bus = NeuromodulatorBus.from_sara_config(cfg).to(device=device, dtype=torch.bfloat16).eval()
    pred_lobe = PredictiveCortexLobe.from_sara_config(cfg, bus=bus).to(device=device, dtype=torch.bfloat16).eval()
    meta_lobe = MetacognitiveLobe.from_sara_config(cfg, bus=bus).to(device=device, dtype=torch.bfloat16).eval()
    sleep_lobe = SleepConsolidatorLobe.from_sara_config(cfg).to(device=device, dtype=torch.bfloat16).eval()

    initial_buf_bytes = sleep_lobe.buffer_nbytes()
    assert initial_buf_bytes == 64 * cfg.d_model * 4 + 64 * 4 + 64

    # 1,024 consecutive pushes must keep buffer_nbytes strictly constant and occupancy <= 64
    for i in range(1024):
        h_push = torch.randn(1, cfg.d_model, device=device, dtype=torch.bfloat16)
        s_val = 0.5 + 0.5 * ((i % 10) / 10.0)
        sleep_lobe.push_high_surprise(h_push, s_val, surprise_threshold=0.45)
        if i % 256 == 0:
            assert sleep_lobe.buffer_nbytes() == initial_buf_bytes
    assert int(sleep_lobe.replay_valid_mask.sum().item()) == 64
    assert sleep_lobe.buffer_nbytes() == initial_buf_bytes

    chunk_size = cfg.chunk_size
    lengths = [1024, 4096, 16384]
    peaks_mb: list[float] = []
    packet_bytes_list: list[int] = []
    buf_bytes_list: list[int] = []

    with torch.no_grad():
        wx = torch.randn(1, chunk_size, cfg.d_model, device=device, dtype=torch.bfloat16)
        wc, ws = core(wx)
        wf, ww = fast(wx)
        wh = wx + wc + wf
        wv = verifier(wx, wh)
        wpkt = bus.init_packet(1, device=device, dtype=torch.bfloat16)
        wexp = pred_lobe.init_expected_state(1, device=device, dtype=torch.bfloat16)
        wpo = pred_lobe(wh, wexp, packet=wpkt)
        wmo = meta_lobe(wh, {"hippocampal_states": ws, "fast_weights": ww}, wv, packet=wpo.packet)
        _ = bus.update_chemistry(
            wmo.packet,
            verifier_score=wv,
            state_saturation=wmo.state_saturation,
            surprise=wpo.surprise,
            hidden_state=wh,
            verifier_is_logits=True,
        )
        sleep_lobe.push_high_surprise(wh, wpo.surprise)
        del wx, wc, ws, wf, ww, wh, wv, wpkt, wexp, wpo, wmo
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()

    for seq_len in lengths:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        s_state = None
        w_state = None
        pkt = bus.init_packet(1, device=device, dtype=torch.bfloat16)
        expected = pred_lobe.init_expected_state(1, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            for start in range(0, seq_len, chunk_size):
                cur_len = min(chunk_size, seq_len - start)
                x_chunk = torch.randn(1, cur_len, cfg.d_model, device=device, dtype=torch.bfloat16)
                y_core, s_state = core(x_chunk, s_state)
                y_fast, w_state = fast(x_chunk, w_state)
                h_next = x_chunk + y_core + y_fast

                p_out = pred_lobe(h_next, expected, packet=pkt)
                expected = p_out.next_expected_state
                v_logit = verifier(x_chunk, h_next)
                m_out = meta_lobe(
                    h_next,
                    {"hippocampal_states": s_state, "fast_weights": w_state},
                    v_logit,
                    packet=p_out.packet,
                    is_verifier_logits=True,
                )
                pkt = bus.update_chemistry(
                    m_out.packet,
                    verifier_score=v_logit,
                    state_saturation=m_out.state_saturation,
                    surprise=p_out.surprise,
                    hidden_state=h_next,
                    verifier_is_logits=True,
                )
                sleep_lobe.push_high_surprise(h_next, pkt.surprise)
                del x_chunk, y_core, y_fast, h_next, p_out, v_logit, m_out

        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peaks_mb.append(peak_mb)
        packet_bytes_list.append(pkt.nbytes())
        buf_bytes_list.append(sleep_lobe.buffer_nbytes())
        assert pkt.is_finite()
        del s_state, w_state, pkt, expected
        gc.collect()
        torch.cuda.empty_cache()

    assert len(set(packet_bytes_list)) == 1
    assert set(buf_bytes_list) == {initial_buf_bytes}
    delta_mb = abs(peaks_mb[-1] - peaks_mb[0])
    assert delta_mb < 1.0, f"Peak VRAM delta across 16x length was {delta_mb:.3f} MB (>= 1.0 MB)"

    del core, fast, verifier, bus, pred_lobe, meta_lobe, sleep_lobe
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("mode", ["fp32", "pure_bf16", "pure_fp16", "amp_fp16", "amp_bf16"])
def test_cuda_mixed_precision_and_gradients_both_lobes(mode: str) -> None:
    device = _require_cuda()
    torch.manual_seed(55)
    cfg = SaraBrainConfig()

    if mode == "pure_bf16":
        mod_dtype = torch.bfloat16
        in_dtype = torch.bfloat16
        amp_dtype = None
    elif mode == "pure_fp16":
        mod_dtype = torch.float16
        in_dtype = torch.float16
        amp_dtype = None
    elif mode == "amp_fp16":
        mod_dtype = torch.float32
        in_dtype = torch.float32
        amp_dtype = torch.float16
    elif mode == "amp_bf16":
        mod_dtype = torch.float32
        in_dtype = torch.float32
        amp_dtype = torch.bfloat16
    else:
        mod_dtype = torch.float32
        in_dtype = torch.float32
        amp_dtype = None

    bus = NeuromodulatorBus(cfg).to(device=device, dtype=mod_dtype).eval()
    meta_lobe = MetacognitiveLobe(cfg).to(device=device, dtype=mod_dtype).train()
    sleep_lobe = SleepConsolidatorLobe(cfg).to(device=device, dtype=mod_dtype).train()

    meta_lobe.zero_grad(set_to_none=True)
    sleep_lobe.zero_grad(set_to_none=True)

    pkt = bus.init_packet(2, device=device, dtype=in_dtype)
    pkt.meta_state.copy_(torch.randn_like(pkt.meta_state))
    hidden = torch.randn(2, 16, cfg.d_model, device=device, dtype=in_dtype, requires_grad=True)
    trace = torch.randn(2, cfg.d_model, device=device, dtype=in_dtype, requires_grad=True)
    v_logits = torch.randn(2, 16, 1, device=device, dtype=in_dtype, requires_grad=True)
    past = {
        "hippocampal_states": [
            torch.randn(2, 4, 8, 8, device=device, dtype=torch.float32),
        ],
        "fast_weights": [
            torch.randn(2, 4, 8, 8, device=device, dtype=torch.float32),
        ],
    }

    scaler = torch.amp.GradScaler("cuda", enabled=(mode == "amp_fp16"))
    opt = torch.optim.SGD(list(meta_lobe.parameters()) + list(sleep_lobe.parameters()), lr=1e-3)

    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            m_out = meta_lobe(hidden, past, v_logits, packet=pkt, is_verifier_logits=True)
            s_out = sleep_lobe(hidden, fast_trace=trace)
            loss = (
                m_out.epistemic_uncertainty.float().mean()
                + m_out.should_escalate.float().mean()
                + m_out.state_saturation.float().mean()
                + m_out.metacog_embedding.float().pow(2).mean()
                + s_out.float().pow(2).mean()
            )
    else:
        m_out = meta_lobe(hidden, past, v_logits, packet=pkt, is_verifier_logits=True)
        s_out = sleep_lobe(hidden, fast_trace=trace)
        loss = (
            m_out.epistemic_uncertainty.float().mean()
            + m_out.should_escalate.float().mean()
            + m_out.state_saturation.float().mean()
            + m_out.metacog_embedding.float().pow(2).mean()
            + s_out.float().pow(2).mean()
        )

    assert torch.isfinite(loss)
    if mode == "amp_fp16":
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
    else:
        loss.backward()

    for label, mod in (("MetacognitiveLobe", meta_lobe), ("SleepConsolidatorLobe", sleep_lobe)):
        for name, param in mod.named_parameters():
            assert param.grad is not None, f"Missing gradient for {label}.{name} in mode={mode}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {label}.{name} in mode={mode}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_nan_inf_immunity_both_lobes(dtype: torch.dtype) -> None:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cfg = SaraBrainConfig()
    bus = NeuromodulatorBus(cfg).to(device=device, dtype=dtype).eval()
    meta_lobe = MetacognitiveLobe(cfg).to(device=device, dtype=dtype).eval()
    sleep_lobe = SleepConsolidatorLobe(cfg).to(device=device, dtype=dtype).eval()

    bad_hidden = torch.full((2, 8, cfg.d_model), float("nan"), device=device, dtype=dtype)
    bad_hidden[1] = float("inf")
    bad_trace = torch.full((2, cfg.d_model), float("-inf"), device=device, dtype=dtype)
    bad_past = {
        "hippocampal_states": [torch.full((2, 4, 8, 8), float("nan"), device=device, dtype=torch.float32)],
        "fast_weights": [torch.full((2, 4, 8, 8), float("inf"), device=device, dtype=torch.float32)],
    }
    bad_verifier = torch.tensor([[[float("nan")]], [[float("-inf")]]], device=device, dtype=dtype)
    bad_pkt = SynapticPacket(
        surprise=torch.full((2, 1), float("nan"), device=device, dtype=dtype),
        dopamine=torch.full((2, 1), float("inf"), device=device, dtype=dtype),
        noradrenaline=torch.full((2, 1), float("-inf"), device=device, dtype=dtype),
        uncertainty=torch.full((2, 1), float("nan"), device=device, dtype=dtype),
        cognitive_load=torch.full((2, 1), float("inf"), device=device, dtype=dtype),
        meta_state=torch.full((2, bus.d_meta), float("nan"), device=device, dtype=dtype),
    )

    with torch.no_grad():
        m_out = meta_lobe(bad_hidden, bad_past, bad_verifier, packet=bad_pkt, is_verifier_logits=True)
        s_out = sleep_lobe(bad_hidden, fast_trace=bad_trace)
        pushed = sleep_lobe.push_high_surprise(bad_hidden, torch.tensor([0.9, float("nan")], device=device))

    assert torch.isfinite(m_out.state_saturation).all()
    assert torch.isfinite(m_out.epistemic_uncertainty).all()
    assert torch.isfinite(m_out.should_escalate).all()
    assert torch.isfinite(m_out.metacog_embedding).all()
    assert m_out.packet is not None and m_out.packet.is_finite()
    assert torch.isfinite(s_out).all()
    assert pushed == 1
    assert torch.isfinite(sleep_lobe.episodic_replay_buffer).all()
    assert torch.isfinite(sleep_lobe.replay_surprises).all()

    # Sleep cycle on sanitized buffer with tiny HippocampalSelectiveCore
    tiny_cfg = SaraBrainConfig(d_model=cfg.d_model, n_heads=16, head_dim=64, state_dim=64)
    tiny_core = HippocampalSelectiveCore(tiny_cfg).to(device=device, dtype=dtype)
    report = sleep_lobe.run_sleep_cycle(tiny_core, replay_batch_size=4)
    assert report.replayed_slots == 1
    assert torch.isfinite(torch.tensor(report.consolidation_delta_norm))
    for p in tiny_core.parameters():
        assert torch.isfinite(p).all()
