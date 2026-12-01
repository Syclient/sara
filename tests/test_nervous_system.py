"""Comprehensive tests for nervous_system.synaptic_bus on CPU and RTX 3060 CUDA."""

from __future__ import annotations

from dataclasses import fields
import gc

import pytest
import torch

from sara.nervous_system import BusRMSNorm, NeuromodulatorBus, SynapticPacket
from sara.core import (
    HippocampalSelectiveCore,
    InternalVerifierHead,
    PrefrontalThinkingLoop,
    SaraBrainBlock,
    SaraBrainConfig,
    SynapticFastWeights,
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for GPU tests")
    return torch.device("cuda")


def test_parameter_budget_and_auto_alignment() -> None:
    cfg = SaraBrainConfig()
    bus_default = NeuromodulatorBus()
    bus_cfg = NeuromodulatorBus.from_sara_config(cfg)

    assert bus_default.d_model == cfg.d_model == 1024
    assert bus_cfg.d_model == cfg.d_model == 1024
    assert bus_default.count_parameters(trainable_only=False) == bus_cfg.count_parameters(
        trainable_only=False
    )
    assert bus_default.count_parameters(trainable_only=False) < 50_000

    for d_model in (256, 512, 1024, 2048):
        bus = NeuromodulatorBus(d_model=d_model)
        n_params = bus.count_parameters(trainable_only=False)
        assert 0 < n_params < 50_000, f"Budget exceeded for d_model={d_model}: {n_params}"


def test_synaptic_packet_schema_and_validation() -> None:
    field_names = [f.name for f in fields(SynapticPacket)]
    assert field_names == [
        "surprise",
        "dopamine",
        "noradrenaline",
        "uncertainty",
        "cognitive_load",
        "meta_state",
    ]

    bus = NeuromodulatorBus(d_model=1024, d_meta=32)
    pkt = bus.init_packet(batch_size=3)
    assert pkt.batch_size == 3
    assert pkt.d_meta == 32
    assert pkt.surprise.shape == (3, 1)
    assert pkt.dopamine.shape == (3, 1)
    assert pkt.noradrenaline.shape == (3, 1)
    assert pkt.uncertainty.shape == (3, 1)
    assert pkt.cognitive_load.shape == (3, 1)
    assert pkt.meta_state.shape == (3, 32)
    assert pkt.as_gate_vector().shape == (3, 5)
    assert pkt.nbytes() == (3 * 5 + 3 * 32) * 4
    assert pkt.is_finite()

    cloned = pkt.clone()
    assert cloned.nbytes() == pkt.nbytes()
    detached = pkt.detach()
    assert not detached.meta_state.requires_grad

    # Reject 3D sequence-shaped tensors
    with pytest.raises(ValueError, match="must have shape"):
        SynapticPacket(
            surprise=torch.zeros(3, 8, 1),
            dopamine=pkt.dopamine,
            noradrenaline=pkt.noradrenaline,
            uncertainty=pkt.uncertainty,
            cognitive_load=pkt.cognitive_load,
            meta_state=pkt.meta_state,
        )

    # Reject batch mismatch
    with pytest.raises(ValueError, match="must have shape"):
        SynapticPacket(
            surprise=torch.zeros(2, 1),
            dopamine=pkt.dopamine,
            noradrenaline=pkt.noradrenaline,
            uncertainty=pkt.uncertainty,
            cognitive_load=pkt.cognitive_load,
            meta_state=pkt.meta_state,
        )

    # Reject 3D meta_state
    with pytest.raises(ValueError, match="must be 2D"):
        SynapticPacket(
            surprise=pkt.surprise,
            dopamine=pkt.dopamine,
            noradrenaline=pkt.noradrenaline,
            uncertainty=pkt.uncertainty,
            cognitive_load=pkt.cognitive_load,
            meta_state=torch.zeros(3, 4, 32),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_init_packet_dtypes_cpu_and_cuda(dtype: torch.dtype) -> None:
    bus = NeuromodulatorBus()
    pkt_cpu = bus.init_packet(batch_size=2, device=torch.device("cpu"), dtype=dtype)
    assert pkt_cpu.dtype == dtype
    assert pkt_cpu.device.type == "cpu"
    assert torch.all(pkt_cpu.surprise == 0)
    assert torch.all(pkt_cpu.noradrenaline == 0)
    assert torch.all(pkt_cpu.cognitive_load == 0)
    assert torch.all(pkt_cpu.meta_state == 0)
    assert torch.allclose(pkt_cpu.dopamine.float(), torch.full((2, 1), 0.5))
    assert torch.allclose(pkt_cpu.uncertainty.float(), torch.full((2, 1), 0.5))

    if torch.cuda.is_available():
        cuda_dev = torch.device("cuda")
        pkt_gpu = pkt_cpu.to(device=cuda_dev, dtype=dtype)
        assert pkt_gpu.device.type == "cuda"
        assert pkt_gpu.dtype == dtype
        assert pkt_gpu.is_finite()


def test_deterministic_chemistry_and_physiological_semantics() -> None:
    torch.manual_seed(123)
    bus = NeuromodulatorBus(SaraBrainConfig())
    bus.eval()
    pkt0 = bus.init_packet(batch_size=2)

    # Repeat identical updates -> bit-exact determinism
    v_high = torch.tensor([[0.95], [0.95]])
    sat_low = torch.tensor([[0.05], [0.05]])
    out_a = bus.update_chemistry(pkt0, verifier_score=v_high, state_saturation=sat_low)
    out_b = bus.update_chemistry(pkt0, verifier_score=v_high, state_saturation=sat_low)
    assert torch.equal(out_a.as_gate_vector(), out_b.as_gate_vector())
    assert torch.equal(out_a.meta_state, out_b.meta_state)

    # High verifier + low saturation vs low verifier + high saturation
    v_low = torch.tensor([[0.08], [0.08]])
    sat_high = torch.tensor([[0.90], [0.90]])
    out_good = bus.update_chemistry(pkt0, verifier_score=v_high, state_saturation=sat_low)
    out_bad = bus.update_chemistry(pkt0, verifier_score=v_low, state_saturation=sat_high)

    assert (out_good.dopamine > out_bad.dopamine).all()
    assert (out_bad.noradrenaline > out_good.noradrenaline).all()
    assert (out_bad.surprise > out_good.surprise).all()
    assert (out_bad.cognitive_load > out_good.cognitive_load).all()

    # Ambiguous verifier (~0.5) should produce elevated metacognitive uncertainty vs confident (~0.95)
    v_ambig = torch.tensor([[0.50], [0.50]])
    out_ambig = bus.update_chemistry(pkt0, verifier_score=v_ambig, state_saturation=sat_low)
    assert (out_ambig.uncertainty > out_good.uncertainty).all()

    # Raw 3D logits from InternalVerifierHead ([B, T, 1]) should reduce in O(1) to [B, 1]
    logits_3d = torch.full((2, 64, 1), 3.0)
    out_logits = bus.update_chemistry(
        pkt0,
        verifier_score=logits_3d,
        state_saturation=sat_low,
        verifier_is_logits=True,
    )
    assert out_logits.dopamine.shape == (2, 1)
    assert (out_logits.dopamine > out_bad.dopamine).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_nan_inf_immunity_all_precisions(dtype: torch.dtype) -> None:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    bus = NeuromodulatorBus(SaraBrainConfig()).to(device=device, dtype=dtype)
    bus.eval()

    corrupted_pkt = SynapticPacket(
        surprise=torch.tensor([[float("nan")], [float("inf")]], device=device, dtype=dtype),
        dopamine=torch.tensor([[float("-inf")], [1e4 if dtype == torch.float16 else 1e30]], device=device, dtype=dtype),
        noradrenaline=torch.tensor([[float("nan")], [float("-inf")]], device=device, dtype=dtype),
        uncertainty=torch.tensor([[float("inf")], [float("nan")]], device=device, dtype=dtype),
        cognitive_load=torch.tensor([[float("nan")], [float("inf")]], device=device, dtype=dtype),
        meta_state=torch.full((2, bus.d_meta), float("nan"), device=device, dtype=dtype),
    )
    corrupted_verifier = torch.tensor(
        [[[float("nan")], [float("inf")]], [[float("-inf")], [100.0]]],
        device=device,
        dtype=dtype,
    )
    corrupted_sat = torch.tensor([[float("inf")], [float("nan")]], device=device, dtype=dtype)
    corrupted_hidden = torch.full((2, 16, bus.d_model), float("inf"), device=device, dtype=dtype)

    with torch.no_grad():
        next_pkt = bus.update_chemistry(
            corrupted_pkt,
            verifier_score=corrupted_verifier,
            state_saturation=corrupted_sat,
            hidden_state=corrupted_hidden,
            verifier_is_logits=True,
        )
        mod_hidden = bus.modulate_hidden(corrupted_hidden, next_pkt)
        scales = bus.compute_plasticity_scales(next_pkt)

    assert next_pkt.is_finite()
    assert next_pkt.dtype == dtype
    assert torch.isfinite(mod_hidden).all()
    assert all(torch.isfinite(v).all() and v.shape == (2, 1) for v in scales.values())
    gates = next_pkt.as_gate_vector().float()
    assert torch.all((gates >= 0.0) & (gates <= 1.0))


@pytest.mark.parametrize("mode", ["fp32", "pure_bf16", "pure_fp16", "amp_fp16", "amp_bf16"])
def test_cuda_mixed_precision_and_gradients(mode: str) -> None:
    device = _require_cuda()
    torch.manual_seed(7)

    if mode == "pure_bf16":
        bus = NeuromodulatorBus(SaraBrainConfig()).to(device=device, dtype=torch.bfloat16)
        pkt_dtype = torch.bfloat16
        amp_dtype = None
    elif mode == "pure_fp16":
        bus = NeuromodulatorBus(SaraBrainConfig()).to(device=device, dtype=torch.float16)
        pkt_dtype = torch.float16
        amp_dtype = None
    elif mode == "amp_fp16":
        bus = NeuromodulatorBus(SaraBrainConfig()).to(device=device, dtype=torch.float32)
        pkt_dtype = torch.float32
        amp_dtype = torch.float16
    elif mode == "amp_bf16":
        bus = NeuromodulatorBus(SaraBrainConfig()).to(device=device, dtype=torch.float32)
        pkt_dtype = torch.float32
        amp_dtype = torch.bfloat16
    else:
        bus = NeuromodulatorBus(SaraBrainConfig()).to(device=device, dtype=torch.float32)
        pkt_dtype = torch.float32
        amp_dtype = None

    bus.train()
    bus.zero_grad(set_to_none=True)

    pkt = bus.init_packet(batch_size=2, device=device, dtype=pkt_dtype)
    hidden = torch.randn(2, 32, bus.d_model, device=device, dtype=pkt_dtype, requires_grad=True)
    v_logits = torch.randn(2, 32, 1, device=device, dtype=pkt_dtype, requires_grad=True)
    sat = torch.rand(2, 1, device=device, dtype=pkt_dtype)

    scaler = torch.amp.GradScaler("cuda", enabled=(mode == "amp_fp16"))

    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            pkt1 = bus.update_chemistry(
                pkt,
                verifier_score=v_logits,
                state_saturation=sat,
                hidden_state=hidden,
                verifier_is_logits=True,
            )
            mod_h = bus.modulate_hidden(hidden, pkt1)
            scales = bus.compute_plasticity_scales(pkt1)
            loss = (
                mod_h.float().pow(2).mean()
                + pkt1.as_gate_vector().float().sum()
                + sum(v.float().mean() for v in scales.values())
            )
    else:
        pkt1 = bus.update_chemistry(
            pkt,
            verifier_score=v_logits,
            state_saturation=sat,
            hidden_state=hidden,
            verifier_is_logits=True,
        )
        mod_h = bus.modulate_hidden(hidden, pkt1)
        scales = bus.compute_plasticity_scales(pkt1)
        loss = (
            mod_h.float().pow(2).mean()
            + pkt1.as_gate_vector().float().sum()
            + sum(v.float().mean() for v in scales.values())
        )

    assert torch.isfinite(loss)
    if mode == "amp_fp16":
        scaler.scale(loss).backward()
        scaler.unscale_(torch.optim.SGD(bus.parameters(), lr=1e-3))
    else:
        loss.backward()

    for name, param in bus.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name} in mode={mode}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name} in mode={mode}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_integration_with_untouched_sara_brain_core(dtype: torch.dtype) -> None:
    device = _require_cuda()
    torch.manual_seed(99)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=True)
    think_layers = torch.nn.ModuleList(
        [SaraBrainBlock(cfg).to(device=device, dtype=dtype) for _ in range(2)]
    )
    verifier_head = InternalVerifierHead(cfg).to(device=device, dtype=dtype)
    thinking_loop = PrefrontalThinkingLoop(cfg).to(device=device, dtype=dtype)
    bus = NeuromodulatorBus.from_sara_config(cfg).to(device=device, dtype=dtype)

    for m in (think_layers, verifier_head, thinking_loop, bus):
        m.eval()

    batch_size, seq_len = 2, 64
    h_init = torch.randn(batch_size, seq_len, cfg.d_model, device=device, dtype=dtype)
    init_hippo = [
        torch.zeros(batch_size, cfg.n_heads, cfg.head_dim, cfg.state_dim, device=device, dtype=torch.float32)
        for _ in range(2)
    ]
    init_fast = [
        torch.zeros(batch_size, cfg.n_heads, cfg.fast_val_dim, cfg.fast_key_dim, device=device, dtype=torch.float32)
        for _ in range(2)
    ]

    with torch.no_grad():
        think_res = thinking_loop(
            h_init,
            think_layers=think_layers,
            init_hippo_states=init_hippo,
            init_fast_states=init_fast,
            verifier_head=verifier_head,
            enable_rollback=False,
        )
        sat = bus.compute_state_saturation(
            think_res["hippocampal_states"],
            think_res["fast_weights"],
        )
        assert sat.shape == (batch_size, 1)
        assert torch.all((sat >= 0.0) & (sat < 1.0))

        pkt = bus.init_packet(batch_size=batch_size, device=device, dtype=dtype)
        v_logits = think_res["verifier_logits"][-1]
        load_norm = min(1.0, think_res["avg_think_steps"] / float(cfg.max_think_steps))
        pkt = bus.update_chemistry(
            pkt,
            verifier_score=v_logits,
            state_saturation=sat,
            cognitive_load=load_norm,
            hidden_state=think_res["h_final"],
            verifier_is_logits=True,
        )
        h_mod = bus.modulate_hidden(think_res["h_final"], pkt)
        scales = bus.compute_plasticity_scales(pkt)

    assert pkt.is_finite()
    assert pkt.dtype == dtype
    assert h_mod.shape == h_init.shape
    assert h_mod.dtype == dtype
    assert torch.isfinite(h_mod).all()
    assert set(scales.keys()) == {
        "consolidation_gate",
        "fast_weight_loosening",
        "exploration_scale",
        "think_budget_pressure",
    }

    del think_layers, verifier_head, thinking_loop, bus, think_res, h_init, h_mod
    gc.collect()
    torch.cuda.empty_cache()


def test_o1_constant_vram_streaming_rtx3060() -> None:
    device = _require_cuda()
    torch.manual_seed(42)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=False)
    core = HippocampalSelectiveCore(cfg).to(device=device, dtype=torch.bfloat16).eval()
    fast = SynapticFastWeights(cfg).to(device=device, dtype=torch.bfloat16).eval()
    verifier = InternalVerifierHead(cfg).to(device=device, dtype=torch.bfloat16).eval()
    bus = NeuromodulatorBus.from_sara_config(cfg).to(device=device, dtype=torch.bfloat16).eval()

    chunk_size = cfg.chunk_size
    lengths = [1024, 4096, 16384]
    peaks_mb: list[float] = []
    packet_sizes: list[int] = []

    with torch.no_grad():
        warm_x = torch.randn(1, chunk_size, cfg.d_model, device=device, dtype=torch.bfloat16)
        w_core, w_s = core(warm_x)
        w_fast, w_w = fast(warm_x)
        w_v = verifier(warm_x, w_core + w_fast)
        w_sat = bus.compute_state_saturation(w_s, w_w)
        w_pkt = bus.init_packet(1, device=device, dtype=torch.bfloat16)
        _ = bus.update_chemistry(w_pkt, w_v, w_sat, hidden_state=w_core, verifier_is_logits=True)
        del warm_x, w_core, w_s, w_fast, w_w, w_v, w_sat, w_pkt
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()

    for seq_len in lengths:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        s_state = None
        w_state = None
        pkt = bus.init_packet(1, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            for start in range(0, seq_len, chunk_size):
                cur_len = min(chunk_size, seq_len - start)
                x_chunk = torch.randn(1, cur_len, cfg.d_model, device=device, dtype=torch.bfloat16)
                y_core, s_state = core(x_chunk, s_state)
                y_fast, w_state = fast(x_chunk, w_state)
                h_next = x_chunk + y_core + y_fast
                v_logit = verifier(x_chunk, h_next)
                sat = bus.compute_state_saturation(s_state, w_state)
                pkt = bus.update_chemistry(
                    pkt,
                    verifier_score=v_logit,
                    state_saturation=sat,
                    hidden_state=h_next,
                    verifier_is_logits=True,
                )
                del x_chunk, y_core, y_fast, h_next, v_logit, sat

        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peaks_mb.append(peak_mb)
        packet_sizes.append(pkt.nbytes())
        assert pkt.is_finite()
        del s_state, w_state, pkt
        gc.collect()
        torch.cuda.empty_cache()

    assert len(set(packet_sizes)) == 1
    delta_mb = abs(peaks_mb[-1] - peaks_mb[0])
    assert delta_mb < 1.0, f"Peak VRAM delta across 16x length was {delta_mb:.3f} MB (>= 1.0 MB)"

    del core, fast, verifier, bus
    gc.collect()
    torch.cuda.empty_cache()


def test_bus_rms_norm_edge_cases() -> None:
    norm = BusRMSNorm(dim=16)
    x = torch.tensor([[float("nan"), float("inf"), float("-inf")] + [1.0] * 13])
    out = norm(x)
    assert out.shape == (1, 16)
    assert torch.isfinite(out).all()
