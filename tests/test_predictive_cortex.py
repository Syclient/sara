"""Comprehensive tests for lobes.predictive_cortex on CPU and RTX 3060 CUDA."""

from __future__ import annotations

import gc

import pytest
import torch

from sara.lobes import PredictiveCortexLobe, PredictiveCortexOutput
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


def test_parameter_budget_and_config_alignment() -> None:
    cfg = SaraBrainConfig()
    bus = NeuromodulatorBus.from_sara_config(cfg)
    lobe_default = PredictiveCortexLobe()
    lobe_cfg = PredictiveCortexLobe.from_sara_config(cfg, bus=bus)

    assert lobe_default.d_model == cfg.d_model == 1024
    assert lobe_default.eps == cfg.rms_norm_eps == 1e-6
    assert lobe_default.max_think_steps == cfg.max_think_steps == 8
    assert lobe_default.d_meta == bus.d_meta == 32
    assert lobe_cfg.d_model == 1024
    assert lobe_cfg.d_meta == 32

    n_params = lobe_cfg.count_parameters(trainable_only=False)
    assert 0 < n_params < 1_200_000, f"Parameter budget exceeded: {n_params:,}"

    for d_model in (256, 512, 1024, 2048):
        lobe = PredictiveCortexLobe(d_model=d_model)
        count = lobe.count_parameters(trainable_only=False)
        assert 0 < count < 1_200_000, f"Budget exceeded for d_model={d_model}: {count:,}"

    # Verify __init__ assert lock catches an oversized explicit bottleneck_dim
    with pytest.raises(AssertionError, match="parameter budget exceeded"):
        PredictiveCortexLobe(d_model=1024, bottleneck_dim=512)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_init_expected_state_forward_and_packet_update(dtype: torch.dtype) -> None:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cfg = SaraBrainConfig()
    bus = NeuromodulatorBus.from_sara_config(cfg).to(device=device, dtype=dtype).eval()
    lobe = PredictiveCortexLobe.from_sara_config(cfg, bus=bus).to(device=device, dtype=dtype).eval()

    batch_size = 2
    expected = lobe.init_expected_state(batch_size, device=device, dtype=dtype)
    assert expected.shape == (batch_size, cfg.d_model)
    assert expected.dtype == dtype
    assert expected.device.type == device.type
    assert torch.all(expected == 0)

    pkt_in = bus.init_packet(batch_size=batch_size, device=device, dtype=dtype)
    pkt_orig_surprise = pkt_in.surprise.clone()

    h_2d = torch.randn(batch_size, cfg.d_model, device=device, dtype=dtype)
    h_3d = torch.randn(batch_size, 32, cfg.d_model, device=device, dtype=dtype)

    with torch.no_grad():
        out_no_pkt = lobe(h_2d, expected, packet=None)
        assert isinstance(out_no_pkt, PredictiveCortexOutput)
        assert out_no_pkt.packet is None
        assert out_no_pkt.surprise.shape == (batch_size, 1)
        assert out_no_pkt.next_expected_state.shape == (batch_size, cfg.d_model)
        assert out_no_pkt.predictive_loss.dtype == torch.float32
        assert out_no_pkt.predictive_loss.dim() == 0

        out_with_pkt = lobe(h_3d, expected, packet=pkt_in)
        assert out_with_pkt.packet is not None
        assert isinstance(out_with_pkt.packet, SynapticPacket)
        assert out_with_pkt.packet.dtype == dtype
        assert torch.equal(out_with_pkt.packet.surprise, out_with_pkt.surprise.to(dtype))
        # Input packet must remain untouched
        assert torch.equal(pkt_in.surprise, pkt_orig_surprise)

        # Seamless handoff into NeuromodulatorBus
        pkt_next = bus.update_chemistry(
            out_with_pkt.packet,
            verifier_score=0.8,
            state_saturation=0.2,
            surprise=out_with_pkt.surprise,
            hidden_state=h_3d,
        )
        assert pkt_next.is_finite()


def test_surprise_escalation_and_thinking_budget() -> None:
    torch.manual_seed(17)
    cfg = SaraBrainConfig()
    lobe = PredictiveCortexLobe(cfg).eval()

    # Predictable stream: hidden_state matches prev_expected_state closely
    base_state = torch.randn(2, cfg.d_model)
    h_predictable = (base_state + 0.005 * torch.randn(2, cfg.d_model)).unsqueeze(1).expand(2, 16, cfg.d_model)
    # Chaotic / contradictory stream: negated + strong random noise
    h_chaotic = (-base_state + 2.0 * torch.randn(2, cfg.d_model)).unsqueeze(1).expand(2, 16, cfg.d_model)

    with torch.no_grad():
        out_pred = lobe(h_predictable, base_state)
        out_chaos = lobe(h_chaotic, base_state)

        assert (out_chaos.surprise > out_pred.surprise).all()

        budget_reflex = lobe.compute_thinking_budget(
            surprise=out_pred.surprise,
            uncertainty=torch.full((2, 1), 0.10),
        )
        budget_deep = lobe.compute_thinking_budget(
            surprise=out_chaos.surprise,
            uncertainty=torch.full((2, 1), 0.90),
        )

    assert budget_reflex.dtype == torch.long
    assert budget_reflex.shape == (2, 1)
    assert torch.all(budget_reflex == 1)

    assert budget_deep.dtype == torch.long
    assert budget_deep.shape == (2, 1)
    assert torch.all(budget_deep > 1)
    assert torch.all(budget_deep <= cfg.max_think_steps)

    # Monotonicity and determinism check across surprise ladder
    s_ladder = torch.tensor([[0.0], [0.15], [0.35], [0.60], [0.85], [1.0]])
    u_ladder = torch.tensor([[0.0], [0.15], [0.35], [0.60], [0.85], [1.0]])
    b1 = lobe.compute_thinking_budget(s_ladder, u_ladder)
    b2 = lobe.compute_thinking_budget(s_ladder, u_ladder)
    assert torch.equal(b1, b2)
    assert int(b1[0, 0]) == 1
    assert int(b1[-1, 0]) == cfg.max_think_steps == 8
    assert torch.all(b1[1:] >= b1[:-1])


@pytest.mark.parametrize("mode", ["fp32", "pure_bf16", "pure_fp16", "amp_fp16", "amp_bf16"])
def test_cuda_mixed_precision_and_gradients(mode: str) -> None:
    device = _require_cuda()
    torch.manual_seed(29)

    cfg = SaraBrainConfig()
    if mode == "pure_bf16":
        lobe = PredictiveCortexLobe(cfg).to(device=device, dtype=torch.bfloat16)
        in_dtype = torch.bfloat16
        amp_dtype = None
    elif mode == "pure_fp16":
        lobe = PredictiveCortexLobe(cfg).to(device=device, dtype=torch.float16)
        in_dtype = torch.float16
        amp_dtype = None
    elif mode == "amp_fp16":
        lobe = PredictiveCortexLobe(cfg).to(device=device, dtype=torch.float32)
        in_dtype = torch.float32
        amp_dtype = torch.float16
    elif mode == "amp_bf16":
        lobe = PredictiveCortexLobe(cfg).to(device=device, dtype=torch.float32)
        in_dtype = torch.float32
        amp_dtype = torch.bfloat16
    else:
        lobe = PredictiveCortexLobe(cfg).to(device=device, dtype=torch.float32)
        in_dtype = torch.float32
        amp_dtype = None

    bus = NeuromodulatorBus(cfg).to(device=device, dtype=in_dtype).eval()
    lobe.train()
    lobe.zero_grad(set_to_none=True)

    pkt = bus.init_packet(batch_size=2, device=device, dtype=in_dtype)
    pkt.meta_state.copy_(torch.randn_like(pkt.meta_state))
    prev_exp = lobe.init_expected_state(2, device=device, dtype=in_dtype)
    prev_exp.copy_(torch.randn_like(prev_exp))
    hidden = torch.randn(2, 32, cfg.d_model, device=device, dtype=in_dtype, requires_grad=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(mode == "amp_fp16"))
    optimizer = torch.optim.SGD(lobe.parameters(), lr=1e-3)

    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = lobe(hidden, prev_exp, packet=pkt)
            loss = out.predictive_loss + 0.05 * out.next_expected_state.float().pow(2).mean()
    else:
        out = lobe(hidden, prev_exp, packet=pkt)
        loss = out.predictive_loss + 0.05 * out.next_expected_state.float().pow(2).mean()

    assert out.predictive_loss.dtype == torch.float32
    assert torch.isfinite(loss)

    if mode == "amp_fp16":
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()

    for name, param in lobe.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name} in mode={mode}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name} in mode={mode}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_nan_inf_immunity_all_precisions(dtype: torch.dtype) -> None:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cfg = SaraBrainConfig()
    bus = NeuromodulatorBus(cfg).to(device=device, dtype=dtype).eval()
    lobe = PredictiveCortexLobe(cfg).to(device=device, dtype=dtype).eval()

    bad_hidden = torch.tensor(
        [[[float("nan"), float("inf"), float("-inf")] + [1.0] * (cfg.d_model - 3)]],
        device=device,
        dtype=dtype,
    ).expand(2, 16, cfg.d_model).clone()
    bad_expected = torch.full((2, cfg.d_model), float("inf"), device=device, dtype=dtype)
    bad_expected[1] = float("nan")
    bad_pkt = SynapticPacket(
        surprise=torch.full((2, 1), float("nan"), device=device, dtype=dtype),
        dopamine=torch.full((2, 1), float("inf"), device=device, dtype=dtype),
        noradrenaline=torch.full((2, 1), float("-inf"), device=device, dtype=dtype),
        uncertainty=torch.full((2, 1), float("nan"), device=device, dtype=dtype),
        cognitive_load=torch.full((2, 1), float("inf"), device=device, dtype=dtype),
        meta_state=torch.full((2, lobe.d_meta), float("nan"), device=device, dtype=dtype),
    )

    with torch.no_grad():
        out = lobe(bad_hidden, bad_expected, packet=bad_pkt)
        budget = lobe.compute_thinking_budget(bad_pkt.surprise, bad_pkt.uncertainty)

    assert torch.isfinite(out.surprise).all()
    assert torch.isfinite(out.next_expected_state).all()
    assert torch.isfinite(out.predictive_loss)
    assert out.surprise.dtype == dtype
    assert out.next_expected_state.dtype == dtype
    assert out.packet is not None and torch.isfinite(out.packet.surprise).all()
    assert torch.all((out.surprise.float() >= 0.0) & (out.surprise.float() <= 1.0))
    assert budget.dtype == torch.long
    assert torch.all((budget >= 1) & (budget <= cfg.max_think_steps))


def test_o1_constant_vram_streaming_rtx3060() -> None:
    device = _require_cuda()
    torch.manual_seed(42)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=False)
    core = HippocampalSelectiveCore(cfg).to(device=device, dtype=torch.bfloat16).eval()
    fast = SynapticFastWeights(cfg).to(device=device, dtype=torch.bfloat16).eval()
    verifier = InternalVerifierHead(cfg).to(device=device, dtype=torch.bfloat16).eval()
    bus = NeuromodulatorBus.from_sara_config(cfg).to(device=device, dtype=torch.bfloat16).eval()
    lobe = PredictiveCortexLobe.from_sara_config(cfg, bus=bus).to(device=device, dtype=torch.bfloat16).eval()

    chunk_size = cfg.chunk_size
    lengths = [1024, 4096, 16384]
    peaks_mb: list[float] = []
    packet_bytes_list: list[int] = []
    expected_bytes_list: list[int] = []

    with torch.no_grad():
        warm_x = torch.randn(1, chunk_size, cfg.d_model, device=device, dtype=torch.bfloat16)
        w_core, w_s = core(warm_x)
        w_fast, w_w = fast(warm_x)
        w_h = warm_x + w_core + w_fast
        w_v = verifier(warm_x, w_h)
        w_sat = bus.compute_state_saturation(w_s, w_w)
        w_pkt = bus.init_packet(1, device=device, dtype=torch.bfloat16)
        w_exp = lobe.init_expected_state(1, device=device, dtype=torch.bfloat16)
        w_lobe = lobe(w_h, w_exp, packet=w_pkt)
        w_pkt = bus.update_chemistry(
            w_lobe.packet,
            verifier_score=w_v,
            state_saturation=w_sat,
            surprise=w_lobe.surprise,
            hidden_state=w_h,
            verifier_is_logits=True,
        )
        _ = lobe.compute_thinking_budget(w_pkt.surprise, w_pkt.uncertainty)
        del warm_x, w_core, w_s, w_fast, w_w, w_h, w_v, w_sat, w_pkt, w_exp, w_lobe
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()

    for seq_len in lengths:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        s_state = None
        w_state = None
        pkt = bus.init_packet(1, device=device, dtype=torch.bfloat16)
        expected_state = lobe.init_expected_state(1, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            for start in range(0, seq_len, chunk_size):
                cur_len = min(chunk_size, seq_len - start)
                x_chunk = torch.randn(1, cur_len, cfg.d_model, device=device, dtype=torch.bfloat16)
                y_core, s_state = core(x_chunk, s_state)
                y_fast, w_state = fast(x_chunk, w_state)
                h_next = x_chunk + y_core + y_fast
                lobe_out = lobe(h_next, expected_state, packet=pkt)
                expected_state = lobe_out.next_expected_state
                v_logit = verifier(x_chunk, h_next)
                sat = bus.compute_state_saturation(s_state, w_state)
                pkt = bus.update_chemistry(
                    lobe_out.packet,
                    verifier_score=v_logit,
                    state_saturation=sat,
                    surprise=lobe_out.surprise,
                    hidden_state=h_next,
                    verifier_is_logits=True,
                )
                _ = lobe.compute_thinking_budget(pkt.surprise, pkt.uncertainty)
                del x_chunk, y_core, y_fast, h_next, lobe_out, v_logit, sat

        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peaks_mb.append(peak_mb)
        packet_bytes_list.append(pkt.nbytes())
        expected_bytes_list.append(expected_state.numel() * expected_state.element_size())
        assert pkt.is_finite()
        assert torch.isfinite(expected_state).all()
        del s_state, w_state, pkt, expected_state
        gc.collect()
        torch.cuda.empty_cache()

    assert len(set(packet_bytes_list)) == 1
    assert len(set(expected_bytes_list)) == 1
    delta_mb = abs(peaks_mb[-1] - peaks_mb[0])
    assert delta_mb < 1.0, f"Peak VRAM delta across 16x length was {delta_mb:.3f} MB (>= 1.0 MB)"

    del core, fast, verifier, bus, lobe
    gc.collect()
    torch.cuda.empty_cache()
