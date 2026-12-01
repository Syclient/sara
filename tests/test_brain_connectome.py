"""Comprehensive tests for sara.connectome.SaraConnectome on CPU and RTX 3060 CUDA."""

from __future__ import annotations

import gc
from pathlib import Path
import tempfile

import pytest
import torch

from sara.connectome import ConnectomeOutput, ConnectomeState, SaraConnectome
from sara.lobes import SleepCycleReport
from sara.core import SaraBrainConfig, SaraBrainForCausalLM
from sara.engine.train_mag1 import load_checkpoint, run_training


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for GPU tests")
    return torch.device("cuda")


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


def test_full_355m_parameter_budget_and_legacy_checkpoint_compat() -> None:
    cfg = SaraBrainConfig()
    core = SaraBrainForCausalLM(cfg)
    core_params = core.count_unique_parameters(trainable_only=False)
    assert core_params == 349_436_162

    connectome = SaraConnectome(core=core)
    total_params = connectome.count_unique_parameters(trainable_only=False)
    assert core_params < total_params < 355_000_000

    with tempfile.TemporaryDirectory() as tmpdir:
        legacy_ckpt = Path(tmpdir) / "legacy_core.pt"
        torch.save(
            {
                "model_state_dict": core.state_dict(),
                "step": 42,
                "config": cfg,
            },
            legacy_ckpt,
        )

        # Load legacy core state_dict into a brand-new SaraConnectome without corrupting weights
        restored = SaraConnectome(config=cfg)
        load_info = restored.load_core_checkpoint(legacy_ckpt, strict=False)
        assert load_info["mode"] == "legacy_core"
        assert load_info["step"] == 42
        assert len(load_info["unexpected_keys"]) == 0
        assert restored.core.lm_head.weight.data_ptr() == restored.core.embed_tokens.weight.data_ptr()
        assert torch.equal(
            restored.core.embed_tokens.weight,
            connectome.core.embed_tokens.weight,
        )
        assert torch.equal(
            restored.core.layers[0].core.q_proj.weight,
            connectome.core.layers[0].core.q_proj.weight,
        )

        # Save and reload full connectome checkpoint
        full_ckpt = Path(tmpdir) / "connectome.pt"
        connectome.save_connectome_checkpoint(full_ckpt, step=77)
        restored_full = SaraConnectome(config=cfg)
        full_info = restored_full.load_core_checkpoint(full_ckpt, strict=True)
        assert full_info["mode"] == "connectome"
        assert full_info["step"] == 77


def test_o1_constant_vram_streaming_rtx3060() -> None:
    device = _require_cuda()
    torch.manual_seed(42)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=True)
    connectome = SaraConnectome(config=cfg).to(device=device, dtype=torch.bfloat16).eval()

    chunk_size = cfg.chunk_size
    lengths = [1024, 4096, 16384]
    peaks_mb: list[float] = []
    state_sizes: list[int] = []

    with torch.no_grad():
        w_state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
        w_ids = torch.randint(0, cfg.vocab_size, (1, chunk_size), device=device)
        w_out = connectome.forward_step(w_ids, state=w_state, enable_rollback=False)
        _ = connectome.forward_step(w_ids, state=w_out.state, enable_rollback=False)
        del w_state, w_ids, w_out
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()

    for seq_len in lengths:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
        baseline_nbytes = connectome.total_state_nbytes(state)

        with torch.no_grad():
            for start in range(0, seq_len, chunk_size):
                cur_len = min(chunk_size, seq_len - start)
                chunk_ids = torch.randint(0, cfg.vocab_size, (1, cur_len), device=device)
                out = connectome.forward_step(chunk_ids, state=state, enable_rollback=False)
                state = out.state
                del chunk_ids, out

        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        end_nbytes = connectome.total_state_nbytes(state)
        assert end_nbytes == baseline_nbytes
        assert state.is_finite()
        peaks_mb.append(peak_mb)
        state_sizes.append(end_nbytes)
        del state
        gc.collect()
        torch.cuda.empty_cache()

    assert len(set(state_sizes)) == 1
    delta_mb = abs(peaks_mb[-1] - peaks_mb[0])
    assert delta_mb < 1.0, f"Peak VRAM delta across 16x length was {delta_mb:.3f} MB (>= 1.0 MB)"

    del connectome
    gc.collect()
    torch.cuda.empty_cache()


def test_dynamic_thinking_budget_and_chemistry_feedback() -> None:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(13)

    cfg = _compact_config()
    connectome = SaraConnectome(config=cfg, dopamine_seal_threshold=0.0).to(device=device).eval()

    # Predictable / matching expectation -> low surprise -> reflex budget (1)
    base_embed = torch.randn(1, 16, cfg.d_model, device=device)
    state_calm = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    state_calm.expected_state.copy_(base_embed.mean(dim=1))

    # Chaotic / contradicting expectation -> high surprise -> escalated budget (> 1)
    chaos_embed = (-base_embed + 2.5 * torch.randn_like(base_embed))
    state_chaos = connectome.init_brain_state(1, device=device, dtype=torch.float32)
    state_chaos.expected_state.copy_(base_embed.mean(dim=1))
    state_chaos.past_states["hippocampal_states"] = [
        torch.full_like(s, 5.0) for s in state_chaos.past_states["hippocampal_states"]
    ]

    with torch.no_grad():
        out_calm = connectome.forward_step(inputs_embeds=base_embed, state=state_calm, enable_rollback=False)
        out_chaos = connectome.forward_step(inputs_embeds=chaos_embed, state=state_chaos, enable_rollback=False)

    assert isinstance(out_calm, ConnectomeOutput)
    assert isinstance(out_calm.state, ConnectomeState)
    assert out_calm.state.last_thinking_budget == 1
    assert out_chaos.state.last_thinking_budget > 1
    assert out_chaos.state.last_thinking_budget <= cfg.max_think_steps
    assert out_chaos.aux_metrics["surprise"] > out_calm.aux_metrics["surprise"]
    assert out_calm.aux_metrics["dopamine_sealed"] == 1.0
    assert out_calm.state.is_finite() and out_chaos.state.is_finite()


def test_sleep_consolidation_train_step_and_generate_smoke() -> None:
    device = _require_cuda()
    torch.manual_seed(21)

    cfg = _compact_config()
    connectome = SaraConnectome(config=cfg, surprise_push_threshold=0.0).to(
        device=device, dtype=torch.bfloat16
    )

    # 1. Generate with thinking & periodic sleep consolidation
    prompt_ids = torch.randint(0, cfg.vocab_size, (1, 12), device=device)
    gen_out = connectome.generate_with_thinking(
        prompt_ids,
        max_new_tokens=6,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=9999,
        enable_rollback=True,
        sleep_every_tokens=3,
    )
    assert gen_out["generated_ids"].size(1) == 6
    assert isinstance(gen_out["brain_state"], ConnectomeState)
    assert gen_out["brain_state"].is_finite()
    assert len(gen_out["thinking_budgets"]) >= 6
    assert len(gen_out["sleep_reports"]) == 2
    assert all(isinstance(r, SleepCycleReport) for r in gen_out["sleep_reports"])

    # 2. Explicit trigger_sleep_consolidation
    rep = connectome.trigger_sleep_consolidation(lr_scale=0.05, replay_batch_size=8)
    assert isinstance(rep, SleepCycleReport)
    assert rep.replayed_slots > 0
    assert rep.mean_surprise_after < rep.mean_surprise_before

    # 3. train_mag1.run_training integration with --use-connectome & cpu_offload
    with tempfile.TemporaryDirectory() as tmpdir:
        train_res = run_training(
            dry_run=True,
            batch_size=1,
            seq_len=32,
            max_steps=2,
            warmup_steps=1,
            grad_accum=1,
            lr=1e-4,
            checkpoint_dir=tmpdir,
            save_every=2,
            dtype_str="bf16",
            keep_model=True,
            cpu_offload=True,
            use_connectome=True,
            aux_pred_weight=0.1,
            sleep_every_steps=1,
            config=cfg,
        )
        assert train_res["nan_count"] == 0
        assert train_res["inf_count"] == 0
        assert len(train_res["losses"]) == 2
        assert len(train_res["predictive_losses"]) == 2
        assert len(train_res["sleep_reports"]) == 2
        assert all(torch.isfinite(torch.tensor(v)) for v in train_res["losses"])

        reloaded = load_checkpoint(
            train_res["checkpoint_path"],
            device=device,
            dtype=torch.bfloat16,
            load_optimizer=False,
            use_connectome=True,
        )
        assert isinstance(reloaded["model"], SaraConnectome)
        assert reloaded["step"] == 2

    del connectome, train_res, reloaded
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("mode", ["fp32", "pure_bf16", "pure_fp16", "amp_fp16", "amp_bf16"])
def test_cuda_mixed_precision_and_gradients(mode: str) -> None:
    device = _require_cuda()
    torch.manual_seed(77)

    cfg = _compact_config()
    if mode == "pure_bf16":
        mod_dtype = torch.bfloat16
        amp_dtype = None
    elif mode == "pure_fp16":
        mod_dtype = torch.float16
        amp_dtype = None
    elif mode == "amp_fp16":
        mod_dtype = torch.float32
        amp_dtype = torch.float16
    elif mode == "amp_bf16":
        mod_dtype = torch.float32
        amp_dtype = torch.bfloat16
    else:
        mod_dtype = torch.float32
        amp_dtype = None

    connectome = SaraConnectome(config=cfg).to(device=device, dtype=mod_dtype).train()
    connectome.zero_grad(set_to_none=True)

    state = connectome.init_brain_state(2, device=device, dtype=mod_dtype)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)

    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=(mode == "amp_fp16"))
    opt = torch.optim.SGD(connectome.parameters(), lr=1e-4)

    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = connectome.forward_step(
                input_ids,
                state=state,
                labels=input_ids,
                aux_pred_weight=0.1,
                allow_replay_push=False,
            )
            loss = (
                out.loss
                + 0.01 * out.hidden_states.float().pow(2).mean()
                + 0.01 * out.state.packet.as_gate_vector().float().mean()
                + 0.01 * out.state.packet.meta_state.float().pow(2).mean()
            )
    else:
        out = connectome.forward_step(
            input_ids,
            state=state,
            labels=input_ids,
            aux_pred_weight=0.1,
            allow_replay_push=False,
        )
        loss = (
            out.loss
            + 0.01 * out.hidden_states.float().pow(2).mean()
            + 0.01 * out.state.packet.as_gate_vector().float().mean()
            + 0.01 * out.state.packet.meta_state.float().pow(2).mean()
        )

    assert torch.isfinite(loss)
    if mode == "amp_fp16":
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
    else:
        loss.backward()

    # Every non-sleep submodule parameter exercised in forward_step must have finite grads
    for name, param in connectome.named_parameters():
        if name.startswith("sleep_consolidator."):
            continue
        assert param.grad is not None, f"Missing gradient for {name} in mode={mode}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name} in mode={mode}"

    del connectome, out, state, loss
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_nan_inf_immunity_all_precisions(dtype: torch.dtype) -> None:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cfg = _compact_config()
    connectome = SaraConnectome(config=cfg).to(device=device, dtype=dtype).eval()

    bad_state = connectome.init_brain_state(2, device=device, dtype=dtype)
    bad_state.expected_state.fill_(float("nan"))
    bad_state.packet.surprise.fill_(float("nan"))
    bad_state.packet.dopamine.fill_(float("inf"))
    bad_state.packet.noradrenaline.fill_(float("-inf"))
    bad_state.packet.uncertainty.fill_(float("nan"))
    bad_state.packet.cognitive_load.fill_(float("inf"))
    bad_state.packet.meta_state.fill_(float("nan"))
    bad_state.past_states["hippocampal_states"][0].fill_(float("nan"))
    bad_state.past_states["fast_weights"][0].fill_(float("inf"))

    bad_embeds = torch.full((2, 16, cfg.d_model), float("nan"), device=device, dtype=dtype)
    bad_embeds[1] = float("inf")

    with torch.no_grad():
        out = connectome.forward_step(
            inputs_embeds=bad_embeds,
            state=bad_state,
            enable_rollback=False,
        )

    assert torch.isfinite(out.logits).all()
    assert torch.isfinite(out.hidden_states).all()
    assert torch.isfinite(out.predictive_loss)
    assert out.state.is_finite()
