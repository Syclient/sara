"""Comprehensive verification suite for Sara Horizon / Syclient MAG v1 (`SaraMAGModel`).

Covers all 6 mandatory verification checks across Stages 1-3:
  1. Exact Parameter Accounting (`proto_350m`, `mag_1b` with `vocab_size=151936`, invariance to R=1, 4, 8).
  2. L1 & L2 Numerical Equivalence (`chunkwise_forward` vs `recurrent_forward` in float32).
  3. Absolute Causality Check (exact 0.0 difference for positions < t across R=1..8, StepLoRA, AdaLN-Zero, L1, L2).
  4. Dual-Layer O(1) Memory State Invariance (`T = 128, 512, 2048` for combined L1 + L2 `past_state`).
  5. 10-Step `bfloat16` Training Stability Smoke Test (`R=4`, `bptt_depth_steps=2`, full gradient flow into all Stage 1-3 modules).
  6. System-2 Critic-Guided Latent Search & Dynamic Early-Exit Inference Test (`.generate()` + `.latent_search_step()`).
"""

from __future__ import annotations

import pytest
import torch

from sara.mag import (
    EpisodicMemoryLayer,
    GatedDeltaRuleLayer,
    SaraMAGConfig,
    SaraMAGModel,
)


def _get_test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Exact Parameter Accounting & Depth Invariance
# ---------------------------------------------------------------------------
def test_parameter_accounting_and_depth_invariance() -> None:
    """Verify exact unique param counts for proto_350m and mag_1b (vocab_size=151936), invariant to R."""
    cfg_proto = SaraMAGConfig.proto_350m()
    cfg_1b = SaraMAGConfig.mag_1b()

    assert cfg_proto.vocab_size == 151936
    assert cfg_1b.vocab_size == 151936

    # Use meta device for zero-RAM instantiation of large presets
    with torch.device("meta"):
        model_proto = SaraMAGModel(cfg_proto)
        model_1b = SaraMAGModel(cfg_1b)

    proto_params = model_proto.count_unique_parameters()
    mag1b_params = model_1b.count_unique_parameters()

    assert proto_params == cfg_proto.estimate_unique_params(), (
        f"proto_350m analytical ({cfg_proto.estimate_unique_params():,}) != "
        f"actual ({proto_params:,})"
    )
    assert mag1b_params == cfg_1b.estimate_unique_params(), (
        f"mag_1b analytical ({cfg_1b.estimate_unique_params():,}) != "
        f"actual ({mag1b_params:,})"
    )

    # Check target ranges with Qwen vocab_size=151936
    assert 350_000_000 <= proto_params <= 420_000_000, (
        f"Unexpected proto_350m params: {proto_params:,}"
    )
    assert 950_000_000 <= mag1b_params <= 1_050_000_000, (
        f"Unexpected mag_1b params: {mag1b_params:,}"
    )

    # Verify unique parameter count is strictly invariant to default_recurrent_steps (R = 1, 4, 8)
    counts_by_r: dict[int, int] = {}
    for r in (1, 4, 8):
        cfg_r = SaraMAGConfig.tiny()
        cfg_r.default_recurrent_steps = r
        with torch.device("meta"):
            m_r = SaraMAGModel(cfg_r)
        counts_by_r[r] = m_r.count_unique_parameters()

    assert counts_by_r[1] == counts_by_r[4] == counts_by_r[8], (
        f"Unique params changed with R: {counts_by_r}"
    )

    print(
        f"\n[Param Accounting | vocab=151936] proto_350m={proto_params:,} | "
        f"mag_1b={mag1b_params:,} | tiny(R=1/4/8)={counts_by_r[1]:,}"
    )


# ---------------------------------------------------------------------------
# 2. L1 & L2 Numerical Equivalence (chunkwise_forward vs recurrent_forward)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("beta_scale", [1.0, 2.0])
def test_l1_delta_rule_chunkwise_vs_recurrent_equivalence(beta_scale: float) -> None:
    """Verify L1 GatedDeltaRuleLayer chunkwise matches recurrent within atol=1e-4, rtol=1e-3."""
    torch.manual_seed(42)
    device = _get_test_device()

    cfg = SaraMAGConfig.tiny()
    cfg.chunk_size = 32
    cfg.beta_scale = beta_scale
    layer = GatedDeltaRuleLayer(cfg).to(device=device, dtype=torch.float32)
    layer.eval()

    B, T = 2, 150  # 4 full chunks (128) + 1 partial chunk (22)
    x = torch.randn(B, T, cfg.d_model, device=device, dtype=torch.float32)

    init_state = layer.init_state(B, device=device)
    init_state.S.normal_(0.0, 0.1)
    init_state.conv_state.normal_(0.0, 0.1)

    with torch.no_grad():
        y_rec, st_rec = layer.recurrent_forward(x, past_state=init_state.clone())
        y_chk, st_chk = layer.chunkwise_forward(x, past_state=init_state.clone())

    max_y_diff = (y_rec - y_chk).abs().max().item()
    max_s_diff = (st_rec.S - st_chk.S).abs().max().item()
    max_c_diff = (st_rec.conv_state - st_chk.conv_state).abs().max().item()

    print(
        f"\n[L1 Chunkwise vs Recurrent | beta_scale={beta_scale}] "
        f"max_y_diff={max_y_diff:.3e} | max_S_diff={max_s_diff:.3e} | max_conv_diff={max_c_diff:.3e}"
    )

    torch.testing.assert_close(y_chk, y_rec, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(st_chk.S, st_rec.S, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(st_chk.conv_state, st_rec.conv_state, atol=1e-5, rtol=1e-4)


def test_l2_episodic_memory_chunkwise_vs_recurrent_equivalence() -> None:
    """Verify L2 EpisodicMemoryLayer chunkwise matches recurrent within atol=1e-4, rtol=1e-3."""
    torch.manual_seed(77)
    device = _get_test_device()

    cfg = SaraMAGConfig.tiny()
    cfg.num_episodic_slots = 32
    cfg.episodic_chunk_size = 24
    layer = EpisodicMemoryLayer(cfg).to(device=device, dtype=torch.float32)
    layer.eval()

    B, T = 2, 110  # 4 full chunks (96) + 1 partial chunk (14)
    x = torch.randn(B, T, cfg.d_model, device=device, dtype=torch.float32)

    init_state = layer.init_state(B, device=device)
    init_state.E.normal_(0.0, 0.1)

    with torch.no_grad():
        y_rec, st_rec = layer.recurrent_forward(x, past_state=init_state.clone())
        y_chk, st_chk = layer.chunkwise_forward(x, past_state=init_state.clone())

    max_y_diff = (y_rec - y_chk).abs().max().item()
    max_e_diff = (st_rec.E - st_chk.E).abs().max().item()

    print(
        f"\n[L2 Episodic Chunkwise vs Recurrent | M={cfg.num_episodic_slots}] "
        f"max_y_diff={max_y_diff:.3e} | max_E_diff={max_e_diff:.3e}"
    )

    torch.testing.assert_close(y_chk, y_rec, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(st_chk.E, st_rec.E, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# 3. Absolute Causality Check (0.0 Future Leakage)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("recurrent_steps", [1, 4, 8, 10])
@pytest.mark.parametrize("use_chunkwise", [True, False])
def test_strict_causality_across_depth(recurrent_steps: int, use_chunkwise: bool) -> None:
    """Perturbing token at position t must cause exact 0.0 change at all positions < t.

    Includes `recurrent_steps=10 > max_recurrent_steps=8` to verify smooth step interpolation.
    """
    torch.manual_seed(123)
    device = _get_test_device()

    cfg = SaraMAGConfig.tiny()
    cfg.chunk_size = 16
    cfg.episodic_chunk_size = 16
    model = SaraMAGModel(cfg).to(device=device, dtype=torch.float32)
    model.eval()

    B, T = 2, 32
    t_perturb = 17
    x1 = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    x2 = x1.clone()
    x2[:, t_perturb] = (x2[:, t_perturb] + 1) % cfg.vocab_size

    with torch.no_grad():
        for adaptive in (False, True):
            out1 = model(
                x1,
                recurrent_steps=recurrent_steps,
                adaptive_halting=adaptive,
                use_chunkwise=use_chunkwise,
            )
            out2 = model(
                x2,
                recurrent_steps=recurrent_steps,
                adaptive_halting=adaptive,
                use_chunkwise=use_chunkwise,
            )
            diff_logits = (
                (out1.logits[:, :t_perturb] - out2.logits[:, :t_perturb]).abs().max().item()
            )
            diff_critic = (
                (out1.critic_scores[:, :t_perturb] - out2.critic_scores[:, :t_perturb])
                .abs()
                .max()
                .item()
            )
            assert diff_logits == 0.0, (
                f"Causality violation in logits (R={recurrent_steps}, chunkwise={use_chunkwise}, "
                f"adaptive={adaptive}): max_diff={diff_logits}"
            )
            assert diff_critic == 0.0, (
                f"Causality violation in critic_scores (R={recurrent_steps}, chunkwise={use_chunkwise}, "
                f"adaptive={adaptive}): max_diff={diff_critic}"
            )


# ---------------------------------------------------------------------------
# 4. Dual-Layer O(1) Memory State Invariance
# ---------------------------------------------------------------------------
def test_o1_dual_layer_memory_state_invariance() -> None:
    """Verify combined (L1 + L2) past_state shapes and byte sizes are identical for T=128, 512, 2048."""
    torch.manual_seed(7)
    device = _get_test_device()

    cfg = SaraMAGConfig.tiny()
    cfg.chunk_size = 64
    cfg.episodic_chunk_size = 32
    model = SaraMAGModel(cfg).to(device=device, dtype=torch.float32)
    model.eval()

    B = 2
    ref_shapes = None
    ref_bytes = None

    for T in (128, 512, 2048):
        x = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        with torch.no_grad():
            out = model(
                x,
                use_cache=True,
                recurrent_steps=4,
                adaptive_halting=False,
                use_chunkwise=True,
            )
        assert out.past_state is not None
        shapes = out.past_state.tensor_shapes()
        n_bytes = out.past_state.state_bytes()

        # Verify both L1 (.S, .conv) and L2 (.E) states are present
        assert any(k.endswith(".S") for k in shapes), "Missing L1 S states!"
        assert any(k.endswith(".E") for k in shapes), "Missing L2 E episodic states!"

        if ref_shapes is None:
            ref_shapes = shapes
            ref_bytes = n_bytes
        else:
            assert shapes == ref_shapes, f"State shapes changed at T={T}: {shapes} != {ref_shapes}"
            assert n_bytes == ref_bytes, f"State bytes changed at T={T}: {n_bytes} != {ref_bytes}"

    print(
        f"\n[Dual-Layer O(1) State Invariance] T=128/512/2048 -> strictly identical {ref_bytes:,} bytes "
        f"({len(ref_shapes)} state tensors: L1 S/conv + L2 E)"
    )


# ---------------------------------------------------------------------------
# 5. 10-Step bfloat16 Training Stability Smoke Test (All Stage 1-3 Modules)
# ---------------------------------------------------------------------------
def test_10_step_training_stability_and_gradient_flow() -> None:
    """10 AdamW steps in bfloat16 with R=4, bptt_depth_steps=2, grad checkpointing, all Stage 1-3 active."""
    torch.manual_seed(2026)
    device = _get_test_device()

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float32

    cfg = SaraMAGConfig.tiny(vocab_size=64, d_model=128, n_heads=4)
    cfg.default_recurrent_steps = 4
    cfg.bptt_depth_steps = 2
    cfg.ponder_loss_weight = 0.01
    cfg.critic_loss_weight = 0.05
    cfg.branch_consistency_loss_weight = 0.01
    cfg.gradient_checkpointing = True

    model = SaraMAGModel(cfg).to(device=device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    B, T = 4, 64
    base_pattern = torch.arange(T, device=device) % cfg.vocab_size
    input_ids = base_pattern.unsqueeze(0).expand(B, T).clone()
    labels = input_ids.clone()

    losses: list[float] = []
    grad_checks_step0 = False
    grad_checks_step1 = False

    def _has_nonzero_grad(module: torch.nn.Module) -> bool:
        return any(
            p.grad is not None and p.grad.abs().sum().item() > 0.0
            for p in module.parameters()
        )

    for step in range(10):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=autocast_dtype, enabled=use_bf16
        ):
            out = model(
                input_ids=input_ids,
                labels=labels,
                recurrent_steps=4,
                bptt_depth_steps=2,
            )
            loss = out.loss

        assert loss is not None
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"
        loss.backward()

        # Verify zero NaN/Inf in all gradients
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name} at step {step}"

        if step == 0:
            assert _has_nonzero_grad(model.prelude), "Zero gradient in prelude!"
            assert _has_nonzero_grad(model.core), "Zero gradient in core!"
            for idx, blk in enumerate(model.core):
                # L1 Delta-Rule gates
                assert _has_nonzero_grad(blk.delta_rule.a_proj), f"Zero grad in core[{idx}].delta_rule.a_proj!"
                assert _has_nonzero_grad(blk.delta_rule.b_proj), f"Zero grad in core[{idx}].delta_rule.b_proj!"
                # L2 Episodic Memory read/write projections
                assert blk.episodic_memory is not None
                for ep_name in (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "addr_proj",
                    "erase_proj",
                    "write_proj",
                    "val_proj",
                ):
                    ep_mod = getattr(blk.episodic_memory, ep_name)
                    assert _has_nonzero_grad(ep_mod), f"Zero grad in core[{idx}].episodic_memory.{ep_name}!"
                # Stage 1 AdaLN-Zero & StepLoRA
                assert blk.adaln_mod is not None
                assert _has_nonzero_grad(blk.adaln_mod), f"Zero grad in core[{idx}].adaln_mod!"
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    lora_mod = getattr(blk.ffn, proj_name)
                    assert lora_mod.lora_B.grad is not None and lora_mod.lora_B.grad.abs().sum().item() > 0.0, (
                        f"Zero grad in core[{idx}].ffn.{proj_name}.lora_B!"
                    )
            assert _has_nonzero_grad(model.halt_gate), "Zero gradient in halt_gate!"
            assert _has_nonzero_grad(model.coda), "Zero gradient in coda!"
            assert _has_nonzero_grad(model.critic_head), "Zero gradient in critic_head!"
            assert _has_nonzero_grad(model.branch_proposer), "Zero gradient in branch_proposer!"
            grad_checks_step0 = True

        if step == 1:
            # Verify StepLoRA A_r and AdaLN fc1 also receive non-zero grads once B_r / fc2 become non-zero
            for idx, blk in enumerate(model.core):
                assert blk.adaln_mod is not None
                assert _has_nonzero_grad(blk.adaln_mod.fc1), f"Zero grad in core[{idx}].adaln_mod.fc1 on step 1!"
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    lora_mod = getattr(blk.ffn, proj_name)
                    assert lora_mod.lora_A.grad is not None and lora_mod.lora_A.grad.abs().sum().item() > 0.0, (
                        f"Zero grad in core[{idx}].ffn.{proj_name}.lora_A on step 1!"
                    )
            grad_checks_step1 = True

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for name, param in model.named_parameters():
            assert torch.isfinite(param).all(), f"Non-finite param {name} after step {step}"

        losses.append(float(loss.item()))

    assert grad_checks_step0 and grad_checks_step1
    assert losses[-1] < losses[0] * 0.85, (
        f"Loss did not decrease measurably over 10 steps: start={losses[0]:.4f}, end={losses[-1]:.4f}"
    )

    print(
        f"\n[10-Step Training Smoke | dtype={autocast_dtype}] "
        f"step0={losses[0]:.4f} -> step9={losses[-1]:.4f}"
    )


# ---------------------------------------------------------------------------
# 6. System-2 Critic-Guided Latent Search & Dynamic Early-Exit Inference Test
# ---------------------------------------------------------------------------
def test_system2_critic_guided_latent_search_and_generate() -> None:
    """Verify System-2 Critic-Guided Latent Search (K=4, tau=0.99), state safety, and telemetry."""
    torch.manual_seed(99)
    device = _get_test_device()

    cfg = SaraMAGConfig.tiny(vocab_size=64, d_model=128, n_heads=4)
    cfg.max_recurrent_steps = 8
    cfg.halt_epsilon = 0.05
    cfg.latent_search_branches = 4
    cfg.latent_search_steps = 2
    model = SaraMAGModel(cfg).to(device=device, dtype=torch.float32)
    model.eval()

    # Make halt_gate sensitive to hidden state so different tokens halt at different steps
    with torch.no_grad():
        model.halt_gate.proj.weight.normal_(0.0, 2.0)
        model.halt_gate.proj.bias.fill_(0.0)

    B, prompt_len, max_new = 3, 12, 8
    prompt = torch.randint(0, cfg.vocab_size, (B, prompt_len), device=device)

    # 6a. Force Critic-Guided Latent Search via high threshold (tau_critic = 0.99)
    gen_out = model.generate(
        input_ids=prompt,
        max_new_tokens=max_new,
        do_sample=False,
        adaptive_halting=True,
        recurrent_steps=cfg.max_recurrent_steps,
        enable_latent_search=True,
        critic_search_threshold=0.99,
        latent_search_branches=4,
        latent_search_steps=2,
    )

    assert gen_out.sequences.shape == (B, prompt_len + max_new)
    assert gen_out.halting_steps.shape == (B, prompt_len + max_new)
    assert gen_out.critic_scores.shape == (B, 1 + max_new)
    assert gen_out.search_triggered_mask.shape == (B, max_new)
    assert gen_out.branch_counts.shape == (B, max_new)

    # Confirm System-2 multi-branch exploration actually triggered across decoded tokens
    assert gen_out.search_triggered_mask.any(), "Expected Critic-Guided Latent Search to trigger!"
    triggered_branches = gen_out.branch_counts[gen_out.search_triggered_mask]
    assert torch.all(triggered_branches == 4), (
        f"Expected branch_counts==4 when triggered, got {triggered_branches}"
    )
    assert torch.isfinite(gen_out.critic_scores).all()
    assert (gen_out.critic_scores >= 0.0).all() and (gen_out.critic_scores <= 1.0).all()

    # 6b. Verify latent_search_step does not mutate parent past_state in-place
    with torch.no_grad():
        prefill = model(prompt, use_cache=True, recurrent_steps=4, adaptive_halting=False)
        assert prefill.past_state is not None
        parent_state = prefill.past_state
        parent_s0_before = parent_state.prelude_states[0].delta_state.S.clone()
        parent_e0_before = parent_state.prelude_states[0].episodic_state.E.clone()

        next_tok = prefill.logits[:, -1:].argmax(dim=-1)
        search_res = model.latent_search_step(
            input_ids=next_tok,
            past_state=parent_state,
            recurrent_steps=4,
            adaptive_halting=False,
            critic_search_threshold=0.99,
            num_branches=4,
            search_steps=2,
        )
        assert torch.equal(parent_state.prelude_states[0].delta_state.S, parent_s0_before), (
            "Parent L1 state was mutated by latent_search_step!"
        )
        assert torch.equal(parent_state.prelude_states[0].episodic_state.E, parent_e0_before), (
            "Parent L2 state was mutated by latent_search_step!"
        )
        assert search_res.search_triggered.all()
        assert torch.all(search_res.branch_counts == 4)
        assert (search_res.winning_branches >= 0).all() and (search_res.winning_branches < 4).all()

    # 6c. Verify exact equivalence between full prefill and token-by-token decode (fixed depth)
    with torch.no_grad():
        full_out = model(
            prompt, use_cache=False, recurrent_steps=4, adaptive_halting=False, use_chunkwise=True
        )
        state = None
        step_logits = []
        for t in range(prompt_len):
            o_t = model(
                prompt[:, t : t + 1],
                past_state=state,
                use_cache=True,
                recurrent_steps=4,
                adaptive_halting=False,
                use_chunkwise=False,
            )
            state = o_t.past_state
            step_logits.append(o_t.logits)
        dec_logits = torch.cat(step_logits, dim=1)

    torch.testing.assert_close(dec_logits, full_out.logits, atol=1e-4, rtol=1e-3)

    print(
        f"\n[System-2 Critic-Guided Search] seq_shape={tuple(gen_out.sequences.shape)} | "
        f"triggered={int(gen_out.search_triggered_mask.sum().item())}/{gen_out.search_triggered_mask.numel()} | "
        f"mean_steps={gen_out.mean_steps:.2f} | "
        f"mean_critic={gen_out.critic_scores.mean().item():.3f} | "
        f"prefill_vs_decode max_diff={(dec_logits - full_out.logits).abs().max().item():.3e}"
    )
