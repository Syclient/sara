"""Verification tests for WY Delta-Rule MatMul, Gradient Checkpointing, and CUDA Graph Inference."""

from __future__ import annotations

import gc
from pathlib import Path
import sys
import tempfile
import time

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sara.connectome import SaraConnectome
from sara.core import SaraBrainConfig, SaraBrainForCausalLM, SaraBrainModel, SynapticFastWeights
from sara.core.modeling_sara import _delta_rule_micro_chunk, _delta_rule_micro_chunk_reference
from sara.engine import train_mag1


def _reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


@pytest.mark.parametrize("chunk_len", [1, 16, 32, 64])
def test_wy_delta_rule_numerical_equivalence(chunk_len: int) -> None:
    """Block-parallel WY Delta-Rule must match sequential reference (< 1e-4) in outputs, state, and grads."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123 + chunk_len)
    bsz, n_heads, d_k, d_v = 2, 4, 32, 32

    w0_base = torch.randn(bsz, n_heads, d_v, d_k, device=device, dtype=torch.float32) * 0.2
    q_base = torch.randn(bsz, chunk_len, n_heads, d_k, device=device, dtype=torch.float32)
    q_base = q_base / (q_base.norm(dim=-1, keepdim=True) + 1e-6)
    k_base = torch.randn(bsz, chunk_len, n_heads, d_k, device=device, dtype=torch.float32)
    k_base = k_base / (k_base.norm(dim=-1, keepdim=True) + 1e-6)
    v_base = torch.randn(bsz, chunk_len, n_heads, d_v, device=device, dtype=torch.float32) * 0.5
    lam_base = torch.sigmoid(
        torch.randn(bsz, chunk_len, n_heads, 1, 1, device=device, dtype=torch.float32) + 2.0
    )
    eta_base = 0.25 * torch.sigmoid(
        torch.randn(bsz, chunk_len, n_heads, 1, 1, device=device, dtype=torch.float32)
    )

    grad_y = torch.randn(bsz, chunk_len, n_heads, d_v, device=device, dtype=torch.float32)
    grad_w = torch.randn(bsz, n_heads, d_v, d_k, device=device, dtype=torch.float32)

    # Reference sequential execution
    inputs_ref = [t.clone().detach().requires_grad_(True) for t in (w0_base, q_base, k_base, v_base, lam_base, eta_base)]
    y_ref, w_ref = _delta_rule_micro_chunk_reference(*inputs_ref)
    loss_ref = (y_ref * grad_y).sum() + (w_ref * grad_w).sum()
    loss_ref.backward()

    # Block-parallel WY execution
    inputs_wy = [t.clone().detach().requires_grad_(True) for t in (w0_base, q_base, k_base, v_base, lam_base, eta_base)]
    y_wy, w_wy = _delta_rule_micro_chunk(*inputs_wy)
    loss_wy = (y_wy * grad_y).sum() + (w_wy * grad_w).sum()
    loss_wy.backward()

    assert (y_wy - y_ref).abs().max().item() < 1e-4
    assert (w_wy - w_ref).abs().max().item() < 1e-4

    names = ("w0", "q", "k", "v", "lam", "eta")
    for name, t_ref, t_wy in zip(names, inputs_ref, inputs_wy):
        assert t_ref.grad is not None and t_wy.grad is not None
        diff = (t_wy.grad - t_ref.grad).abs().max().item()
        assert diff < 1e-4, f"WY grad mismatch for {name} (C={chunk_len}): {diff:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for mixed-precision test")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_synaptic_fast_weights_mixed_precision(dtype: torch.dtype) -> None:
    """SynapticFastWeights with WY MatMul produces finite outputs/grads across fp32, bf16, and fp16."""
    cfg = SaraBrainConfig(
        d_model=128,
        n_heads=4,
        head_dim=32,
        state_dim=32,
        fast_key_dim=32,
        fast_val_dim=32,
        chunk_size=32,
        scan_chunk_size=16,
    )
    mod = SynapticFastWeights(cfg).to(device="cuda", dtype=dtype)
    x = torch.randn(2, 48, 128, device="cuda", dtype=dtype, requires_grad=True)
    y, st = mod(x)
    assert torch.isfinite(y).all()
    assert torch.isfinite(st).all()
    y.float().pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in mod.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX 3060 CUDA required")
def test_gradient_checkpointing_t2048_vram_and_grads() -> None:
    """Full-scale SaraConnectome single-pass T=2048 B=1 Fwd+Bwd must fit < 7.2 GB VRAM with finite grads."""
    assert SaraBrainModel is SaraBrainForCausalLM
    _reset_cuda()
    torch.cuda.set_per_process_memory_fraction(0.85, 0)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=True)
    connectome = SaraConnectome(config=cfg).to(device="cuda", dtype=torch.bfloat16)

    assert connectome.core.count_unique_parameters(trainable_only=False) == 349_436_162
    assert connectome.count_unique_parameters(trainable_only=False) < SaraConnectome.MAX_PARAM_BUDGET

    connectome.gradient_checkpointing_disable()
    assert connectome.gradient_checkpointing is False
    connectome.gradient_checkpointing_enable()
    assert connectome.gradient_checkpointing is True
    assert all(layer.gradient_checkpointing for layer in connectome.core.layers)

    connectome.train()
    connectome.config.max_think_steps = 1

    try:
        input_ids = torch.randint(0, cfg.vocab_size, (1, 2048), device="cuda")
        _reset_cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = connectome.forward_step(
                input_ids,
                labels=input_ids,
                aux_pred_weight=0.1,
                allow_replay_push=False,
            )
        assert out.loss is not None and torch.isfinite(out.loss).item()
        out.loss.backward()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        assert peak_mb < 7.2 * 1024.0, f"Peak VRAM {peak_mb:.2f} MB exceeded 7.2 GB limit"

        for sub_name, sub_mod in (
            ("core", connectome.core),
            ("neuromodulator_bus", connectome.neuromodulator_bus),
            ("predictive_cortex", connectome.predictive_cortex),
            ("metacognitive_lobe", connectome.metacognitive_lobe),
        ):
            grad_norms = [
                p.grad.detach().float().norm().item()
                for p in sub_mod.parameters()
                if p.requires_grad and p.grad is not None
            ]
            assert grad_norms, f"No gradients arrived at {sub_name}"
            assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
            assert any(g > 0.0 for g in grad_norms), f"All grads zero in {sub_name}"
    finally:
        connectome.config.max_think_steps = 8
        connectome.zero_grad(set_to_none=True)
        del connectome
        _reset_cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX 3060 CUDA required")
def test_compiled_inference_parity_o1_and_speedup() -> None:
    """compile_for_inference falls back cleanly on Windows, matches eager parity, preserves O(1), and speeds up decode."""
    _reset_cuda()
    torch.cuda.set_per_process_memory_fraction(0.85, 0)

    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=True)
    connectome = SaraConnectome(config=cfg).to(device="cuda", dtype=torch.bfloat16)
    connectome.eval()

    try:
        base_param_count = connectome.count_unique_parameters(trainable_only=False)
        assert base_param_count < SaraConnectome.MAX_PARAM_BUDGET
        runner = connectome.compile_for_inference(
            mode="reduce-overhead",
            batch_size=1,
            warmup_budgets=[1, 4],
        )
        assert runner.backend in {"inductor", "cuda_graph", "compile_cudagraphs", "eager"}
        assert connectome.count_unique_parameters(trainable_only=False) == base_param_count

        # Parity check for fixed_budget=1, deep dynamic routing, and matching fixed budget
        for mode_label in ("reflex", "deep"):
            s0 = connectome.init_brain_state(1, device="cuda", dtype=torch.bfloat16)
            if mode_label == "deep":
                s0.expected_state.fill_(2.5)
                s0.past_states["hippocampal_states"] = [
                    torch.full_like(s, 3.0) for s in s0.past_states["hippocampal_states"]
                ]
                connectome.config.max_think_steps = 4
            else:
                connectome.config.max_think_steps = 1
            tok = torch.randint(0, cfg.vocab_size, (1, 1), device="cuda")

            with torch.no_grad():
                eager_out = connectome.forward_step(
                    tok,
                    state=s0,
                    enable_rollback=False,
                    allow_replay_push=False,
                )
                eager_budget = int(eager_out.aux_metrics["thinking_budget"])
                comp_fixed = runner.step(
                    tok,
                    state=s0,
                    fixed_budget=eager_budget,
                    return_aux_metrics=True,
                )
                comp_dyn = runner.step(
                    tok,
                    state=s0,
                    fixed_budget=None,
                    return_aux_metrics=True,
                )

            assert eager_out.logits is not None and comp_fixed.logits is not None and comp_dyn.logits is not None
            assert int(comp_dyn.aux_metrics["thinking_budget"]) == eager_budget
            for tag, c_out in (("fixed", comp_fixed), ("dynamic", comp_dyn)):
                cos = F.cosine_similarity(
                    eager_out.logits.view(1, -1).float(),
                    c_out.logits.view(1, -1).float(),
                    dim=-1,
                ).item()
                assert cos > 0.999, (
                    f"Logits cosine similarity too low ({mode_label}/{tag}, budget={eager_budget}): {cos:.6f}"
                )
                assert torch.isfinite(c_out.logits).all()
                assert c_out.state.is_finite()

        # O(1) constant state footprint + speedup benchmark
        connectome.config.max_think_steps = 1
        tok = torch.randint(0, cfg.vocab_size, (1, 1), device="cuda")

        st_eager = connectome.init_brain_state(1, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            for _ in range(5):
                st_eager = connectome.forward_step(tok, state=st_eager, enable_rollback=False, allow_replay_push=False).state
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                st_eager = connectome.forward_step(tok, state=st_eager, enable_rollback=False, allow_replay_push=False).state
            torch.cuda.synchronize()
            eager_elapsed = time.perf_counter() - t0

        st_comp = connectome.init_brain_state(1, device="cuda", dtype=torch.bfloat16)
        expected_bytes = connectome.total_state_nbytes(st_comp)
        with torch.no_grad():
            for _ in range(10):
                st_comp = runner.step(tok, state=st_comp, fixed_budget=1, return_aux_metrics=False).state
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(30):
                st_comp = runner.step(tok, state=st_comp, fixed_budget=1, return_aux_metrics=False).state
                assert connectome.total_state_nbytes(st_comp) == expected_bytes
            torch.cuda.synchronize()
            comp_elapsed = time.perf_counter() - t1

        eager_tok_s = 30.0 / eager_elapsed
        comp_tok_s = 30.0 / comp_elapsed
        assert comp_tok_s > eager_tok_s, (
            f"Expected compiled decode ({comp_tok_s:.1f} tok/s) > eager ({eager_tok_s:.1f} tok/s)"
        )

        # generate_with_thinking integration
        prompt = torch.randint(0, cfg.vocab_size, (1, 16), device="cuda")
        gen_res = connectome.generate_with_thinking(
            prompt,
            max_new_tokens=6,
            temperature=0.0,
            enable_rollback=False,
        )
        assert gen_res["output_ids"].shape[0] == 1
        assert gen_res["output_ids"].shape[1] >= 16

        connectome.disable_compiled_inference()
    finally:
        del connectome
        _reset_cuda()


def test_train_mag1_gradient_checkpointing_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """train_mag1 CLI exposes --gradient-checkpointing (default True) / --no-gradient-checkpointing."""
    monkeypatch.setattr(sys, "argv", ["train_mag1.py", "--dry-run"])
    args_default = train_mag1.parse_args()
    assert args_default.gradient_checkpointing is True

    monkeypatch.setattr(sys, "argv", ["train_mag1.py", "--dry-run", "--no-gradient-checkpointing"])
    args_no_gc = train_mag1.parse_args()
    assert args_no_gc.gradient_checkpointing is False

    small_cfg = SaraBrainConfig(
        vocab_size=1024,
        d_model=128,
        ffn_hidden_dim=256,
        n_layers=2,
        n_heads=4,
        head_dim=32,
        state_dim=32,
        gate_rank=32,
        fast_bottleneck_dim=64,
        fast_key_dim=32,
        fast_val_dim=32,
        think_start_layer=1,
        max_think_steps=2,
        verifier_hidden_dim=64,
        halting_hidden_dim=32,
        chunk_size=32,
        scan_chunk_size=16,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        res = train_mag1.run_training(
            dry_run=True,
            seq_len=64,
            max_steps=1,
            warmup_steps=1,
            checkpoint_dir=tmpdir,
            dtype_str="fp32",
            use_connectome=True,
            gradient_checkpointing=True,
            config=small_cfg,
        )
        assert res["nan_count"] == 0
        assert res["inf_count"] == 0
        assert res["checkpoint_path"].exists()
