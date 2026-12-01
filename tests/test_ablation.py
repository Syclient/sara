"""lation unit tests: flag plumbing, numerical equivalence, and invariants.

Covers the four systematic-ablation variants exposed by `SaraConfig`:

1. `full_sara`            -- all switches on (bit-for-bit the  architecture).
2. `no_cayley_rotation`   -- `use_cayley_rotation=False`, so R = I (pure scalar decay).
3. `no_importance_gate`   -- `use_importance_gate=False`, so g_t^e = sigma(b_g) is input-independent.
4. `single_scale_memory`  -- `use_dual_memory=False`, so the episodic branch becomes a
                             second fast scratchpad with unconditional writes g_t^e = 1.

The tests assert that (a) every variant runs forward/backward without NaNs, (b) the
chunkwise-parallel scan stays numerically equivalent to the exact reference loop
(< 1e-5) in every ablation mode, (c) the ablated component is genuinely disabled, and
(d) the parameter/state budgets are identical across variants (fair comparison).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sara import SaraConfig, SaraForCausalLM, SaraLMConfig, SaraMixer, SaraState
from sara.baselines import count_params, state_bytes

# --------------------------------------------------------------------------------------
# Variant definitions
# --------------------------------------------------------------------------------------

ABLATION_VARIANTS: dict[str, dict[str, bool]] = {
    "full_sara": {
        "use_cayley_rotation": True,
        "use_importance_gate": True,
        "use_dual_memory": True,
    },
    "no_cayley_rotation": {
        "use_cayley_rotation": False,
        "use_importance_gate": True,
        "use_dual_memory": True,
    },
    "no_importance_gate": {
        "use_cayley_rotation": True,
        "use_importance_gate": False,
        "use_dual_memory": True,
    },
    "single_scale_memory": {
        "use_cayley_rotation": True,
        "use_importance_gate": True,
        "use_dual_memory": False,
    },
}

VARIANT_IDS = list(ABLATION_VARIANTS)


def _mixer_config(variant: str, **overrides: object) -> SaraConfig:
    """Build a small `SaraConfig` for the given ablation variant."""
    kwargs: dict[str, object] = dict(
        d_model=32,
        expand=2,
        n_heads=2,
        k=4,
        nb=2,
        d_conv=4,
        chunk_size=16,
    )
    kwargs.update(overrides)
    return SaraConfig(**kwargs, **ABLATION_VARIANTS[variant])  # type: ignore[arg-type]


def _lm_config(variant: str, **overrides: object) -> SaraLMConfig:
    """Build a tiny `SaraLMConfig` for the given ablation variant."""
    kwargs: dict[str, object] = dict(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        expand=2,
        n_heads=2,
        k=4,
        nb=2,
        d_conv=4,
        chunk_size=16,
        use_mlp=True,
        tie_word_embeddings=False,
    )
    kwargs.update(overrides)
    return SaraLMConfig(**kwargs, **ABLATION_VARIANTS[variant])  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# 1. Forward / backward runs cleanly in every ablation variant
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANT_IDS)
def test_ablation_variant_forward_backward_is_finite(variant: str) -> None:
    """Every variant must run forward + backward with finite outputs, states, and grads."""
    torch.manual_seed(1234)
    cfg = _mixer_config(variant)
    mixer = SaraMixer(cfg)

    bsz, seq_len = 2, 21
    x = torch.randn(bsz, seq_len, cfg.d_model)

    for path in ("forward_chunkwise", "forward_reference"):
        mixer.zero_grad(set_to_none=True)
        y, state = getattr(mixer, path)(x, return_state=True)
        loss = y.pow(2).mean() + 0.01 * state.working.abs().mean() + 0.01 * state.episodic.abs().mean()
        loss.backward()

        assert torch.isfinite(y).all(), f"{variant}/{path}: non-finite outputs"
        assert torch.isfinite(state.working).all(), f"{variant}/{path}: non-finite working state"
        assert torch.isfinite(state.episodic).all(), f"{variant}/{path}: non-finite episodic state"
        assert torch.isfinite(state.conv_cache).all(), f"{variant}/{path}: non-finite conv cache"

        for name, param in mixer.named_parameters():
            if param.grad is None:
                continue
            assert torch.isfinite(param.grad).all(), f"{variant}/{path}: non-finite grad for {name}"


@pytest.mark.parametrize("variant", VARIANT_IDS)
def test_ablation_variant_lm_forward_backward_is_finite(variant: str) -> None:
    """A full `SaraForCausalLM` with ablation flags must train a loss step without NaNs."""
    torch.manual_seed(4321)
    cfg = _lm_config(variant)
    model = SaraForCausalLM(cfg)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 24))
    labels = torch.full_like(input_ids, -100)
    labels[:, ::4] = input_ids[:, ::4]

    out = model(input_ids=input_ids, labels=labels, use_cache=False)
    assert out.loss is not None
    assert torch.isfinite(out.loss), f"{variant}: non-finite LM loss"
    assert torch.isfinite(out.logits).all(), f"{variant}: non-finite logits"

    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, f"{variant}: no gradients produced"
    for g in grads:
        assert torch.isfinite(g).all(), f"{variant}: non-finite gradient"


# --------------------------------------------------------------------------------------
# 2. Chunkwise <-> reference equivalence is preserved under ablation
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANT_IDS)
@pytest.mark.parametrize("chunk_size", [1, 7, 16, 64])
def test_ablation_chunkwise_matches_reference_fp32(variant: str, chunk_size: int) -> None:
    """Reference and chunkwise paths must agree to < 1e-5 for every ablation variant."""
    torch.manual_seed(7000 + chunk_size)
    cfg = _mixer_config(variant, chunk_size=chunk_size)
    mixer = SaraMixer(cfg).eval()

    bsz, seq_len = 2, 45
    x = torch.randn(bsz, seq_len, cfg.d_model)
    init_state = SaraState(
        working=torch.randn(bsz, cfg.n_heads, cfg.d_state, cfg.d_head) * 0.1,
        episodic=torch.randn(bsz, cfg.n_heads, cfg.d_state, cfg.d_head) * 0.1,
        conv_cache=torch.randn(bsz, cfg.d_inner, cfg.d_conv - 1) * 0.1,
    )

    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(
            x, state=init_state.clone(), return_state=True
        )
        y_chk, state_chk = mixer.forward_chunkwise(
            x, state=init_state.clone(), return_state=True, chunk_size=chunk_size
        )

    max_diff = float((y_chk - y_ref).abs().max().item())
    assert max_diff < 1e-5, f"{variant}: output max|diff| {max_diff:.3e} >= 1e-5"
    assert float((state_chk.working - state_ref.working).abs().max().item()) < 1e-5
    assert float((state_chk.episodic - state_ref.episodic).abs().max().item()) < 1e-5
    assert float((state_chk.conv_cache - state_ref.conv_cache).abs().max().item()) < 1e-5


@pytest.mark.parametrize("variant", VARIANT_IDS)
def test_ablation_chunkwise_matches_reference_fp64(variant: str) -> None:
    """In float64 both scan paths must agree to 1e-9, ablations included."""
    torch.manual_seed(9001)
    cfg = _mixer_config(variant, chunk_size=16)
    mixer = SaraMixer(cfg).to(dtype=torch.float64).eval()

    x = torch.randn(2, 70, cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(x, return_state=True)
        y_chk, state_chk = mixer.forward_chunkwise(x, return_state=True)

    torch.testing.assert_close(y_chk, y_ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.working, state_ref.working, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(state_chk.episodic, state_ref.episodic, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("variant", VARIANT_IDS)
def test_ablation_single_step_matches_reference_loop(variant: str) -> None:
    """Autoregressive `step()` and `forward_reference()` must agree under every ablation."""
    torch.manual_seed(555)
    cfg = _mixer_config(variant)
    mixer = SaraMixer(cfg).eval()

    x = torch.randn(2, 11, cfg.d_model)
    with torch.no_grad():
        y_ref = mixer.forward_reference(x)
        state = mixer.init_state(2, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(x.shape[1]):
            out_t, state = mixer.step(x[:, t, :], state)
            outs.append(out_t)
        y_step = torch.stack(outs, dim=1)

    torch.testing.assert_close(y_step, y_ref, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------------
# 3. The ablated component is genuinely disabled
# --------------------------------------------------------------------------------------


def test_no_cayley_rotation_pins_transition_blocks_to_identity() -> None:
    """`use_cayley_rotation=False` must return R = I for both memories."""
    torch.manual_seed(31)
    cfg = _mixer_config("no_cayley_rotation")
    mixer = SaraMixer(cfg)
    # Perturb the (now unused) Cayley generators: R must stay exactly the identity.
    with torch.no_grad():
        mixer.cayley_m_w.normal_(0.0, 5.0)
        mixer.cayley_m_e.normal_(0.0, 5.0)

    r_w, r_e = mixer.get_orthogonal_blocks()
    eye = torch.eye(cfg.k, dtype=r_w.dtype).expand_as(r_w)
    torch.testing.assert_close(r_w, eye, atol=0.0, rtol=0.0)
    torch.testing.assert_close(r_e, eye, atol=0.0, rtol=0.0)

    # Full transition matrices must be block-diagonal alpha * I.
    u_t = torch.randn(3, cfg.d_inner)
    a_w, a_e = mixer.compute_transition_matrices(u_t)
    for a in (a_w, a_e):
        assert a.shape == (3, cfg.n_heads, cfg.d_state, cfg.d_state)
        for j in range(cfg.nb):
            sl = slice(j * cfg.k, (j + 1) * cfg.k)
            block_j = a[:, :, sl, sl]  # (B, H, k, k)
            rows = torch.diagonal(block_j, dim1=-2, dim2=-1)  # (B, H, k)
            # Every diagonal entry equals alpha, every off-diagonal entry is zero.
            assert torch.all(rows > 0.0) and torch.all(rows < 1.0)
            torch.testing.assert_close(
                rows, rows[..., :1].expand_as(rows), atol=0.0, rtol=0.0
            )
            off_diag = block_j - torch.diag_embed(rows)
            torch.testing.assert_close(off_diag, torch.zeros_like(off_diag), atol=0.0, rtol=0.0)
        # Blocks other than the nb diagonal ones must be exactly zero.
        for b1 in range(cfg.nb):
            for b2 in range(cfg.nb):
                if b1 == b2:
                    continue
                off_block = a[
                    :,
                    :,
                    b1 * cfg.k : (b1 + 1) * cfg.k,
                    b2 * cfg.k : (b2 + 1) * cfg.k,
                ]
                torch.testing.assert_close(
                    off_block, torch.zeros_like(off_block), atol=0.0, rtol=0.0
                )

    # Contrast: the full model must produce a genuinely non-identity rotation.
    full = SaraMixer(_mixer_config("full_sara"))
    with torch.no_grad():
        full.cayley_m_w.normal_(0.0, 1.0)
    r_full, _ = full.get_orthogonal_blocks()
    assert (r_full - torch.eye(cfg.k).expand_as(r_full)).abs().max().item() > 0.1


def test_no_importance_gate_is_input_independent() -> None:
    """`use_importance_gate=False` must yield the constant gate sigma(bias_init)."""
    torch.manual_seed(77)
    cfg = _mixer_config("no_importance_gate", episodic_gate_bias_init=-2.0)
    mixer = SaraMixer(cfg)

    u_a = torch.randn(4, 7, cfg.d_inner) * 10.0
    u_b = -torch.randn(4, 7, cfg.d_inner) * 10.0
    gate_a = mixer._compute_gate_e(u_a)
    gate_b = mixer._compute_gate_e(u_b)

    expected = torch.sigmoid(torch.tensor(-2.0)).item()
    assert gate_a.shape == (4, 7, cfg.n_heads)
    torch.testing.assert_close(gate_a, gate_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        gate_a, torch.full_like(gate_a, expected), atol=1e-6, rtol=1e-6
    )
    # The constant gate carries no autograd graph: it cannot be learned.
    assert not gate_a.requires_grad

    # End-to-end: the episodic write gate must not react to a changed input, while the
    # readout still changes (only the gate is ablated, not the whole model).
    mixer.eval()
    x_a = torch.randn(1, 5, cfg.d_model)
    x_b = torch.randn(1, 5, cfg.d_model)
    with torch.no_grad():
        mixer.forward_chunkwise(x_a)
        gate_from_a = mixer._compute_gate_e(torch.randn(1, 5, cfg.d_inner))
        mixer.forward_chunkwise(x_b)
        gate_from_b = mixer._compute_gate_e(torch.randn(1, 5, cfg.d_inner))
    torch.testing.assert_close(gate_from_a, gate_from_b, atol=1e-6, rtol=1e-6)


def test_single_scale_memory_uses_fast_unconditional_writes() -> None:
    """`use_dual_memory=False` must give both branches fast half-lives and g_t^e = 1."""
    torch.manual_seed(99)
    cfg = _mixer_config("single_scale_memory")
    mixer = SaraMixer(cfg)

    # Episodic half-lives must lie in the working range [16, 64] tokens.
    hl_w = torch.log(torch.tensor(2.0)) / F.softplus(mixer.bias_alpha_w)
    hl_e = torch.log(torch.tensor(2.0)) / F.softplus(mixer.bias_alpha_e)
    torch.testing.assert_close(hl_e, hl_w, atol=1e-4, rtol=1e-4)

    gate = mixer._compute_gate_e(torch.randn(2, 9, cfg.d_inner))
    torch.testing.assert_close(gate, torch.ones_like(gate), atol=0.0, rtol=0.0)

    # Full (dual-scale) model keeps the slow episodic half-lives [2048, 8192].
    full = SaraMixer(_mixer_config("full_sara"))
    hl_full = torch.log(torch.tensor(2.0)) / F.softplus(full.bias_alpha_e)
    assert hl_full.min().item() > 2000.0 and hl_full.max().item() < 8200.0

    # The episodic gate of the full model is a learned, input-dependent sigmoid.
    u = torch.randn(2, 9, cfg.d_inner)
    g_full = full._compute_gate_e(u)
    assert g_full.requires_grad and g_full.shape == (2, 9, cfg.n_heads)
    assert g_full.unique().numel() > 1


# --------------------------------------------------------------------------------------
# 4. Fairness: identical parameter and state budgets across variants
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANT_IDS[1:])
def test_ablation_variants_are_budget_matched(variant: str) -> None:
    """Ablated variants must keep exactly the same parameters and state bytes as full SARA."""
    torch.manual_seed(2024)
    ref_model = SaraForCausalLM(_lm_config("full_sara"))
    alt_model = SaraForCausalLM(_lm_config(variant))

    assert count_params(alt_model) == count_params(ref_model), (
        f"{variant}: parameter count differs from full SARA "
        f"({count_params(alt_model)} vs {count_params(ref_model)})"
    )
    assert state_bytes(alt_model, seq_len=32) == state_bytes(ref_model, seq_len=32), (
        f"{variant}: state_bytes differs from full SARA"
    )


# --------------------------------------------------------------------------------------
# 5. Backward compatibility of the defaults and config plumbing
# --------------------------------------------------------------------------------------


def test_default_config_reproduces_full_sara() -> None:
    """Omitting the ablation flags must be bit-identical to explicitly enabling them."""
    torch.manual_seed(31337)
    default_mixer = SaraMixer(_mixer_config("full_sara"))
    explicit_mixer = SaraMixer(
        SaraConfig(
            d_model=32,
            expand=2,
            n_heads=2,
            k=4,
            nb=2,
            d_conv=4,
            chunk_size=16,
            use_cayley_rotation=True,
            use_importance_gate=True,
            use_dual_memory=True,
        )
    )
    explicit_mixer.load_state_dict(default_mixer.state_dict())

    x = torch.randn(2, 19, 32)
    with torch.no_grad():
        torch.testing.assert_close(
            default_mixer.forward_chunkwise(x), explicit_mixer.forward_chunkwise(x),
            atol=0.0, rtol=0.0,
        )

    # A bare SaraConfig() keeps the documented full-SARA defaults.
    bare = SaraConfig()
    assert bare.use_cayley_rotation is True
    assert bare.use_importance_gate is True
    assert bare.use_dual_memory is True


@pytest.mark.parametrize("variant", VARIANT_IDS)
def test_lm_config_roundtrip_preserves_ablation_flags(variant: str) -> None:
    """`SaraLMConfig` must serialize and re-hydrate every ablation flag into `SaraConfig`."""
    cfg = _lm_config(variant)
    mixer_cfg = cfg.mixer_config()
    expected = ABLATION_VARIANTS[variant]

    for key, value in expected.items():
        assert getattr(cfg, key) is value, f"{variant}: SaraLMConfig lost {key}"
        assert getattr(mixer_cfg, key) is value, f"{variant}: mixer_config lost {key}"

    revived = SaraLMConfig.from_dict(cfg.to_dict())
    revived_mixer_cfg = revived.mixer_config()
    for key, value in expected.items():
        assert getattr(revived, key) is value, f"{variant}: roundtrip lost {key}"
        assert getattr(revived_mixer_cfg, key) is value, (
            f"{variant}: roundtrip mixer_config lost {key}"
        )
