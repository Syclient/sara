"""it tests: delta-rule write, write normalization, and hybrid local attention.

Covers the three architectural upgrades added on top of the core:

1. **Delta rule** (`use_delta_rule=True`): the error-correcting write
   ``S_t = A_t S_{t-1} + g_t B_t (x_t - C_t^T A_t S_{t-1})^T`` must be numerically
   identical on the recurrent (`step`/`forward_reference`) and chunkwise
   (`forward_chunkwise`) paths, stay finite, and carry gradients.
2. **Write normalization** (`write_norm="one_minus_alpha"`): the ``(1 - alpha)``
   per-block scaling must be identical on all three execution paths and must keep
   long-context states bounded.
3. **Hybrid local attention** (`hybrid_local_attn_layers`): an O(W) sliding-window
   causal branch that is cache-compatible (prefill == full forward, step == full
   forward) and strictly window-limited.

Plus the public SDK surface: `import sara`, `save_pretrained` / `from_pretrained`.
"""

from __future__ import annotations

import math

import pytest
import torch

import sara
from sara import (
    SaraCache,
    SaraConfig,
    SaraForCausalLM,
    SaraLMConfig,
    SaraLocalAttention,
    SaraMixer,
    SaraState,
)
from sara.baselines import count_params, state_bytes


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _mixer_config(**overrides: object) -> SaraConfig:
    kwargs: dict[str, object] = dict(
        d_model=32,
        expand=2,
        n_heads=2,
        k=4,
        nb=2,
        d_conv=4,
        chunk_size=8,
    )
    kwargs.update(overrides)
    return SaraConfig(**kwargs)  # type: ignore[arg-type]


def _lm_config(**overrides: object) -> SaraLMConfig:
    kwargs: dict[str, object] = dict(
        vocab_size=64,
        d_model=32,
        n_layers=3,
        expand=2,
        n_heads=2,
        k=4,
        nb=2,
        d_conv=4,
        chunk_size=8,
        use_mlp=True,
        tie_word_embeddings=False,
    )
    kwargs.update(overrides)
    return SaraLMConfig(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# 1. Delta-rule write
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 5, 8, 64])
def test_delta_rule_reference_equals_chunkwise_fp32(chunk_size: int) -> None:
    """The delta rule must agree (< 1e-5) between the recurrent and scan paths."""
    torch.manual_seed(11 + chunk_size)
    cfg = _mixer_config(use_delta_rule=True, chunk_size=chunk_size)
    mixer = SaraMixer(cfg).eval()

    bsz, seq_len = 2, 37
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

    assert (y_chk - y_ref).abs().max().item() < 1e-5
    assert (state_chk.working - state_ref.working).abs().max().item() < 1e-5
    assert (state_chk.episodic - state_ref.episodic).abs().max().item() < 1e-5


def test_delta_rule_reference_equals_chunkwise_fp64() -> None:
    """In float64 the delta-rule paths must agree to 1e-9."""
    torch.manual_seed(123)
    cfg = _mixer_config(use_delta_rule=True, chunk_size=8)
    mixer = SaraMixer(cfg).to(dtype=torch.float64).eval()
    x = torch.randn(2, 25, cfg.d_model, dtype=torch.float64)

    with torch.no_grad():
        y_ref = mixer.forward_reference(x)
        y_chk = mixer.forward_chunkwise(x)
    torch.testing.assert_close(y_chk, y_ref, atol=1e-9, rtol=1e-9)


def test_delta_rule_differs_from_additive_write() -> None:
    """Enabling the delta rule must actually change the recurrence output."""
    torch.manual_seed(7)
    additive = SaraMixer(_mixer_config(use_delta_rule=False)).eval()
    delta = SaraMixer(_mixer_config(use_delta_rule=True)).eval()
    delta.load_state_dict(additive.state_dict())

    x = torch.randn(2, 16, 32)
    with torch.no_grad():
        y_add = additive.forward_chunkwise(x)
        y_delta = delta.forward_chunkwise(x)
    assert (y_add - y_delta).abs().max().item() > 1e-4


def test_delta_rule_overwrites_repeated_key() -> None:
    """A repeated key must overwrite its stored value instead of accumulating it."""
    torch.manual_seed(21)
    cfg = _mixer_config(use_delta_rule=True, chunk_size=4)
    mixer = SaraMixer(cfg).eval()

    bsz, seq_len, h, p, nb, k = 1, 2, cfg.n_heads, cfg.d_head, cfg.nb, cfg.k
    n = cfg.d_state

    # A single (key, value) pair written twice with the same B_t and different x_t,
    # with a *zero* decay so nothing is forgotten between writes.
    b = torch.zeros(bsz, seq_len, h, n)
    c = torch.zeros(bsz, seq_len, h, n)
    b[:, :, :, 0] = 1.0  # only the first state coordinate is written/read
    c[:, :, :, 0] = 1.0
    alpha = torch.ones(bsz, seq_len, h, nb)  # no decay / no rotation power accumulation
    g = torch.ones(bsz, seq_len, h)
    r = torch.eye(k).expand(h, nb, k, k)
    x = torch.zeros(bsz, seq_len, h, p)
    x[:, 0, :, 0] = 1.0
    x[:, 1, :, 0] = 5.0  # same key, new value -> should overwrite

    from sara.scan import ssm_scan_delta

    y, final = ssm_scan_delta(x, b, c, alpha, g, r)
    stored = final.reshape(bsz, h, n, p)[0, :, 0, 0]
    # Additive write would give 6.0; the delta rule stores the latest value only.
    torch.testing.assert_close(stored, torch.full_like(stored, 5.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y[0, 1, :, 0], torch.full_like(stored, 5.0), atol=1e-5, rtol=1e-5)


def test_delta_rule_guard_is_non_expansive() -> None:
    """The delta write must never amplify the state along anti-correlated keys.

    With independent write/read projections, `b . c` can be negative; the raw
    update would then expand by `(1 + g)` per token and overflow on long
    sequences. The guard clamps the coefficient to `[0, g]`, so a perfectly
    anti-correlated key pair writes nothing at all and the state stays bounded.
    """
    from sara.scan import delta_rule_write

    bsz, h, n, p = 1, 1, 4, 2
    b = torch.zeros(bsz, h, n)
    c = torch.zeros(bsz, h, n)
    b[..., 0] = 1.0
    c[..., 0] = -1.0  # anti-correlated: b . c = -1
    x = torch.ones(bsz, h, p)
    state = torch.ones(bsz, h, n, p)
    gate = torch.ones(bsz, h)

    write = delta_rule_write(b, c, x, state, gate)
    assert torch.count_nonzero(write) == 0, "anti-correlated keys must not write"

    # Aligned keys (b . c = +1) write a full residual, not more than the residual.
    c_aligned = -c
    write_aligned = delta_rule_write(b, c_aligned, x, state, gate)
    assert torch.allclose(write_aligned, torch.zeros_like(write_aligned))  # prediction == x

    # Long repeated application must stay bounded (no exponential blow-up).
    b2 = torch.zeros(bsz, h, n)
    c2 = torch.zeros(bsz, h, n)
    b2[..., 0] = -3.0
    c2[..., 0] = 7.0
    current = torch.ones(bsz, h, n, p)
    for _ in range(500):
        current = current + delta_rule_write(b2, c2, x, current, gate)
    assert torch.isfinite(current).all()
    assert current.abs().max().item() < 1e3


@pytest.mark.parametrize("write_norm", ["none", "one_minus_alpha"])
def test_delta_rule_forward_backward_is_finite(write_norm: str) -> None:
    """Delta-rule forward/backward must stay finite and produce non-zero gradients."""
    torch.manual_seed(31)
    cfg = _mixer_config(use_delta_rule=True, write_norm=write_norm)
    mixer = SaraMixer(cfg)

    x = torch.randn(2, 15, cfg.d_model)
    y, state = mixer.forward_chunkwise(x, return_state=True)
    loss = y.pow(2).mean() + state.working.abs().mean()
    loss.backward()

    assert torch.isfinite(y).all()
    assert torch.isfinite(state.working).all()
    grads = {n: p.grad for n, p in mixer.named_parameters() if p.grad is not None}
    assert grads, "delta rule produced no gradients"
    for name, grad in grads.items():
        assert torch.isfinite(grad).all(), f"non-finite grad for {name}"
    # The write path must receive gradient signal.
    assert mixer.proj_b_w.weight.grad is not None
    assert mixer.proj_b_w.weight.grad.abs().sum().item() > 0.0


def test_delta_rule_lm_training_step_is_finite() -> None:
    """A full SaraForCausalLM with the delta rule must take a clean loss step."""
    torch.manual_seed(41)
    model = SaraForCausalLM(_lm_config(use_delta_rule=True))
    ids = torch.randint(0, 64, (2, 20))
    labels = torch.full_like(ids, -100)
    labels[:, ::3] = ids[:, ::3]

    out = model(input_ids=ids, labels=labels, use_cache=False)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_delta_rule_default_off_preserves_additive_model() -> None:
    """`use_delta_rule` must default to False so behaviour is untouched."""
    assert SaraConfig().use_delta_rule is False
    assert SaraLMConfig(vocab_size=16, d_model=32, n_heads=2).use_delta_rule is False

    torch.manual_seed(3)
    default_mixer = SaraMixer(_mixer_config())
    explicit_mixer = SaraMixer(_mixer_config(use_delta_rule=False))
    explicit_mixer.load_state_dict(default_mixer.state_dict())
    x = torch.randn(2, 11, 32)
    with torch.no_grad():
        torch.testing.assert_close(
            default_mixer.forward_chunkwise(x),
            explicit_mixer.forward_chunkwise(x),
            atol=0.0,
            rtol=0.0,
        )


# --------------------------------------------------------------------------------------
# 2. Write normalization ("one_minus_alpha")
# --------------------------------------------------------------------------------------


def test_write_norm_equivalent_across_all_three_paths() -> None:
    """`one_minus_alpha` must match (< 1e-5) on step, reference and chunkwise paths."""
    torch.manual_seed(55)
    cfg = _mixer_config(write_norm="one_minus_alpha", chunk_size=7)
    mixer = SaraMixer(cfg).eval()
    x = torch.randn(2, 30, cfg.d_model)

    with torch.no_grad():
        y_ref, state_ref = mixer.forward_reference(x, return_state=True)
        y_chk, state_chk = mixer.forward_chunkwise(x, return_state=True)

        state = mixer.init_state(2)
        outs = []
        for t in range(x.shape[1]):
            out_t, state = mixer.step(x[:, t, :], state)
            outs.append(out_t)
        y_step = torch.stack(outs, dim=1)

    assert (y_chk - y_ref).abs().max().item() < 1e-5
    assert (y_step - y_ref).abs().max().item() < 1e-5
    assert (state_chk.working - state_ref.working).abs().max().item() < 1e-5


def test_write_norm_folds_one_minus_alpha_into_b() -> None:
    """The write-norm helper must scale each block's keys by exactly (1 - alpha)."""
    torch.manual_seed(66)
    cfg = _mixer_config(write_norm="one_minus_alpha")
    mixer = SaraMixer(cfg)

    b = torch.randn(2, cfg.n_heads, cfg.d_state)
    alpha = torch.rand(2, cfg.n_heads, cfg.nb) * 0.5 + 0.1
    scaled = mixer._apply_write_norm(b, alpha)

    expected = b.reshape(2, cfg.n_heads, cfg.nb, cfg.k) * (1.0 - alpha).unsqueeze(-1)
    torch.testing.assert_close(scaled, expected.reshape_as(scaled), atol=1e-6, rtol=1e-6)

    # write_norm="none" must be a strict pass-through.
    passthrough = SaraMixer(_mixer_config(write_norm="none"))._apply_write_norm(b, alpha)
    torch.testing.assert_close(passthrough, b, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("write_norm", ["none", "one_minus_alpha"])
def test_write_norm_long_context_stability(write_norm: str) -> None:
    """Long-context chunkwise and recurrent runs must stay finite and bounded."""
    torch.manual_seed(77)
    cfg = _mixer_config(write_norm=write_norm, chunk_size=32)
    mixer = SaraMixer(cfg).eval()

    seq_len = 1200
    x = torch.randn(1, seq_len, cfg.d_model)
    with torch.no_grad():
        y_chk, state_chk = mixer.forward_chunkwise(x, return_state=True)
        y_ref, state_ref = mixer.forward_reference(x[:, :200], return_state=True)

    for tensor in (y_chk, state_chk.working, state_chk.episodic, y_ref):
        assert torch.isfinite(tensor).all(), f"non-finite tensor for write_norm={write_norm}"
    assert y_chk.abs().max().item() < 1e4
    # Working memory keeps a short half-life, so it must stay bounded over 1200 tokens.
    assert state_chk.working.abs().max().item() < 1e4


# --------------------------------------------------------------------------------------
# 3. Hybrid local attention
# --------------------------------------------------------------------------------------


def test_hybrid_config_validation() -> None:
    """Out-of-range hybrid layer indices and bad windows must raise."""
    with pytest.raises(ValueError, match="out-of-range"):
        _lm_config(n_layers=2, hybrid_local_attn_layers=(2,))
    with pytest.raises(ValueError, match="local_attn_window"):
        _lm_config(local_attn_window=0)
    cfg = _lm_config(hybrid_local_attn_layers=[1])
    assert cfg.hybrid_local_attn_layers == (1,)
    assert cfg.mixer_config().hybrid_local_attn_layers == (1,)


def test_hybrid_default_is_pure_ssm() -> None:
    """Default configuration must contain no attention parameters at all."""
    model = SaraForCausalLM(_lm_config())
    assert all(
        not isinstance(module, SaraLocalAttention) for module in model.modules()
    )
    assert all(block.local_attn is None for block in model.model.layers)


def test_hybrid_attention_is_window_limited() -> None:
    """A query may only see the last W tokens: perturbing older tokens changes nothing."""
    torch.manual_seed(88)
    window = 8
    cfg = _lm_config(local_attn_window=window)
    attn = SaraLocalAttention(cfg).eval()

    x = torch.randn(1, 20, cfg.d_model)
    with torch.no_grad():
        base = attn(x)
        perturbed = x.clone()
        # Position 0 is more than `window` tokens behind every position >= window.
        perturbed[:, 0, :] += 10.0
        changed = attn(perturbed)

    diff = (changed - base).abs()
    assert diff[:, window:, :].max().item() < 1e-5, "attention leaked beyond the window"
    assert diff[:, :window, :].max().item() > 1e-4, "early positions should change"


def test_hybrid_attention_prefill_matches_full_forward() -> None:
    """Cached prefill and an uncached full forward must be identical."""
    torch.manual_seed(99)
    model = SaraForCausalLM(
        _lm_config(hybrid_local_attn_layers=(1,), local_attn_window=8)
    ).eval()
    ids = torch.randint(0, 64, (2, 17))

    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits
        cache = model.init_cache(2)
        prefill = model(input_ids=ids, cache=cache, use_cache=True).logits
    torch.testing.assert_close(prefill, full, atol=1e-6, rtol=1e-6)


def test_hybrid_attention_step_matches_full_forward() -> None:
    """Single-token `step()` decoding must reproduce an uncached full forward."""
    torch.manual_seed(111)
    model = SaraForCausalLM(
        _lm_config(hybrid_local_attn_layers=(0, 2), local_attn_window=4)
    ).eval()

    ids = torch.randint(0, 64, (2, 21))
    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits[:, -1]
        cache = model.init_cache(2)
        model(input_ids=ids[:, :-1], cache=cache, use_cache=True)
        step_logits, _ = model.step(ids[:, -1], cache=cache)
    torch.testing.assert_close(
        step_logits.squeeze(1), full, atol=1e-5, rtol=1e-5
    )


def test_hybrid_generate_matches_uncached_greedy_decode() -> None:
    """`generate()` (chunkwise prefill + recurrent decode) must match a naive loop."""
    torch.manual_seed(222)
    model = SaraForCausalLM(
        _lm_config(hybrid_local_attn_layers=(2,), local_attn_window=6)
    ).eval()
    prompt = torch.randint(0, 64, (1, 10))
    max_new = 4

    generated = sara.generate(model, prompt, max_new_tokens=max_new, do_sample=False)

    manual = prompt
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(input_ids=manual, use_cache=False).logits[:, -1]
            manual = torch.cat([manual, logits.argmax(dim=-1, keepdim=True)], dim=1)

    torch.testing.assert_close(generated, manual)


def test_hybrid_cache_allocates_and_resets_local_state() -> None:
    """Only hybrid layers get a KV cache, and `reset()` clears it."""
    cfg = _lm_config(hybrid_local_attn_layers=(1,), local_attn_window=8)
    cache = SaraCache.zeros(cfg, batch_size=2)
    assert cache.states[0] is not None and cache.states[0].local_attn is None
    assert cache.states[1] is not None and cache.states[1].local_attn is not None

    local = cache.states[1].local_attn
    assert local.k.shape == (2, cfg.n_heads, 8, cfg.d_model // cfg.n_heads)
    assert local.filled == 0

    local.k.fill_(1.0)
    local.v.fill_(1.0)
    local.filled = 3
    cache.reset()
    assert local.filled == 0
    assert torch.count_nonzero(local.k) == 0 and torch.count_nonzero(local.v) == 0


def test_hybrid_state_clone_and_detach_keep_local_cache() -> None:
    """`SaraState.clone()` / `detach()` must deep-copy the hybrid KV cache."""
    cfg = _lm_config(hybrid_local_attn_layers=(0,), local_attn_window=4)
    cache = SaraCache.zeros(cfg, batch_size=1)
    state = cache.states[0]
    assert state is not None and state.local_attn is not None

    state.local_attn.k.fill_(2.0)
    state.local_attn.filled = 2

    cloned = state.clone()
    assert cloned.local_attn is not None
    assert cloned.local_attn.filled == 2
    cloned.local_attn.k.fill_(0.0)
    assert state.local_attn.k.abs().max().item() == 2.0, "clone is not a deep copy"

    detached = state.detach()
    assert detached.local_attn is not None
    assert not detached.local_attn.k.requires_grad


def test_hybrid_state_bytes_accounts_for_window() -> None:
    """`state_bytes` must include the O(W) hybrid KV cache."""
    base = SaraForCausalLM(_lm_config())
    hybrid = SaraForCausalLM(_lm_config(hybrid_local_attn_layers=(1,), local_attn_window=16))
    assert state_bytes(hybrid, seq_len=32) > state_bytes(base, seq_len=32)
    extra = state_bytes(hybrid, seq_len=32) - state_bytes(base, seq_len=32)
    cfg = hybrid.config
    expected = 2 * cfg.n_heads * 16 * (cfg.d_model // cfg.n_heads) * 4
    assert extra == expected


def test_hybrid_forward_backward_is_finite() -> None:
    """Hybrid forward/backward must be finite and produce gradients on the attention."""
    torch.manual_seed(333)
    model = SaraForCausalLM(
        _lm_config(hybrid_local_attn_layers=(1,), local_attn_window=8, use_delta_rule=True)
    )
    ids = torch.randint(0, 64, (2, 24))
    labels = torch.full_like(ids, -100)
    labels[:, ::2] = ids[:, ::2]

    out = model(input_ids=ids, labels=labels, use_cache=False)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    attn = model.model.layers[1].local_attn
    assert attn is not None
    for name, param in attn.named_parameters():
        assert param.grad is not None, f"no gradient for local_attn.{name}"
        assert torch.isfinite(param.grad).all()


# --------------------------------------------------------------------------------------
# 4. SDK surface: `import sara` and Hugging Face round-trip
# --------------------------------------------------------------------------------------


def test_sdk_public_surface() -> None:
    """`import sara` must expose the documented architecture classes and metadata."""
    expected = [
        "SaraConfig",
        "SaraLMConfig",
        "SaraState",
        "SaraCache",
        "SaraMixer",
        "SaraBlock",
        "SaraSwiGLUMLP",
        "SaraPreTrainedModel",
        "SaraModel",
        "SaraForCausalLM",
    ]
    for name in expected:
        assert hasattr(sara, name), f"sara.{name} is missing"
        assert name in sara.__all__, f"{name} missing from __all__"
    assert sara.__version__ == "0.1.0"
    assert sara.__author__ == "Syclient Labs"


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"use_delta_rule": True},
        {"hybrid_local_attn_layers": (1,)},
        {"use_delta_rule": True, "hybrid_local_attn_layers": (0, 2), "write_norm": "one_minus_alpha"},
    ],
)
def test_save_and_load_pretrained_roundtrip(tmp_path, overrides: dict) -> None:
    """`save_pretrained` / `from_pretrained` must preserve config and weights exactly."""
    torch.manual_seed(444)
    cfg = _lm_config(**overrides)
    model = SaraForCausalLM(cfg).eval()

    ids = torch.randint(0, 64, (1, 9))
    with torch.no_grad():
        before = model(input_ids=ids, use_cache=False).logits

    model.save_pretrained(tmp_path / "ckpt")
    restored = SaraForCausalLM.from_pretrained(tmp_path / "ckpt").eval()

    for key, value in overrides.items():
        assert getattr(restored.config, key) == value, f"{key} lost in roundtrip"
    assert count_params(restored) == count_params(model)

    with torch.no_grad():
        after = restored(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(after, before, atol=1e-6, rtol=1e-6)
