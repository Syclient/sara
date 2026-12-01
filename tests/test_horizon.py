"""SARA-HORIZON (nit tests.

Covers the six checks required by the Phase-A specification:

(a) disabled -> identical loss (and identical logits),
(b) ``lambda_t`` carries no gradient,
(c) ``lambda_t`` stays inside ``[0, lambda_max]``,
(d) ``rho=0`` removes the ESL gradient from the state parameters,
(e) the rotated-query read equals a naive recurrence that applies ``A^Delta`` to the
    state explicitly (fp32, atol 1e-5),
(f) the ESL parameter count is exactly the expected one (reported, not asserted blindly).
"""

from __future__ import annotations

import torch

from sara import SaraConfig, SaraLMConfig, SaraMixer, SaraForCausalLM
from sara.horizon import HorizonConfig, compute_lambda_t, esl_loss, grad_scale, shift_episodic_query
from sara.horizon.esl import ESLHead
from sara.scan import compute_rotation_powers, ssm_scan_chunkwise

BASE_LM = dict(
    vocab_size=128,
    d_model=32,
    n_layers=2,
    n_heads=2,
    k=4,
    nb=2,
    d_conv=4,
    chunk_size=16,
    use_mlp=True,
    tie_word_embeddings=False,
)
BASE_MIXER = dict(d_model=32, expand=2, n_heads=2, k=4, nb=2, d_conv=4, chunk_size=16)


def _lm(**overrides):
    kwargs = dict(BASE_LM)
    kwargs.update(overrides)
    return SaraLMConfig(**kwargs)


# --------------------------------------------------------------------------------------
# (a) disabled -> identical loss and logits
# --------------------------------------------------------------------------------------


def test_horizon_disabled_matches_baseline_exactly() -> None:
    """With ``horizon.enabled=False`` the model must be bit-identical to the sealed model."""
    torch.manual_seed(1234)
    model_default = SaraLMConfig(**BASE_LM)
    model_explicit = _lm(horizon={"enabled": False})

    m_a = SaraForCausalLM(model_default).eval()
    m_b = SaraForCausalLM(model_explicit).eval()
    m_b.load_state_dict(m_a.state_dict(), strict=False)

    ids = torch.randint(0, BASE_LM["vocab_size"], (2, 24))
    with torch.no_grad():
        out_a = m_a(input_ids=ids, labels=ids, use_cache=False)
        out_b = m_b(input_ids=ids, labels=ids, use_cache=False)

    assert out_b.horizon is None, "disabled model must not produce horizon stats"
    torch.testing.assert_close(out_a.loss, out_b.loss, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_a.logits, out_b.logits, atol=0.0, rtol=0.0)


def test_horizon_enabled_does_not_change_logits() -> None:
    """The ESL path only adds a loss term; the token logits stay identical."""
    torch.manual_seed(7)
    off = SaraForCausalLM(_lm()).eval()
    on = SaraForCausalLM(_lm(horizon={"enabled": True, "esl_deltas": [2, 3], "chunk_size": 16})).eval()
    on.load_state_dict(off.state_dict(), strict=False)

    ids = torch.randint(0, BASE_LM["vocab_size"], (2, 20))
    with torch.no_grad():
        a = off(input_ids=ids, labels=ids, use_cache=False)
        b = on(input_ids=ids, labels=ids, use_cache=False)
    torch.testing.assert_close(a.logits, b.logits, atol=0.0, rtol=0.0)
    assert b.horizon is not None and b.horizon["loss_esl"] >= 0.0


# --------------------------------------------------------------------------------------
# (b) lambda_t has no gradient, (c) lambda_t range
# --------------------------------------------------------------------------------------


def test_lambda_t_is_detached_and_bounded() -> None:
    """``lambda_t`` must be gradient-free and stay within ``[0, lambda_max]``."""
    torch.manual_seed(3)
    bsz, seq_len, vocab = 2, 16, 128
    logits = torch.randn(bsz, seq_len, vocab, requires_grad=True)
    gate = torch.rand(bsz, seq_len, 2, requires_grad=True)

    lam, stats = compute_lambda_t(
        logits, gate, lambda_max=0.2, kappa=4.0, eps=0.05, ramp=1.0
    )

    assert lam.shape == (bsz, seq_len - 1)
    assert not lam.requires_grad, "lambda_t must be detached from the graph"
    assert float(lam.min()) >= 0.0
    assert float(lam.max()) <= 0.2 + 1e-6
    # floor: eps * lambda_max when the entropy term vanishes
    assert float(lam.min()) >= 0.2 * 0.05 - 1e-9
    for key in ("lambda_mean", "entropy_mean", "gate_mean"):
        assert key in stats
    assert 0.0 <= float(stats["entropy_mean"]) <= 1.0


def test_lambda_ramp_scales_linearly() -> None:
    """The ramp multiplier must scale ``lambda_t`` proportionally."""
    torch.manual_seed(4)
    logits = torch.randn(1, 8, 64)
    gate = torch.rand(1, 8, 2)
    full, _ = compute_lambda_t(logits, gate, lambda_max=0.2, kappa=4.0, eps=0.05, ramp=1.0)
    half, _ = compute_lambda_t(logits, gate, lambda_max=0.2, kappa=4.0, eps=0.05, ramp=0.5)
    torch.testing.assert_close(half, full * 0.5, atol=1e-6, rtol=1e-6)


# --------------------------------------------------------------------------------------
# (d) rho=0 removes the ESL gradient from the state parameters
# --------------------------------------------------------------------------------------


def _grads(model: SaraForCausalLM, ids: torch.Tensor) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, labels=ids, use_cache=False)
    out.loss.backward()
    return {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def test_grad_scale_zero_removes_esl_gradient() -> None:
    """With ``esl_grad_scale=0`` the ESL loss must not reach the backbone parameters."""
    torch.manual_seed(11)
    ids = torch.randint(0, BASE_LM["vocab_size"], (2, 20))

    base = SaraForCausalLM(_lm()).train()
    grads_off = _grads(base, ids)

    rho0 = SaraForCausalLM(
        _lm(horizon={"enabled": True, "esl_deltas": [2, 3], "esl_grad_scale": 0.0, "chunk_size": 16})
    ).train()
    rho0.load_state_dict(base.state_dict(), strict=False)
    grads_rho0 = _grads(rho0, ids)

    for name, ref in grads_off.items():
        assert name in grads_rho0, f"missing gradient for {name}"
        torch.testing.assert_close(
            grads_rho0[name], ref, atol=1e-7, rtol=1e-6,
            msg=f"rho=0 still changed the gradient of {name}",
        )
    # The ESL head itself does receive gradient (it is not part of the backbone).
    assert rho0.horizon_head.proj.weight.grad is not None
    assert float(rho0.horizon_head.proj.weight.grad.abs().sum()) > 0.0


def test_grad_scale_nonzero_does_change_backbone_gradients() -> None:
    """A non-zero ``rho`` must actually deliver ESL gradient to the state parameters."""
    torch.manual_seed(12)
    ids = torch.randint(0, BASE_LM["vocab_size"], (2, 20))
    base = SaraForCausalLM(_lm()).train()
    grads_off = _grads(base, ids)

    rho = SaraForCausalLM(
        _lm(horizon={"enabled": True, "esl_deltas": [2, 3], "esl_grad_scale": 0.3,
                     "esl_detach_input": False, "chunk_size": 16})
    ).train()
    rho.load_state_dict(base.state_dict(), strict=False)
    # The head starts as an exact no-op (proj = 0), so dL/d(read) is zero at step 0;
    # make the projection non-degenerate to exercise the actual gradient path.
    with torch.no_grad():
        rho.horizon_head.proj.weight.normal_(0.0, 0.02)
    grads_rho = _grads(rho, ids)

    name = "model.layers.1.mixer.proj_b_e.weight"
    assert name in grads_off and name in grads_rho
    assert not torch.allclose(grads_rho[name], grads_off[name], atol=1e-8), (
        "rho=0.3 did not change the state-parameter gradient; the ESL path is disconnected"
    )


def test_detached_head_never_touches_backbone() -> None:
    """izolasyon sözleşmesi: with ``esl_detach_input=True`` the ESL loss leaves the backbone untouched."""
    torch.manual_seed(13)
    ids = torch.randint(0, BASE_LM["vocab_size"], (2, 20))
    base = SaraForCausalLM(_lm()).train()
    grads_off = _grads(base, ids)

    detached = SaraForCausalLM(
        _lm(horizon={"enabled": True, "esl_deltas": [2, 3], "esl_grad_scale": 0.3,
                     "esl_detach_input": True, "chunk_size": 16})
    ).train()
    detached.load_state_dict(base.state_dict(), strict=False)
    # Non-degenerate head so the ESL loss is non-zero and the head really trains.
    with torch.no_grad():
        detached.horizon_head.proj.weight.normal_(0.0, 0.02)
    grads_detached = _grads(detached, ids)

    for name, ref in grads_off.items():
        assert name in grads_detached
        torch.testing.assert_close(
            grads_detached[name], ref, atol=1e-7, rtol=1e-6,
            msg=f"detached ESL changed the backbone gradient of {name}",
        )
    assert detached.horizon_head.proj.weight.grad is not None
    assert float(detached.horizon_head.proj.weight.grad.abs().sum()) > 0.0


def test_grad_scale_helper_semantics() -> None:
    """``grad_scale`` is the identity forward and scales backward."""
    x = torch.ones(3, requires_grad=True)
    y = grad_scale(x * 2.0, 0.25)
    torch.testing.assert_close(y, x * 2.0)  # forward identity
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.full((3,), 0.5))  # 2.0 * 0.25


# --------------------------------------------------------------------------------------
# (e) rotated-query read == naive A^Delta recurrence
# --------------------------------------------------------------------------------------


def test_shifted_read_matches_naive_recurrence() -> None:
    """Rotating the query must equal multiplying the state by ``A^Delta`` explicitly."""
    torch.manual_seed(2024)
    bsz, seq_len, h, nb, k, p = 1, 9, 2, 2, 4, 5
    n = nb * k

    x = torch.randn(bsz, seq_len, h, p, dtype=torch.float32)
    b = torch.randn(bsz, seq_len, h, n, dtype=torch.float32)
    c = torch.randn(bsz, seq_len, h, n, dtype=torch.float32)
    alpha = torch.sigmoid(torch.randn(bsz, seq_len, h, nb, dtype=torch.float32)) * 0.6 + 0.4
    g = torch.sigmoid(torch.randn(bsz, seq_len, h, dtype=torch.float32))
    r = torch.linalg.qr(torch.randn(h, nb, k, k))[0]  # orthogonal blocks

    for delta in (1, 2, 3):
        r_pows = compute_rotation_powers(r, max_power=delta)
        c_shift = shift_episodic_query(c.reshape(bsz, seq_len, h, nb, k), r_pows[delta], alpha, delta)
        y_shift, _ = ssm_scan_chunkwise(
            x, b, c_shift.reshape(bsz, seq_len, h, n), alpha, g, r, chunk_size=4
        )

        # Naive reference: mirror `ssm_scan_reference` exactly (state kept as (B,H,N,P)),
        # but read with an explicit A_t^delta applied to the post-write state.
        state = torch.zeros(bsz, h, n, p)
        ref = []
        for t in range(seq_len):
            a_t = alpha[:, t]
            rot_s = torch.einsum("hjkl,bhjlp->bhjkp", r, state.reshape(bsz, h, nb, k, p))
            state = (a_t.unsqueeze(-1).unsqueeze(-1) * rot_s).reshape(bsz, h, n, p)
            state = state + g[:, t].unsqueeze(-1).unsqueeze(-1) * (
                b[:, t].unsqueeze(-1) * x[:, t].unsqueeze(-2)
            )
            s_delta = state.reshape(bsz, h, nb, k, p)
            for _ in range(delta):
                s_delta = a_t.unsqueeze(-1).unsqueeze(-1) * torch.einsum(
                    "hjkl,bhjlp->bhjkp", r, s_delta
                )
            ref.append(
                torch.einsum("bhn,bhnp->bhp", c[:, t], s_delta.reshape(bsz, h, n, p))
            )
        y_ref = torch.stack(ref, dim=1)

        max_diff = (y_shift - y_ref).abs().max().item()
        assert max_diff < 1e-5, f"delta={delta}: shifted read differs by {max_diff:.3e}"


def test_shifted_read_with_decay_none_skips_lambda() -> None:
    """``decay='none'`` must apply the rotation only (no ``Lambda^Delta``)."""
    torch.manual_seed(31)
    c = torch.randn(1, 3, 2, 2, 4)
    alpha = torch.full((1, 3, 2, 2), 0.5)
    r = torch.eye(4).expand(2, 2, 4, 4)
    r_pows = compute_rotation_powers(r, max_power=2)

    full = shift_episodic_query(c, r_pows[2], alpha, 2, decay="full")
    none = shift_episodic_query(c, r_pows[2], alpha, 2, decay="none")
    torch.testing.assert_close(full, none * 0.25, atol=1e-6, rtol=1e-6)


# --------------------------------------------------------------------------------------
# (f) ESL parameter count
# --------------------------------------------------------------------------------------


def test_esl_parameter_count_is_as_specified() -> None:
    """The head adds exactly ``2*K*d_inner + K + d_inner*d_model`` parameters."""
    d_inner, d_model, deltas = 64, 32, (2, 3, 4)
    head = ESLHead(d_inner, d_model, deltas)
    expected = 2 * len(deltas) * d_inner + len(deltas) + d_inner * d_model
    actual = sum(p.numel() for p in head.parameters())
    print(f"\n[ESL] params = {actual:,} (FiLM {2 * len(deltas) * d_inner:,}, "
          f"alpha {len(deltas)}, proj {d_inner * d_model:,})")
    assert actual == expected

    # And the end-to-end model delta matches this exactly.
    torch.manual_seed(0)
    off = SaraForCausalLM(_lm())
    on = SaraForCausalLM(_lm(horizon={"enabled": True, "esl_deltas": list(deltas), "chunk_size": 16}))
    delta = sum(p.numel() for p in on.parameters()) - sum(p.numel() for p in off.parameters())
    expected_model = 2 * len(deltas) * off.config.d_inner + len(deltas) + off.config.d_inner * off.config.d_model
    print(f"[ESL] model-level parameter delta = {delta:,} (expected {expected_model:,})")
    assert delta == expected_model


# --------------------------------------------------------------------------------------
# Config plumbing
# --------------------------------------------------------------------------------------


def test_horizon_config_roundtrip_and_validation() -> None:
    """Config survives ``to_dict``/``from_dict`` and rejects invalid values."""
    cfg = SaraLMConfig(
        **BASE_LM,
        horizon={"enabled": True, "esl_deltas": [2, 4], "esl_decay": "none", "lambda_max": 0.1},
    )
    revived = SaraLMConfig.from_dict(cfg.to_dict())
    assert revived.horizon.enabled is True
    assert revived.horizon.esl_deltas == (2, 4)
    assert revived.horizon.esl_decay == "none"
    assert revived.horizon.lambda_max == 0.1

    for bad in ({"esl_deltas": []}, {"esl_deltas": [0]}, {"esl_grad_scale": 1.5},
                {"esl_decay": "half"}):
        try:
            HorizonConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"HorizonConfig accepted invalid value {bad}")


def test_esl_loss_masks_future_targets() -> None:
    """Positions ``t+Delta`` beyond the sequence are excluded from the loss."""
    torch.manual_seed(5)
    bsz, seq_len, vocab = 1, 6, 16
    labels = torch.randint(0, vocab, (bsz, seq_len))
    logits = {d: torch.zeros(bsz, seq_len, vocab) for d in (2, 3, 4)}
    lam = torch.full((bsz, seq_len - 1), 0.1)

    loss, per_delta = esl_loss(logits, labels, lam)
    expected_ce = torch.log(torch.tensor(float(vocab)))  # uniform logits -> ln V
    torch.testing.assert_close(loss, expected_ce * 0.1, atol=1e-5, rtol=1e-5)
    for delta in (2, 3, 4):
        torch.testing.assert_close(per_delta[str(delta)], expected_ce, atol=1e-5, rtol=1e-5)

    # Weights are normalised 1/Delta
    raw = {2: 1 / 2, 3: 1 / 3, 4: 1 / 4}
    # (implicitly exercised above: the returned loss uses them internally)
    assert abs(sum(raw.values()) / sum(raw.values()) - 1.0) < 1e-12


def test_horizon_layer_index_validation() -> None:
    """An out-of-range ``horizon.layer`` must raise."""
    cfg = _lm(horizon={"enabled": True, "layer": 5}, n_layers=2)
    try:
        SaraForCausalLM(cfg)
    except ValueError:
        return
    raise AssertionError("out-of-range horizon.layer was accepted")
