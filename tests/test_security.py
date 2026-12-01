"""Security Verification Suite (`tests/test_security.py`).

Covers the public security surface shipped in the open-core release:
  1. Vault Encryption Round-Trip (bit-for-bit weight equality + verified authorship header).
  2. Tamper & Wrong-Key Rejection (1-byte flip in ciphertext/header + wrong key -> VaultIntegrityError).
  3. Compute-DoS & Out-of-Range Rejection (`SaraInferenceGuard` blocks DoS params & invalid tokens).
  4. Anti-Extraction Output Stripping, Bearer Auth & Rate Limiting.
  5. Open-core boundary: no proprietary runtime module is imported or referenced by `sara`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sara.mag import (
    AuthenticationError,
    PublicGenerateResponse,
    RateLimitExceeded,
    SaraInferenceGuard,
    SaraMAGConfig,
    SaraMAGGenerateOutput,
    SaraMAGModel,
    SaraSecurityPolicy,
    SaraWeightVault,
    SecurityPolicyViolation,
    VaultIntegrityError,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Vault Encryption Round-Trip
# ---------------------------------------------------------------------------
def test_vault_encryption_roundtrip_and_ip_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Save and reload SaraMAGModel(tiny) via SaraWeightVault; verify bit-for-bit weights & header."""
    torch.manual_seed(101)
    cfg = SaraMAGConfig.tiny(vocab_size=64, d_model=64, n_heads=2)
    src_model = SaraMAGModel(cfg)
    dst_model = SaraMAGModel(cfg)

    # Confirm initial weights differ before loading
    assert not torch.equal(
        src_model.embed_tokens.weight, dst_model.embed_tokens.weight
    )

    master_key = SaraWeightVault.generate_master_key()
    monkeypatch.setenv("SARA_VAULT_KEY", master_key)

    vault_path = tmp_path / "sara_tiny.sara.enc"
    saved_header = SaraWeightVault.save_encrypted(
        src_model,
        vault_path,
        metadata={"release": "v1-final", "stage": "test"},
    )
    assert vault_path.exists()

    # Inspect header without loading tensors
    inspected = SaraWeightVault.inspect_header(vault_path)
    assert inspected["owner"] == "Syclient"
    assert inspected["architecture"] == "Sara Horizon v1"
    assert inspected["unique_parameters"] == src_model.count_unique_parameters()
    assert inspected["user_metadata"]["release"] == "v1-final"
    assert inspected == saved_header

    # Load into fresh model and verify exact bit-for-bit match across all parameters
    loaded_header = SaraWeightVault.load_encrypted(dst_model, vault_path, strict=True)
    assert loaded_header["owner"] == "Syclient"
    assert loaded_header["architecture"] == "Sara Horizon v1"

    for (n1, p1), (n2, p2) in zip(
        src_model.state_dict().items(), dst_model.state_dict().items()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Weight mismatch after encrypted round-trip: {n1}"

    # Verify tied word embeddings remain tied after load
    assert dst_model.lm_head.weight.data_ptr() == dst_model.embed_tokens.weight.data_ptr()

    print(
        f"\n[Vault Round-Trip] owner={loaded_header['owner']} | "
        f"arch={loaded_header['architecture']} | params={loaded_header['unique_parameters']:,} | "
        f"bytes={vault_path.stat().st_size:,}"
    )


# ---------------------------------------------------------------------------
# 2. Tamper & Wrong-Key Rejection
# ---------------------------------------------------------------------------
def test_vault_tamper_and_wrong_key_rejection(tmp_path: Path) -> None:
    """Flipping 1 byte in ciphertext/header or using wrong key must raise VaultIntegrityError."""
    torch.manual_seed(202)
    cfg = SaraMAGConfig.tiny(vocab_size=64, d_model=64, n_heads=2)
    model = SaraMAGModel(cfg)
    fresh = SaraMAGModel(cfg)
    fresh_orig_embed = fresh.embed_tokens.weight.clone()

    key_a = SaraWeightVault.generate_master_key()
    key_b = SaraWeightVault.generate_master_key()
    vault_path = tmp_path / "tamper_test.sara.enc"
    SaraWeightVault.save_encrypted(model, vault_path, master_key=key_a)

    # 2a. Wrong master key
    with pytest.raises(VaultIntegrityError):
        SaraWeightVault.load_encrypted(fresh, vault_path, master_key=key_b)
    assert torch.equal(fresh.embed_tokens.weight, fresh_orig_embed), "Model mutated on failed load!"

    # 2b. Flip 1 byte in ciphertext body (near end of file)
    raw = bytearray(vault_path.read_bytes())
    tampered_ct = tmp_path / "tampered_ct.sara.enc"
    raw_ct = bytearray(raw)
    raw_ct[-20] ^= 0x01
    tampered_ct.write_bytes(bytes(raw_ct))
    with pytest.raises(VaultIntegrityError):
        SaraWeightVault.load_encrypted(fresh, tampered_ct, master_key=key_a)
    assert torch.equal(fresh.embed_tokens.weight, fresh_orig_embed)

    # 2c. Flip 1 byte in authenticated header region
    tampered_hdr = tmp_path / "tampered_hdr.sara.enc"
    raw_hdr = bytearray(raw)
    raw_hdr[60] ^= 0x01
    tampered_hdr.write_bytes(bytes(raw_hdr))
    with pytest.raises(VaultIntegrityError):
        SaraWeightVault.load_encrypted(fresh, tampered_hdr, master_key=key_a)
    assert torch.equal(fresh.embed_tokens.weight, fresh_orig_embed)

    print("\n[Vault Tamper & Wrong-Key] 3/3 attacks rejected with VaultIntegrityError (zero model mutation)")


# ---------------------------------------------------------------------------
# 3. Compute-DoS & Out-of-Range Rejection
# ---------------------------------------------------------------------------
def test_guard_compute_dos_and_input_sanitization() -> None:
    """SaraInferenceGuard blocks excessive depth, branches, prompt length, batch size, and invalid tokens."""
    torch.manual_seed(303)
    cfg = SaraMAGConfig.tiny(vocab_size=64, d_model=64, n_heads=2)
    model = SaraMAGModel(cfg)
    model.eval()

    policy = SaraSecurityPolicy(
        max_batch_size=2,
        max_prompt_length=16,
        max_new_tokens=8,
        max_recurrent_steps=4,
        max_latent_search_branches=2,
        max_latent_search_steps=1,
        public_mode=True,
    )
    guard = SaraInferenceGuard(model, policy=policy)

    valid_prompt = torch.randint(0, cfg.vocab_size, (1, 6))

    # Excessive recurrent_steps
    with pytest.raises(SecurityPolicyViolation, match="recurrent_steps"):
        guard.generate(valid_prompt, max_new_tokens=2, recurrent_steps=8)

    # Excessive latent_search_branches
    with pytest.raises(SecurityPolicyViolation, match="latent_search_branches"):
        guard.generate(valid_prompt, max_new_tokens=2, latent_search_branches=8)

    # Excessive latent_search_steps
    with pytest.raises(SecurityPolicyViolation, match="latent_search_steps"):
        guard.generate(valid_prompt, max_new_tokens=2, latent_search_steps=4)

    # Oversized prompt
    with pytest.raises(SecurityPolicyViolation, match="prompt_length"):
        guard.generate(torch.randint(0, cfg.vocab_size, (1, 32)), max_new_tokens=2)

    # Oversized batch
    with pytest.raises(SecurityPolicyViolation, match="batch_size"):
        guard.generate(torch.randint(0, cfg.vocab_size, (4, 6)), max_new_tokens=2)

    # Out-of-range token IDs (>= vocab_size and negative)
    bad_hi = valid_prompt.clone()
    bad_hi[0, 0] = cfg.vocab_size
    with pytest.raises(SecurityPolicyViolation, match="valid range"):
        guard.generate(bad_hi, max_new_tokens=2)

    bad_neg = valid_prompt.clone()
    bad_neg[0, 0] = -1
    with pytest.raises(SecurityPolicyViolation, match="valid range"):
        guard.generate(bad_neg, max_new_tokens=2)

    # Floating-point / NaN malformed tensor
    bad_float = torch.tensor([[1.0, float("nan")]])
    with pytest.raises(SecurityPolicyViolation, match="integer tensor"):
        guard.generate(bad_float, max_new_tokens=2)

    print("\n[Guard DoS & Sanitization] 8/8 malformed/DoS requests blocked cleanly")


# ---------------------------------------------------------------------------
# 4. Anti-Extraction Output Stripping, Auth & Rate Limiting
# ---------------------------------------------------------------------------
def test_guard_anti_extraction_auth_and_rate_limiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify public_mode strips logits/states/critic, bearer auth enforces token, and rate limit triggers."""
    torch.manual_seed(404)
    cfg = SaraMAGConfig.tiny(vocab_size=64, d_model=64, n_heads=2)
    model = SaraMAGModel(cfg)
    model.eval()

    secret_token = "tok_test_syclient_9f8e7d6c5b4a"
    monkeypatch.setenv("SARA_API_TOKEN", secret_token)

    public_policy = SaraSecurityPolicy(
        max_batch_size=2,
        max_prompt_length=16,
        max_new_tokens=8,
        max_recurrent_steps=4,
        max_latent_search_branches=2,
        max_latent_search_steps=1,
        public_mode=True,
        require_auth=True,
        rate_limit_requests=2,
        rate_limit_window_seconds=60.0,
    )
    guard = SaraInferenceGuard(model, policy=public_policy)
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))

    # Missing / wrong bearer token rejected
    with pytest.raises(AuthenticationError):
        guard.generate(prompt, max_new_tokens=2, bearer_token=None, client_id="c1")
    with pytest.raises(AuthenticationError):
        guard.generate(prompt, max_new_tokens=2, bearer_token="Bearer wrong_token", client_id="c1")

    # Direct forward() blocked in public_mode (prevents logit extraction)
    with pytest.raises(SecurityPolicyViolation, match="public_mode"):
        guard.forward(prompt, bearer_token=f"Bearer {secret_token}", client_id="c_fwd")

    # Valid public_mode request returns ONLY sanitized PublicGenerateResponse
    res1 = guard.generate(
        prompt, max_new_tokens=3, bearer_token=f"Bearer {secret_token}", client_id="c1"
    )
    assert isinstance(res1, PublicGenerateResponse)
    assert res1.sequences.shape == (1, 8)
    assert res1.tokens_generated == 3
    for forbidden_attr in ("logits", "past_state", "critic_scores", "halting_steps", "branch_counts"):
        assert not hasattr(res1, forbidden_attr), f"Public response leaked {forbidden_attr}!"

    # Second request succeeds; third request within window triggers RateLimitExceeded
    guard.generate(prompt, max_new_tokens=2, bearer_token=secret_token, client_id="c1")
    with pytest.raises(RateLimitExceeded):
        guard.generate(prompt, max_new_tokens=2, bearer_token=secret_token, client_id="c1")

    # Internal owner mode (public_mode=False) returns full SaraMAGGenerateOutput telemetry
    owner_policy = SaraSecurityPolicy(
        max_batch_size=2,
        max_prompt_length=16,
        max_new_tokens=8,
        max_recurrent_steps=4,
        max_latent_search_branches=2,
        max_latent_search_steps=1,
        public_mode=False,
        require_auth=True,
    )
    owner_guard = SaraInferenceGuard(model, policy=owner_policy)
    owner_res = owner_guard.generate(
        prompt, max_new_tokens=2, bearer_token=secret_token, client_id="owner"
    )
    assert isinstance(owner_res, SaraMAGGenerateOutput)
    assert owner_res.past_state is not None
    assert owner_res.critic_scores is not None

    print("\n[Guard Anti-Extraction & Auth] Public stripping, bearer auth, rate limit, and owner mode verified")


# ---------------------------------------------------------------------------
# 5. Open-Core Boundary: no proprietary runtime module may leak into the wheel
# ---------------------------------------------------------------------------
#: Identifiers that must never appear anywhere inside the published `sara` package.
PROPRIETARY_MARKERS = (
    "MuonQ",
    "nvrtc",
    "mint.celer",
    "mint.kernels",
    "mag05",
    "sara_delta_kernel",
    "sara_gla_kernel",
    "vpu1_sara_bridge",
)


def test_open_core_boundary_is_clean() -> None:
    """Assert the published package imports and ships none of the proprietary runtime internals."""
    import sara

    pkg_dir = Path(sara.__file__).resolve().parent
    offenders: list[str] = []
    for path in pkg_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in PROPRIETARY_MARKERS:
            if marker in text:
                offenders.append(f"{path.relative_to(pkg_dir).as_posix()}: {marker}")
    assert not offenders, "proprietary markers leaked into the open-core package:\n" + "\n".join(offenders)

    # The public runtime API must be importable from the top-level package.
    assert callable(getattr(sara, "patch_vpu2", None)), "sara.patch_vpu2 must be exported"

    print(f"\n[Open-Core Boundary] {len(PROPRIETARY_MARKERS)} proprietary markers absent from {pkg_dir.name}/")
