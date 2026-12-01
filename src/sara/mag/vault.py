"""Layer 1: Encrypted, Tamper-Proof Model Weight Vault (`sara/mag/vault.py`).

Eliminates unsafe `pickle` / `torch.load` deserialization attacks and protects
trained `Sara Horizon v1` weights at rest using:
  - `safetensors` zero-pickle tensor serialization (with tied-weight deduplication)
  - HKDF-SHA256 key derivation (separate 256-bit AES-GCM key + 256-bit HMAC key)
    from `SARA_VAULT_KEY` environment variable or explicit master key
  - AES-256-GCM authenticated encryption with fresh random 256-bit salt and 96-bit nonce
  - Tamper-evident IP Authorship & Integrity Header authenticated via both
    HMAC-SHA256 and AES-GCM Associated Data (AAD)

The vault backend is optional: install it with `pip install "sara[vault]"`. Importing
this module never requires the crypto stack, so `import sara.mag` stays dependency-free.
"""

from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import struct
from typing import Any

import torch

try:  # pragma: no cover - the happy path is covered by tests when the extras exist
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from safetensors.torch import load as safetensors_load
    from safetensors.torch import save as safetensors_save

    _CRYPTO_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without `sara[vault]`
    InvalidTag = None  # type: ignore[assignment,misc]
    hashes = None  # type: ignore[assignment]
    AESGCM = None  # type: ignore[assignment,misc]
    HKDF = None  # type: ignore[assignment,misc]
    safetensors_load = None  # type: ignore[assignment]
    safetensors_save = None  # type: ignore[assignment]
    _CRYPTO_AVAILABLE = False

_VAULT_MAGIC = b"SARAENC1"
_VAULT_VERSION = 1
_SALT_LEN = 32
_NONCE_LEN = 12
_MAC_LEN = 32
_HKDF_INFO = b"Syclient-Sara-Horizon-v1-WeightVault"
_ENV_KEY_NAME = "SARA_VAULT_KEY"


def _require_crypto() -> None:
    """Raise a clear, actionable error when the optional vault backend is absent."""
    if not _CRYPTO_AVAILABLE:
        raise RuntimeError(
            "The MAG weight vault requires the optional crypto backend. "
            'Install it with: pip install "sara[vault]"'
        )



class VaultIntegrityError(Exception):
    """Raised whenever vault decryption, authentication, or integrity checks fail."""


class SaraWeightVault:
    """Authenticated, zero-pickle encrypted weight vault for `SaraMAGModel`."""

    ENV_KEY_NAME: str = _ENV_KEY_NAME

    @staticmethod
    def generate_master_key() -> str:
        """Generate a cryptographically secure base64-encoded 256-bit master key."""
        return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")

    @staticmethod
    def _resolve_master_key(master_key: str | bytes | None) -> bytes:
        """Resolve raw master key bytes from explicit argument or `SARA_VAULT_KEY` env var."""
        raw: str | bytes | None = master_key
        if raw is None:
            raw = os.environ.get(_ENV_KEY_NAME)
        if raw is None or (isinstance(raw, (str, bytes)) and len(raw) == 0):
            raise VaultIntegrityError(
                f"Master key not provided and environment variable '{_ENV_KEY_NAME}' is unset."
            )

        if isinstance(raw, bytes):
            key_bytes = raw
        elif isinstance(raw, str):
            stripped = raw.strip()
            try:
                # Pad if needed for urlsafe base64
                pad = "=" * ((4 - len(stripped) % 4) % 4)
                key_bytes = base64.urlsafe_b64decode((stripped + pad).encode("ascii"))
            except Exception as exc:
                raise VaultIntegrityError("Master key is not valid base64.") from exc
        else:
            raise VaultIntegrityError(f"Unsupported master_key type: {type(raw).__name__}")

        if len(key_bytes) < 32:
            raise VaultIntegrityError(
                f"Master key must be at least 256 bits (32 bytes), got {len(key_bytes)} bytes."
            )
        return key_bytes

    @staticmethod
    def _derive_subkeys(master_key_bytes: bytes, salt: bytes) -> tuple[bytes, bytes]:
        """Derive distinct 256-bit AES-GCM encryption key and 256-bit HMAC key via HKDF-SHA256."""
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=64,
            salt=salt,
            info=_HKDF_INFO,
        )
        derived = hkdf.derive(master_key_bytes)
        return derived[:32], derived[32:]

    @staticmethod
    def _compute_layout_digest(tensors: dict[str, torch.Tensor]) -> str:
        """Deterministic SHA-256 digest of tensor names, shapes, and dtypes."""
        layout = [
            {
                "name": name,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
            }
            for name, t in sorted(tensors.items())
        ]
        canonical = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _compute_config_digest(config: Any) -> str:
        """Deterministic SHA-256 digest of `SaraMAGConfig` fields."""
        cfg_dict = asdict(config)
        canonical = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _extract_deduplicated_state_dict(
        model: torch.nn.Module,
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Extract contiguous CPU tensors, deduplicating tied weight aliases for safetensors."""
        raw_sd = model.state_dict()
        tensors: dict[str, torch.Tensor] = {}
        tied_weights: dict[str, str] = {}
        seen_ptrs: dict[tuple[str, int, tuple[int, ...], torch.dtype], str] = {}

        for name, tensor in raw_sd.items():
            key = (str(tensor.device), tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)
            if key in seen_ptrs:
                tied_weights[name] = seen_ptrs[key]
                continue
            seen_ptrs[key] = name
            tensors[name] = tensor.detach().to(device="cpu").contiguous()

        return tensors, tied_weights

    @classmethod
    def save_encrypted(
        cls,
        model: torch.nn.Module,
        path: str | os.PathLike[str],
        master_key: str | bytes | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Serialize `model` with safetensors and save encrypted via AES-256-GCM.

        Returns the authenticated IP authorship & integrity header dictionary.
        """
        _require_crypto()
        key_bytes = cls._resolve_master_key(master_key)
        tensors, tied_weights = cls._extract_deduplicated_state_dict(model)

        # Serialize weights strictly via safetensors (zero pickle)
        plaintext = safetensors_save(tensors)

        unique_params = (
            int(model.count_unique_parameters())
            if hasattr(model, "count_unique_parameters")
            else sum(t.numel() for t in tensors.values())
        )
        config_sha256 = (
            cls._compute_config_digest(model.config)
            if hasattr(model, "config")
            else hashlib.sha256(b"{}").hexdigest()
        )
        layout_sha256 = cls._compute_layout_digest(tensors)

        header: dict[str, Any] = {
            "owner": "Syclient",
            "architecture": "Sara Horizon v1",
            "format_version": _VAULT_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "unique_parameters": unique_params,
            "config_sha256": config_sha256,
            "layout_sha256": layout_sha256,
            "tied_weights": tied_weights,
            "user_metadata": metadata or {},
        }
        header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")

        salt = os.urandom(_SALT_LEN)
        nonce = os.urandom(_NONCE_LEN)
        enc_key, mac_key = cls._derive_subkeys(key_bytes, salt)

        prefix = (
            _VAULT_MAGIC
            + struct.pack(">H", _VAULT_VERSION)
            + salt
            + nonce
            + struct.pack(">I", len(header_bytes))
            + header_bytes
        )
        header_mac = hmac.new(mac_key, prefix, hashlib.sha256).digest()
        ciphertext = AESGCM(enc_key).encrypt(nonce, plaintext, associated_data=prefix)

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(prefix + header_mac + ciphertext)
        return header

    @classmethod
    def _read_and_authenticate(
        cls,
        path: str | os.PathLike[str],
        master_key: str | bytes | None = None,
        decrypt_payload: bool = True,
    ) -> tuple[dict[str, Any], bytes | None]:
        """Parse, authenticate, and optionally decrypt a `.sara.enc` vault file."""
        _require_crypto()
        key_bytes = cls._resolve_master_key(master_key)
        raw = Path(path).read_bytes()

        min_prefix = len(_VAULT_MAGIC) + 2 + _SALT_LEN + _NONCE_LEN + 4
        if len(raw) < min_prefix + _MAC_LEN + 16:
            raise VaultIntegrityError("Vault file is truncated or malformed.")

        offset = 0
        magic = raw[offset : offset + len(_VAULT_MAGIC)]
        offset += len(_VAULT_MAGIC)
        if magic != _VAULT_MAGIC:
            raise VaultIntegrityError("Invalid vault magic header.")

        (version,) = struct.unpack(">H", raw[offset : offset + 2])
        offset += 2
        if version != _VAULT_VERSION:
            raise VaultIntegrityError(f"Unsupported vault version: {version}")

        salt = raw[offset : offset + _SALT_LEN]
        offset += _SALT_LEN
        nonce = raw[offset : offset + _NONCE_LEN]
        offset += _NONCE_LEN
        (header_len,) = struct.unpack(">I", raw[offset : offset + 4])
        offset += 4

        if offset + header_len + _MAC_LEN + 16 > len(raw):
            raise VaultIntegrityError("Corrupted vault header length.")

        header_bytes = raw[offset : offset + header_len]
        offset += header_len
        prefix = raw[:offset]

        stored_mac = raw[offset : offset + _MAC_LEN]
        offset += _MAC_LEN
        ciphertext = raw[offset:]

        enc_key, mac_key = cls._derive_subkeys(key_bytes, salt)
        expected_mac = hmac.new(mac_key, prefix, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_mac, stored_mac):
            raise VaultIntegrityError(
                "Vault header MAC verification failed (wrong key or tampered file)."
            )

        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except Exception as exc:
            raise VaultIntegrityError("Failed to decode authenticated vault header JSON.") from exc

        if not decrypt_payload:
            return header, None

        try:
            plaintext = AESGCM(enc_key).decrypt(nonce, ciphertext, associated_data=prefix)
        except InvalidTag as exc:
            raise VaultIntegrityError(
                "AES-256-GCM authentication tag verification failed (tampered ciphertext or wrong key)."
            ) from exc

        return header, plaintext

    @classmethod
    def inspect_header(
        cls,
        path: str | os.PathLike[str],
        master_key: str | bytes | None = None,
    ) -> dict[str, Any]:
        """Authenticate and return the IP authorship header without loading tensors."""
        header, _ = cls._read_and_authenticate(path, master_key=master_key, decrypt_payload=False)
        return header

    @classmethod
    def load_encrypted(
        cls,
        model: torch.nn.Module,
        path: str | os.PathLike[str],
        master_key: str | bytes | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Authenticate, decrypt, verify layout digest, and load weights into `model`.

        Raises `VaultIntegrityError` on any tampering, corruption, or wrong key
        before modifying any parameter tensor on `model`.
        """
        header, plaintext = cls._read_and_authenticate(
            path, master_key=master_key, decrypt_payload=True
        )
        assert plaintext is not None

        try:
            tensors = safetensors_load(plaintext)
        except Exception as exc:
            raise VaultIntegrityError("Failed to deserialize safetensors payload.") from exc

        # Verify tensor layout digest matches authenticated header
        actual_layout_sha = cls._compute_layout_digest(tensors)
        expected_layout_sha = header.get("layout_sha256")
        if not isinstance(expected_layout_sha, str) or not hmac.compare_digest(
            actual_layout_sha, expected_layout_sha
        ):
            raise VaultIntegrityError("Weight tensor layout digest mismatch.")

        # Verify config digest when model exposes config
        if hasattr(model, "config") and "config_sha256" in header:
            expected_cfg_sha = header["config_sha256"]
            actual_cfg_sha = cls._compute_config_digest(model.config)
            if strict and not hmac.compare_digest(actual_cfg_sha, expected_cfg_sha):
                raise VaultIntegrityError(
                    "Model config digest does not match vault header (architecture mismatch)."
                )

        # Restore tied-weight aliases recorded during deduplication
        tied_weights = header.get("tied_weights", {})
        if isinstance(tied_weights, dict):
            for alias_name, canonical_name in tied_weights.items():
                if canonical_name in tensors and alias_name not in tensors:
                    tensors[alias_name] = tensors[canonical_name]

        model.load_state_dict(tensors, strict=strict)

        # Re-establish explicit weight tying on SaraMAGModel if configured
        if (
            hasattr(model, "config")
            and getattr(model.config, "tie_word_embeddings", False)
            and hasattr(model, "lm_head")
            and hasattr(model, "embed_tokens")
        ):
            model.lm_head.weight = model.embed_tokens.weight

        return header
