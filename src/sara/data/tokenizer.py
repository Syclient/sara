"""Tokenizers for SARA: deterministic `ByteTokenizer` and Hugging Face `tokenizers.json` wrapper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

try:  # Optional: only the Hugging Face tokenizer wrapper needs `tokenizers`.
    from tokenizers import Tokenizer
except ImportError:  # pragma: no cover - exercised only without `sara[hf]`
    Tokenizer = None  # type: ignore[assignment,misc]


def _require_tokenizers() -> None:
    """Raise a clear, actionable error when the optional `tokenizers` backend is absent."""
    if Tokenizer is None:
        raise RuntimeError(
            "Hugging Face tokenizer support requires the optional backend. "
            'Install it with: pip install "sara[hf]"'
        )


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Common protocol implemented by `ByteTokenizer` and `HFTokenizerWrapper`."""

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including special tokens."""
        ...

    @property
    def pad_token_id(self) -> int:
        """Padding token ID."""
        ...

    @property
    def bos_token_id(self) -> int:
        """Beginning-of-sequence token ID."""
        ...

    @property
    def eos_token_id(self) -> int:
        """End-of-sequence token ID."""
        ...

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """Encode string `text` into a list of integer token IDs."""
        ...

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of integer token IDs back into a string."""
        ...


class ByteTokenizer:
    """UTF-8 byte-level tokenizer with 256 byte tokens (`0..255`) + 3 special tokens.

    Token ID layout:
      - `0..255`: raw UTF-8 byte values
      - `256`: `<pad>`
      - `257`: `<bos>`
      - `258`: `<eos>`
    Total `vocab_size = 259`.
    """

    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    def __init__(self) -> None:
        """Initialize the 259-token UTF-8 `ByteTokenizer`."""
        self._pad_id = 256
        self._bos_id = 257
        self._eos_id = 258
        self._vocab_size = 259

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size (`259`)."""
        return self._vocab_size

    @property
    def pad_token_id(self) -> int:
        """Return `<pad>` token ID (`256`)."""
        return self._pad_id

    @property
    def bos_token_id(self) -> int:
        """Return `<bos>` token ID (`257`)."""
        return self._bos_id

    @property
    def eos_token_id(self) -> int:
        """Return `<eos>` token ID (`258`)."""
        return self._eos_id

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """Encode `text` as UTF-8 bytes with optional `<bos>` and `<eos>` tokens."""
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids = [self._bos_id] + ids
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into a UTF-8 string."""
        special_map = {
            self._pad_id: b"" if skip_special_tokens else self.PAD_TOKEN.encode("utf-8"),
            self._bos_id: b"" if skip_special_tokens else self.BOS_TOKEN.encode("utf-8"),
            self._eos_id: b"" if skip_special_tokens else self.EOS_TOKEN.encode("utf-8"),
        }
        buf = bytearray()
        for tok in ids:
            t = int(tok)
            if 0 <= t < 256:
                buf.append(t)
            elif t in special_map:
                buf.extend(special_map[t])
            else:
                raise ValueError(f"Token ID {t} out of range [0, {self._vocab_size - 1}]")
        return bytes(buf).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> Path:
        """Save a lightweight JSON descriptor for `ByteTokenizer`."""
        target = Path(path)
        if target.is_dir():
            target = target / "byte_tokenizer.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": "byte",
            "vocab_size": self._vocab_size,
            "pad_token_id": self._pad_id,
            "bos_token_id": self._bos_id,
            "eos_token_id": self._eos_id,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target


class HFTokenizerWrapper:
    """Wrapper around a Hugging Face `tokenizers.Tokenizer` loaded from `tokenizer.json`."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        pad_token: str = "<pad>",
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
    ) -> None:
        """Wrap an existing `tokenizers.Tokenizer` instance."""
        _require_tokenizers()
        self.backend = tokenizer
        self._pad_id = self._resolve_special_id(pad_token, fallback=0)
        self._bos_id = self._resolve_special_id(bos_token, fallback=1)
        self._eos_id = self._resolve_special_id(eos_token, fallback=2)

    def _resolve_special_id(self, token: str, fallback: int) -> int:
        tok_id = self.backend.token_to_id(token)
        if tok_id is not None:
            return int(tok_id)
        return fallback

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size of the underlying HF tokenizer."""
        return int(self.backend.get_vocab_size(with_added_tokens=True))

    @property
    def pad_token_id(self) -> int:
        """Return `<pad>` token ID."""
        return self._pad_id

    @property
    def bos_token_id(self) -> int:
        """Return `<bos>` token ID."""
        return self._bos_id

    @property
    def eos_token_id(self) -> int:
        """Return `<eos>` token ID."""
        return self._eos_id

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """Encode `text` into token IDs using the HF `Tokenizer`."""
        ids = list(self.backend.encode(text, add_special_tokens=False).ids)
        if add_bos:
            ids = [self._bos_id] + ids
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into a string using the HF `Tokenizer`."""
        clean_ids = [int(i) for i in ids if int(i) >= 0]
        return self.backend.decode(clean_ids, skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> Path:
        """Save the underlying HF `Tokenizer` to `path`."""
        target = Path(path)
        if target.is_dir():
            target = target / "tokenizer.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        self.backend.save(str(target))
        return target


def load_tokenizer(path_or_name: str | Path | None = None) -> TokenizerProtocol:
    """Load either `ByteTokenizer` (`None` or `'byte'`) or an HF `tokenizer.json` file.

    Args:
        path_or_name: `'byte'`, `None`, or a path to a `tokenizer.json` file
            (or directory containing `tokenizer.json` / `byte_tokenizer.json`).

    Returns:
        A `TokenizerProtocol` instance (`ByteTokenizer` or `HFTokenizerWrapper`).
    """
    if path_or_name is None or str(path_or_name).strip().lower() == "byte":
        return ByteTokenizer()

    path = Path(path_or_name)
    if path.is_dir():
        if (path / "byte_tokenizer.json").exists():
            return ByteTokenizer()
        candidate = path / "tokenizer.json"
        if not candidate.exists():
            raise FileNotFoundError(
                f"No tokenizer.json or byte_tokenizer.json found in directory {path}"
            )
        path = candidate

    if not path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {path}")

    # Check if it's our lightweight ByteTokenizer JSON
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("tokenizer_type") == "byte":
            return ByteTokenizer()
    except Exception:
        pass

    _require_tokenizers()
    hf_tok = Tokenizer.from_file(str(path))
    return HFTokenizerWrapper(hf_tok)
