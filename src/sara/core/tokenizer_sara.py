"""Digit-isolated math/physics/Turkish-aware tokenizer for Sara-Brain v1 (350M MAG1)."""

from collections import Counter
import json
from pathlib import Path
import re
from typing import Iterable, Optional


SPECIAL_TOKENS: list[str] = [
    "<pad>",        # 0
    "<bos>",        # 1
    "<eos>",        # 2
    "<unk>",        # 3
    "<think>",      # 4
    "</think>",     # 5
    "<verify>",     # 6
    "<rollback>",   # 7
    "<step>",       # 8
    "<eq>",         # 9
    "<ans>",        # 10
    "</ans>",       # 11
    "<code_start>", # 12
    "<code_end>",   # 13
    "<sep>",        # 14
    "<mask>",       # 15
]

DIGIT_TOKENS: list[str] = [str(d) for d in range(10)]

ATOMIC_LATEX_TOKENS: list[str] = [
    "\\frac",
    "\\sqrt",
    "\\iint",
    "\\oint",
    "\\int",
    "\\sum",
    "\\prod",
    "\\partial",
    "\\nabla",
    "\\infty",
    "\\approx",
    "\\neq",
    "\\leq",
    "\\geq",
    "\\pm",
    "\\times",
    "\\div",
    "\\cdot",
    "\\alpha",
    "\\beta",
    "\\gamma",
    "\\delta",
    "\\theta",
    "\\lambda",
    "\\mu",
    "\\pi",
    "\\sigma",
    "\\omega",
    "\\Delta",
    "\\Sigma",
    "\\Omega",
]

ATOMIC_SYMBOL_TOKENS: list[str] = [
    "^", "_", "=", "+", "-", "*", "/", "(", ")", "[", "]", "{", "}",
]

TURKISH_CHARS: list[str] = ["ç", "ğ", "ı", "İ", "ö", "ş", "ü", "Ç", "Ğ", "Ö", "Ş", "Ü"]

BASE_DOMAIN_STEMS: list[str] = [
    # Turkish common stems & connectors
    "ve", "bir", "bu", "ile", "icin", "için", "olan", "olarak", "gibi", "daha",
    "kadar", "sonra", "once", "önce", "ise", "veya", "ama", "fakat", "ancak",
    "denklem", "cozum", "çözüm", "sonuc", "sonuç", "deger", "değer", "birim",
    "hiz", "hız", "ivme", "kuvvet", "enerji", "kutle", "kütle", "momentum",
    "basinc", "basınç", "sicaklik", "sıcaklık", "elektrik", "manyetik", "alan",
    "dalga", "frekans", "periyot", "turev", "türev", "integral", "limit",
    "matris", "vektor", "vektör", "fonksiyon", "olasilik", "olasılık", "teorem",
    "ispat", "hipotez", "akis", "akış", "potansiyel", "voltaj", "akim", "akım",
    "direnc", "direnç", "kapasite", "induktans", "entropi", "termodinamik",
    "kuantum", "relativite", "gravitasyon", "newton", "einstein", "maxwell",
    "schrodinger", "lagrange", "hamilton", "fourier", "laplace", "gauss",
    # English common stems & math/physics vocabulary
    "the", "and", "for", "with", "that", "this", "from", "where", "when", "then",
    "let", "given", "find", "solve", "prove", "compute", "evaluate", "therefore",
    "equation", "solution", "result", "value", "mass", "velocity", "acceleration",
    "force", "energy", "kinetic", "potential", "momentum", "pressure", "volume",
    "temperature", "entropy", "electric", "magnetic", "field", "charge", "current",
    "voltage", "resistance", "wave", "frequency", "wavelength", "derivative",
    "integral", "matrix", "vector", "function", "theorem", "proof", "boundary",
    "condition", "quantum", "photon", "electron", "proton", "nucleus", "gravity",
]


class SaraMathTokenizer:
    """Deterministic digit-isolated BPE tokenizer with 32,768 vocabulary slots."""

    def __init__(
        self,
        vocab_size: int = 32768,
        vocab: Optional[dict[str, int]] = None,
        merges: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        if vocab_size < 1024:
            raise ValueError(f"vocab_size must be >= 1024, got {vocab_size}")
        self.vocab_size = vocab_size
        self.merges: list[tuple[str, str]] = list(merges) if merges is not None else []

        if vocab is not None:
            if len(vocab) != vocab_size:
                raise ValueError(f"Expected vocab length {vocab_size}, got {len(vocab)}")
            self.vocab = dict(vocab)
        else:
            self.vocab = self._build_base_vocab(vocab_size)

        self.id_to_token: dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}
        self._special_set = set(SPECIAL_TOKENS)
        self._atomic_set = set(ATOMIC_LATEX_TOKENS) | set(ATOMIC_SYMBOL_TOKENS) | set(DIGIT_TOKENS)
        self._merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._reserved_cursor = self._find_first_reserved_id()

        special_pat = "|".join(re.escape(t) for t in sorted(SPECIAL_TOKENS, key=len, reverse=True))
        latex_pat = "|".join(re.escape(t) for t in sorted(ATOMIC_LATEX_TOKENS, key=len, reverse=True))
        symbol_pat = "|".join(re.escape(t) for t in ATOMIC_SYMBOL_TOKENS)
        self._pre_regex = re.compile(
            f"({special_pat})|({latex_pat})|([0-9])|({symbol_pat})|([^\\W\\d_]+)|(.)",
            flags=re.DOTALL,
        )
        self._alpha_word_regex = re.compile(r"^[^\W\d_]+$")
        self._byte_token_regex = re.compile(r"^<byte_([0-9a-f]{2})>$")

    @staticmethod
    def _build_base_vocab(vocab_size: int) -> dict[str, int]:
        vocab: dict[str, int] = {}

        def _add(tok: str) -> None:
            if tok not in vocab:
                vocab[tok] = len(vocab)

        for tok in SPECIAL_TOKENS:
            _add(tok)
        for tok in DIGIT_TOKENS:
            _add(tok)
        for tok in ATOMIC_LATEX_TOKENS:
            _add(tok)
        for tok in ATOMIC_SYMBOL_TOKENS:
            _add(tok)

        # Byte fallback tokens (256 slots) guarantee lossless UTF-8 encoding
        for b in range(256):
            _add(f"<byte_{b:02x}>")

        # Common whitespace and printable ASCII (excluding digits already added)
        for ch in [" ", "\n", "\t", "\r"]:
            _add(ch)
        for code in range(32, 127):
            _add(chr(code))

        # Turkish characters
        for ch in TURKISH_CHARS:
            _add(ch)

        # Domain stems (alphabetic only so digits never combine)
        for stem in BASE_DOMAIN_STEMS:
            if stem.isalpha():
                _add(stem)

        reserved_idx = 0
        while len(vocab) < vocab_size:
            slot = f"<reserved_{reserved_idx}>"
            if slot not in vocab:
                vocab[slot] = len(vocab)
            reserved_idx += 1

        return vocab

    def _find_first_reserved_id(self) -> int:
        for idx in range(self.vocab_size):
            tok = self.id_to_token.get(idx, "")
            if tok.startswith("<reserved_") and tok.endswith(">"):
                return idx
        return self.vocab_size

    @property
    def pad_token_id(self) -> int:
        return self.vocab["<pad>"]

    @property
    def bos_token_id(self) -> int:
        return self.vocab["<bos>"]

    @property
    def eos_token_id(self) -> int:
        return self.vocab["<eos>"]

    @property
    def unk_token_id(self) -> int:
        return self.vocab["<unk>"]

    def __len__(self) -> int:
        return len(self.vocab)

    def _bpe_word(self, word: str) -> list[str]:
        if word in self.vocab and not word.startswith("<reserved_"):
            return [word]
        pieces = list(word)
        if len(pieces) <= 1 or not self._merge_ranks:
            return pieces

        while len(pieces) >= 2:
            best_rank: Optional[int] = None
            best_pair: Optional[tuple[str, str]] = None
            for idx in range(len(pieces) - 1):
                pair = (pieces[idx], pieces[idx + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged_tok = best_pair[0] + best_pair[1]
            new_pieces: list[str] = []
            i = 0
            while i < len(pieces):
                if i + 1 < len(pieces) and pieces[i] == best_pair[0] and pieces[i + 1] == best_pair[1]:
                    new_pieces.append(merged_tok)
                    i += 2
                else:
                    new_pieces.append(pieces[i])
                    i += 1
            pieces = new_pieces
        return pieces

    def tokenize(self, text: str) -> list[str]:
        """Pre-tokenize text with mandatory single-digit isolation and atomic math/LaTeX symbols."""
        tokens: list[str] = []
        for match in self._pre_regex.finditer(text):
            g_special, g_latex, g_digit, g_sym, g_alpha, g_other = match.groups()
            if g_special is not None:
                tokens.append(g_special)
            elif g_latex is not None:
                tokens.append(g_latex)
            elif g_digit is not None:
                tokens.append(g_digit)
            elif g_sym is not None:
                tokens.append(g_sym)
            elif g_alpha is not None:
                for piece in self._bpe_word(g_alpha):
                    if piece in self.vocab:
                        tokens.append(piece)
                    else:
                        for b in piece.encode("utf-8"):
                            tokens.append(f"<byte_{b:02x}>")
            elif g_other is not None:
                if g_other in self.vocab:
                    tokens.append(g_other)
                else:
                    for b in g_other.encode("utf-8"):
                        tokens.append(f"<byte_{b:02x}>")
        return tokens

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_token_id)
        for tok in self.tokenize(text):
            ids.append(self.vocab.get(tok, self.unk_token_id))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        out_parts: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for token_id in ids:
            tok = self.id_to_token.get(int(token_id), "<unk>")
            if skip_special_tokens and tok in self._special_set:
                continue
            byte_match = self._byte_token_regex.match(tok)
            if byte_match is not None:
                byte_buf.append(int(byte_match.group(1), 16))
            else:
                _flush_bytes()
                out_parts.append(tok)

        _flush_bytes()
        return "".join(out_parts)

    def train_from_texts(
        self,
        texts: Iterable[str],
        save_dir: Optional[str | Path] = None,
        max_merges: Optional[int] = None,
        min_pair_freq: int = 2,
    ) -> int:
        """Learn BPE merges over alphabetic words only, filling <reserved_i> slots without merging digits."""
        word_counts: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for match in self._pre_regex.finditer(text):
                g_alpha = match.group(5)
                if g_alpha is not None and len(g_alpha) >= 2 and self._alpha_word_regex.match(g_alpha):
                    chars = tuple(g_alpha)
                    if all(c in self.vocab for c in chars):
                        word_counts[chars] += 1

        available_slots = self.vocab_size - self._reserved_cursor
        limit = available_slots if max_merges is None else min(available_slots, max_merges)
        added = 0

        while added < limit and word_counts:
            pair_freqs: Counter[tuple[str, str]] = Counter()
            for word_syms, freq in word_counts.items():
                for i in range(len(word_syms) - 1):
                    pair_freqs[(word_syms[i], word_syms[i + 1])] += freq
            if not pair_freqs:
                break

            best_pair, best_freq = pair_freqs.most_common(1)[0]
            if best_freq < min_pair_freq:
                break

            merged_tok = best_pair[0] + best_pair[1]
            if merged_tok not in self.vocab:
                slot_tok = self.id_to_token.get(self._reserved_cursor)
                if slot_tok is None or not slot_tok.startswith("<reserved_"):
                    break
                del self.vocab[slot_tok]
                self.vocab[merged_tok] = self._reserved_cursor
                self.id_to_token[self._reserved_cursor] = merged_tok
                self._reserved_cursor += 1
                added += 1

            rank = len(self.merges)
            self.merges.append(best_pair)
            self._merge_ranks[best_pair] = rank

            new_word_counts: Counter[tuple[str, ...]] = Counter()
            for word_syms, freq in word_counts.items():
                new_syms: list[str] = []
                i = 0
                while i < len(word_syms):
                    if (
                        i + 1 < len(word_syms)
                        and word_syms[i] == best_pair[0]
                        and word_syms[i + 1] == best_pair[1]
                    ):
                        new_syms.append(merged_tok)
                        i += 2
                    else:
                        new_syms.append(word_syms[i])
                        i += 1
                new_word_counts[tuple(new_syms)] += freq
            word_counts = new_word_counts

        if save_dir is not None:
            self.save_pretrained(save_dir)
        return added

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_class": "SaraMathTokenizer",
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        out_file = out_dir / "sara_tokenizer.json"
        out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_file

    @classmethod
    def from_pretrained(cls, save_dir: str | Path) -> "SaraMathTokenizer":
        tok_file = Path(save_dir) / "sara_tokenizer.json"
        if not tok_file.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")
        data = json.loads(tok_file.read_text(encoding="utf-8"))
        merges = [tuple(pair) for pair in data.get("merges", [])]
        return cls(
            vocab_size=int(data["vocab_size"]),
            vocab=data["vocab"],
            merges=merges,
        )
