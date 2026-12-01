"""Train a byte-level BPE tokenizer (`tokenizers.json`) on text files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from sara.data.tokenizer import HFTokenizerWrapper


def train_bpe_tokenizer(
    files: Sequence[str | Path],
    vocab_size: int = 32000,
    output_path: str | Path = "tokenizer.json",
    min_frequency: int = 2,
) -> HFTokenizerWrapper:
    """Train a byte-level BPE tokenizer on `files` and save to `output_path`.

    Special tokens `<pad>` (0), `<bos>` (1), `<eos>` (2) are registered first so
    their IDs are deterministic.

    Args:
        files: Sequence of text file paths to train on.
        vocab_size: Target vocabulary size (default `32000`).
        output_path: Destination `.json` file path (or directory).
        min_frequency: Minimum pair frequency for BPE merges (default `2`).

    Returns:
        Trained `HFTokenizerWrapper`.
    """
    str_files = [str(Path(f)) for f in files]
    for f in str_files:
        if not Path(f).exists():
            raise FileNotFoundError(f"Training text file not found: {f}")

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<pad>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train(files=str_files, trainer=trainer)

    wrapper = HFTokenizerWrapper(tokenizer)
    wrapper.save(output_path)
    return wrapper


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for training a byte-level BPE tokenizer."""
    parser = argparse.ArgumentParser(
        description="Train a byte-level BPE tokenizer (tokenizers.json) on text files."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        required=True,
        help="Input text file paths to train on.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000,
        help="Target vocabulary size (default: 32000).",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum frequency for merges (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="tokenizer.json",
        help="Output path for tokenizer.json.",
    )
    args = parser.parse_args(argv)

    wrapper = train_bpe_tokenizer(
        files=args.files,
        vocab_size=args.vocab_size,
        output_path=args.output,
        min_frequency=args.min_frequency,
    )
    print(
        f"Saved byte-level BPE tokenizer to {args.output} "
        f"(vocab_size={wrapper.vocab_size}, pad={wrapper.pad_token_id}, "
        f"bos={wrapper.bos_token_id}, eos={wrapper.eos_token_id})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
