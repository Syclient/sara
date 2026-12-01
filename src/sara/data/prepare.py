"""Prepare memmap-friendly uint16/uint32 `.bin` token shards and `meta.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from sara.data.tokenizer import TokenizerProtocol, load_tokenizer


def iter_documents_from_files(
    files: Sequence[str | Path],
    doc_delimiter: str = "\n\n",
    text_key: str = "text",
) -> Iterable[str]:
    """Yield document strings from `.txt` or `.jsonl` files.

    For `.jsonl` files, each line is parsed as JSON and `obj[text_key]` is yielded.
    For text files, if `<|endoftext|>` appears in the file it is used as the document
    separator; otherwise `doc_delimiter` (default `'\\n\\n'`) is used when non-empty.
    """
    for fpath in files:
        p = Path(fpath)
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = str(obj.get(text_key, "")).strip()
                    if txt:
                        yield txt
        else:
            raw = p.read_text(encoding="utf-8")
            if "<|endoftext|>" in raw:
                parts = raw.split("<|endoftext|>")
            elif doc_delimiter:
                parts = raw.split(doc_delimiter)
            else:
                parts = [raw]
            for part in parts:
                cleaned = part.strip()
                if cleaned:
                    yield cleaned


def iter_documents_from_hf(
    dataset_name: str,
    split: str = "train",
    subset: str | None = None,
    text_key: str = "text",
    max_docs: int | None = None,
    streaming: bool = True,
) -> Iterable[str]:
    """Yield document strings from a Hugging Face `datasets` dataset (optional dependency)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The `datasets` package is required for --hf-dataset streaming. "
            "Install it or provide local text files via --input."
        ) from exc

    ds = load_dataset(dataset_name, name=subset, split=split, streaming=streaming)
    count = 0
    for row in ds:
        txt = str(row.get(text_key, "")).strip()
        if not txt:
            continue
        yield txt
        count += 1
        if max_docs is not None and count >= max_docs:
            break


def prepare_shards(
    output_dir: str | Path,
    tokenizer: TokenizerProtocol | str | Path | None = "byte",
    documents: Iterable[str] | None = None,
    input_files: Sequence[str | Path] | None = None,
    doc_delimiter: str = "\n\n",
    shard_size_tokens: int = 10_000_000,
    prefix: str = "shard",
    dtype: str | None = None,
) -> dict[str, Any]:
    """Tokenize documents separated by `eos_token_id` into `.bin` shards and write `meta.json`.

    Each non-empty document is encoded as `tokenizer.encode(doc, add_bos=False, add_eos=True)`
    so every document ends with `eos_token_id`.

    Args:
        output_dir: Directory where `<prefix>_00000.bin` and `meta.json` are written.
        tokenizer: `TokenizerProtocol` instance, `'byte'`, or path to `tokenizer.json`.
        documents: Optional iterable of document strings.
        input_files: Optional sequence of `.txt` / `.jsonl` files (used if `documents is None`).
        doc_delimiter: Delimiter for splitting plain-text files into documents.
        shard_size_tokens: Maximum tokens per `.bin` shard before rolling over.
        prefix: Filename prefix for `.bin` shards (default `'shard'`).
        dtype: Optional `'uint16'` or `'uint32'` override; auto-selected from `vocab_size` if `None`.

    Returns:
        The metadata dictionary written to `output_dir / "meta.json"`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok: TokenizerProtocol = (
        tokenizer
        if isinstance(tokenizer, TokenizerProtocol)
        else load_tokenizer(tokenizer)
    )

    if dtype is None:
        np_dtype_name = "uint16" if tok.vocab_size <= 65535 else "uint32"
    else:
        if dtype not in ("uint16", "uint32"):
            raise ValueError(f"Unsupported shard dtype: {dtype}. Must be 'uint16' or 'uint32'.")
        if dtype == "uint16" and tok.vocab_size > 65535:
            raise ValueError(
                f"vocab_size={tok.vocab_size} exceeds uint16 max (65535); use dtype='uint32'."
            )
        np_dtype_name = dtype

    np_dtype = np.uint16 if np_dtype_name == "uint16" else np.uint32

    if documents is None:
        if not input_files:
            raise ValueError("Provide either `documents` or `input_files` to prepare_shards().")
        doc_iter = iter_documents_from_files(input_files, doc_delimiter=doc_delimiter)
    else:
        doc_iter = documents

    shards_meta: list[dict[str, Any]] = []
    buffer: list[int] = []
    total_tokens = 0
    num_documents = 0
    shard_idx = 0

    def _flush_shard(tokens_slice: list[int], idx: int) -> None:
        shard_name = f"{prefix}_{idx:05d}.bin"
        shard_file = out_path / shard_name
        arr = np.asarray(tokens_slice, dtype=np_dtype)
        arr.tofile(shard_file)
        shards_meta.append(
            {
                "filename": shard_name,
                "num_tokens": int(arr.size),
            }
        )

    for doc in doc_iter:
        if not doc:
            continue
        encoded = tok.encode(doc, add_bos=False, add_eos=True)
        if not encoded:
            continue
        num_documents += 1
        buffer.extend(encoded)
        total_tokens += len(encoded)

        while len(buffer) >= shard_size_tokens:
            chunk = buffer[:shard_size_tokens]
            buffer = buffer[shard_size_tokens:]
            _flush_shard(chunk, shard_idx)
            shard_idx += 1

    if buffer or not shards_meta:
        _flush_shard(buffer, shard_idx)

    meta: dict[str, Any] = {
        "vocab_size": int(tok.vocab_size),
        "dtype": np_dtype_name,
        "total_tokens": int(total_tokens),
        "num_documents": int(num_documents),
        "pad_token_id": int(tok.pad_token_id),
        "bos_token_id": int(tok.bos_token_id),
        "eos_token_id": int(tok.eos_token_id),
        "shards": shards_meta,
    }

    meta_path = out_path / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `sara.data.prepare`."""
    parser = argparse.ArgumentParser(
        description="Tokenize text files or an HF dataset into uint16/uint32 .bin shards + meta.json."
    )
    parser.add_argument(
        "--input",
        nargs="*",
        default=None,
        help="Input .txt or .jsonl files.",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=None,
        help="Optional Hugging Face dataset name (streamed).",
    )
    parser.add_argument(
        "--hf-subset",
        type=str,
        default=None,
        help="Optional Hugging Face dataset config/subset.",
    )
    parser.add_argument(
        "--hf-split",
        type=str,
        default="train",
        help="Hugging Face dataset split (default: train).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Maximum documents to stream from HF dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for .bin shards and meta.json.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="byte",
        help="Tokenizer path (tokenizer.json) or 'byte' for ByteTokenizer.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=10_000_000,
        help="Maximum number of tokens per .bin shard (default: 10,000,000).",
    )
    parser.add_argument(
        "--doc-delimiter",
        type=str,
        default="\n\n",
        help="Document delimiter for plain text files (default: '\\n\\n').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["uint16", "uint32"],
        help="Optional explicit integer dtype ('uint16' or 'uint32').",
    )
    args = parser.parse_args(argv)

    if args.hf_dataset:
        docs = iter_documents_from_hf(
            dataset_name=args.hf_dataset,
            split=args.hf_split,
            subset=args.hf_subset,
            max_docs=args.max_docs,
        )
        meta = prepare_shards(
            output_dir=args.output_dir,
            tokenizer=args.tokenizer,
            documents=docs,
            shard_size_tokens=args.shard_size,
            dtype=args.dtype,
        )
    elif args.input:
        meta = prepare_shards(
            output_dir=args.output_dir,
            tokenizer=args.tokenizer,
            input_files=args.input,
            doc_delimiter=args.doc_delimiter,
            shard_size_tokens=args.shard_size,
            dtype=args.dtype,
        )
    else:
        parser.error("Provide either --input <files...> or --hf-dataset <name>.")
        return 1

    print(
        f"Prepared {len(meta['shards'])} shard(s) in {args.output_dir}: "
        f"{meta['total_tokens']:,} tokens across {meta['num_documents']:,} docs "
        f"(dtype={meta['dtype']}, vocab_size={meta['vocab_size']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
