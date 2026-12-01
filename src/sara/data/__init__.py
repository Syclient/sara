"""Data preparation, tokenization, and dataset utilities for SARA."""

from sara.data.dataset import (
    PackedDataset,
    PadPerDocDataset,
    TaskDataset,
    collate_right_padded,
)
from sara.data.prepare import (
    iter_documents_from_files,
    iter_documents_from_hf,
    prepare_shards,
)
from sara.data.synthetic import (
    MQARDataset,
    NIAHDataset,
)
from sara.data.tokenizer import (
    ByteTokenizer,
    HFTokenizerWrapper,
    TokenizerProtocol,
    load_tokenizer,
)

__all__ = [
    "ByteTokenizer",
    "HFTokenizerWrapper",
    "TokenizerProtocol",
    "load_tokenizer",
    "iter_documents_from_files",
    "iter_documents_from_hf",
    "prepare_shards",
    "TaskDataset",
    "PackedDataset",
    "PadPerDocDataset",
    "collate_right_padded",
    "MQARDataset",
    "NIAHDataset",
]
