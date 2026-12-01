"""Datasets (`PackedDataset`, `PadPerDocDataset`), `TaskDataset` protocol, and right-padding collator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
import torch
from torch.utils.data import Dataset


@runtime_checkable
class TaskDataset(Protocol):
    """Generic task dataset protocol accepted by the SARA `Trainer` and `Evaluator`.

    Any dataset yielding dictionaries with `'input_ids'` of shape `(L,)` and
    `'labels'` of shape `(L,)` (`-100` = ignored target position) satisfies this protocol.
    """

    def __len__(self) -> int:
        """Return number of examples in the dataset."""
        ...

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return dict with `'input_ids'` `(L,)` and `'labels'` `(L,)`."""
        ...


def collate_right_padded(
    batch: Sequence[dict[str, torch.Tensor]],
    pad_token_id: int = 256,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    """Collate a batch of `{'input_ids': (L_i,), 'labels': (L_i,)}` with right-padding.

    Args:
        batch: Sequence of sample dictionaries.
        pad_token_id: Token ID used to right-pad `input_ids`.
        ignore_index: Label value used to right-pad `labels` (default `-100`).

    Returns:
        Dictionary with `'input_ids'` `(B, max_L)`, `'labels'` `(B, max_L)`, and
        `'attention_mask'` `(B, max_L)` (`1` on valid tokens, `0` on right-padded positions).
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    bsz = len(batch)
    lengths = [int(item["input_ids"].numel()) for item in batch]
    max_len = max(lengths)

    # If all items already have the same length and no explicit attention_mask, fast stack
    if min(lengths) == max_len and all("attention_mask" not in item for item in batch):
        input_ids = torch.stack([item["input_ids"].to(torch.long) for item in batch], dim=0)
        labels = torch.stack([item["labels"].to(torch.long) for item in batch], dim=0)
        attention_mask = torch.ones((bsz, max_len), dtype=torch.long)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

    input_ids = torch.full((bsz, max_len), fill_value=int(pad_token_id), dtype=torch.long)
    labels = torch.full((bsz, max_len), fill_value=int(ignore_index), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq = item["input_ids"].to(torch.long)
        lbl = item["labels"].to(torch.long)
        cur_len = int(seq.numel())
        input_ids[i, :cur_len] = seq
        labels[i, :cur_len] = lbl
        if "attention_mask" in item:
            attention_mask[i, :cur_len] = item["attention_mask"].to(torch.long)
        else:
            attention_mask[i, :cur_len] = 1

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


class PackedDataset(Dataset[dict[str, torch.Tensor]]):
    """Fixed-window packed dataset over `.bin` memmap shards or token arrays.

    Documents in the shards are concatenated separated by `eos_token_id` with NO
    state reset at document boundaries inside a window (per the design notes.3).
    Given `(seed, epoch, rank, world_size)`, window start offsets are deterministically
    chosen and strictly disjoint across ranks.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        seq_len: int = 128,
        seed: int = 42,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        random_offset: bool = True,
        pre_shift_labels: bool = False,
        tokens: np.ndarray | Sequence[int] | None = None,
        eos_token_id: int = 258,
        pad_token_id: int = 256,
    ) -> None:
        """Initialize `PackedDataset` from `data_dir` (with `meta.json`) or `tokens`.

        Args:
            data_dir: Directory containing `meta.json` and `.bin` shards.
            seq_len: Window sequence length $L$.
            seed: Base random seed for window offset and permutation.
            epoch: Initial epoch index.
            rank: Distributed process rank in `[0, world_size - 1]`.
            world_size: Total number of distributed ranks.
            random_offset: If `True`, draws a deterministic random base offset in
                `[0, seq_len - 1]` and permutes window order per `(seed, epoch)`.
                If `False`, uses sequential windows starting at `0`.
            pre_shift_labels: If `False` (default, matching `SaraForCausalLM.forward`
                which shifts `logits[:, :-1]` vs `labels[:, 1:]` internally), returns
                `input_ids = window[:L]` and `labels = window[:L].clone()`.
                If `True`, reads `L + 1` tokens and returns `input_ids = window[:L]`,
                `labels = window[1:L+1]`.
            tokens: Optional in-memory token sequence (used when `data_dir is None`).
            eos_token_id: End-of-sequence token ID when `tokens` is passed directly.
            pad_token_id: Padding token ID when `tokens` is passed directly.
        """
        super().__init__()
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank}, world_size={world_size}")

        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.random_offset = bool(random_offset)
        self.pre_shift_labels = bool(pre_shift_labels)

        self._memmaps: list[np.ndarray] = []
        self._shard_Lengths: list[int] = []

        if data_dir is not None:
            dir_path = Path(data_dir)
            meta_path = dir_path / "meta.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"meta.json not found in {dir_path}")
            self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
            np_dtype = np.uint16 if self.meta["dtype"] == "uint16" else np.uint32
            self.vocab_size = int(self.meta["vocab_size"])
            self.eos_token_id = int(self.meta["eos_token_id"])
            self.pad_token_id = int(self.meta["pad_token_id"])

            for shard_info in self.meta["shards"]:
                spath = dir_path / shard_info["filename"]
                num_tok = int(shard_info["num_tokens"])
                if num_tok > 0:
                    mm = np.memmap(spath, dtype=np_dtype, mode="r", shape=(num_tok,))
                    self._memmaps.append(mm)
                    self._shard_Lengths.append(num_tok)
        elif tokens is not None:
            arr = np.asarray(tokens, dtype=np.int64)
            self._memmaps = [arr]
            self._shard_Lengths = [int(arr.size)]
            self.vocab_size = int(max(int(arr.max()) + 1 if arr.size > 0 else 259, 259))
            self.eos_token_id = int(eos_token_id)
            self.pad_token_id = int(pad_token_id)
            self.meta = {
                "vocab_size": self.vocab_size,
                "dtype": "int64",
                "total_tokens": int(arr.size),
                "eos_token_id": self.eos_token_id,
                "pad_token_id": self.pad_token_id,
            }
        else:
            raise ValueError("Provide either `data_dir` or `tokens` to PackedDataset.")

        self._cum_lengths = np.cumsum([0] + self._shard_Lengths, dtype=np.int64)
        self.total_tokens = int(self._cum_lengths[-1])
        self._window_span = self.seq_len + (1 if self.pre_shift_labels else 0)

        if self.total_tokens < self._window_span:
            raise ValueError(
                f"Total tokens ({self.total_tokens}) is smaller than required window span ({self._window_span})."
            )

        self.window_starts: torch.Tensor = torch.empty(0, dtype=torch.long)
        self.set_epoch(self.epoch)

    def set_epoch(self, epoch: int) -> None:
        """Deterministically recompute window start offsets for `(seed, epoch, rank)`."""
        self.epoch = int(epoch)
        span = self._window_span

        if self.random_offset:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + self.epoch * 1_000_003)
            max_slack = self.total_tokens - span
            upper = min(self.seq_len, max_slack + 1)
            if upper > 1:
                base_offset = int(torch.randint(0, upper, (1,), generator=gen).item())
            else:
                base_offset = 0
            all_starts = torch.arange(
                base_offset,
                self.total_tokens - span + 1,
                self.seq_len,
                dtype=torch.long,
            )
            perm = torch.randperm(all_starts.numel(), generator=gen)
            ordered_starts = all_starts[perm]
        else:
            ordered_starts = torch.arange(
                0,
                self.total_tokens - span + 1,
                self.seq_len,
                dtype=torch.long,
            )

        total_windows = int(ordered_starts.numel())
        usable = (total_windows // self.world_size) * self.world_size
        if usable == 0:
            raise ValueError(
                f"Not enough windows ({total_windows}) to partition across world_size={self.world_size}."
            )
        self.window_starts = ordered_starts[self.rank : usable : self.world_size].contiguous()

    def _read_slice(self, global_start: int, length: int) -> torch.Tensor:
        """Read `length` contiguous tokens starting at `global_start` across shards."""
        out = np.empty(length, dtype=np.int64)
        written = 0
        cur_pos = int(global_start)

        shard_idx = int(np.searchsorted(self._cum_lengths[1:], cur_pos, side="right"))
        while written < length and shard_idx < len(self._memmaps):
            shard_start = int(self._cum_lengths[shard_idx])
            local_offset = cur_pos - shard_start
            shard_arr = self._memmaps[shard_idx]
            avail = int(shard_arr.size) - local_offset
            take = min(length - written, avail)
            out[written : written + take] = shard_arr[local_offset : local_offset + take]
            written += take
            cur_pos += take
            shard_idx += 1

        if written != length:
            raise IndexError(
                f"Requested slice [{global_start}, {global_start + length}) exceeded total_tokens={self.total_tokens}"
            )
        return torch.from_numpy(out)

    def __len__(self) -> int:
        """Return number of windows assigned to this rank."""
        return int(self.window_starts.numel())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return `{'input_ids': (L,), 'labels': (L,)}` for window `index`."""
        start = int(self.window_starts[index].item())
        window = self._read_slice(start, self._window_span)
        if self.pre_shift_labels:
            input_ids = window[:-1].clone()
            labels = window[1:].clone()
        else:
            input_ids = window
            labels = window.clone()
        return {
            "input_ids": input_ids,
            "labels": labels,
        }


class PadPerDocDataset(Dataset[dict[str, torch.Tensor]]):
    """One-document-per-sequence dataset with right-padding and `labels = -100` on pad.

    Per the design notes.3 (`"pad_per_doc"` mode), each document is terminated by
    `eos_token_id`, truncated to `seq_len`, or right-padded with `pad_token_id` to
    `seq_len`, with `labels = -100` at all padded positions.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        documents: Sequence[Sequence[int]] | None = None,
        seq_len: int = 128,
        pad_token_id: int = 256,
        eos_token_id: int = 258,
        ignore_index: int = -100,
        seed: int = 42,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
    ) -> None:
        """Initialize `PadPerDocDataset` from a prepared `data_dir` or `documents` list."""
        super().__init__()
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank}, world_size={world_size}")

        self.seq_len = int(seq_len)
        self.ignore_index = int(ignore_index)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.shuffle = bool(shuffle)

        if data_dir is not None:
            dir_path = Path(data_dir)
            meta_path = dir_path / "meta.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"meta.json not found in {dir_path}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.pad_token_id = int(meta["pad_token_id"])
            self.eos_token_id = int(meta["eos_token_id"])
            np_dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32

            all_tokens_list: list[np.ndarray] = []
            for shard_info in meta["shards"]:
                spath = dir_path / shard_info["filename"]
                num_tok = int(shard_info["num_tokens"])
                if num_tok > 0:
                    mm = np.memmap(spath, dtype=np_dtype, mode="r", shape=(num_tok,))
                    all_tokens_list.append(np.asarray(mm, dtype=np.int64))
            flat = (
                np.concatenate(all_tokens_list, axis=0)
                if all_tokens_list
                else np.empty(0, dtype=np.int64)
            )
            # Split flat token array into documents ending at eos_token_id
            eos_positions = np.nonzero(flat == self.eos_token_id)[0]
            docs: list[np.ndarray] = []
            prev = 0
            for pos in eos_positions:
                doc_slice = flat[prev : int(pos) + 1]
                if doc_slice.size > 0:
                    docs.append(doc_slice)
                prev = int(pos) + 1
            if prev < flat.size:
                docs.append(flat[prev:])
            self._docs = docs
        elif documents is not None:
            self.pad_token_id = int(pad_token_id)
            self.eos_token_id = int(eos_token_id)
            docs = []
            for d in documents:
                arr = np.asarray(d, dtype=np.int64)
                if arr.size == 0:
                    continue
                if arr[-1] != self.eos_token_id:
                    arr = np.append(arr, self.eos_token_id)
                docs.append(arr)
            self._docs = docs
        else:
            raise ValueError("Provide either `data_dir` or `documents` to PadPerDocDataset.")

        if not self._docs:
            raise ValueError("PadPerDocDataset found 0 documents.")

        self.doc_indices: torch.Tensor = torch.empty(0, dtype=torch.long)
        self.set_epoch(self.epoch)

    def set_epoch(self, epoch: int) -> None:
        """Deterministically order and partition documents for `(seed, epoch, rank)`."""
        self.epoch = int(epoch)
        num_docs = len(self._docs)
        if self.shuffle:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + self.epoch * 1_000_003)
            ordered = torch.randperm(num_docs, generator=gen, dtype=torch.long)
        else:
            ordered = torch.arange(num_docs, dtype=torch.long)

        usable = (num_docs // self.world_size) * self.world_size
        if usable == 0:
            raise ValueError(
                f"Not enough documents ({num_docs}) to partition across world_size={self.world_size}."
            )
        self.doc_indices = ordered[self.rank : usable : self.world_size].contiguous()

    def __len__(self) -> int:
        """Return number of documents assigned to this rank."""
        return int(self.doc_indices.numel())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return right-padded `{'input_ids': (L,), 'labels': (L,), 'attention_mask': (L,)}`."""
        doc_idx = int(self.doc_indices[index].item())
        raw_doc = self._docs[doc_idx]
        valid_len = min(int(raw_doc.size), self.seq_len)

        input_ids = torch.full(
            (self.seq_len,), fill_value=self.pad_token_id, dtype=torch.long
        )
        labels = torch.full(
            (self.seq_len,), fill_value=self.ignore_index, dtype=torch.long
        )
        attention_mask = torch.zeros((self.seq_len,), dtype=torch.long)

        doc_tensor = torch.from_numpy(raw_doc[:valid_len].astype(np.int64, copy=False))
        input_ids[:valid_len] = doc_tensor
        labels[:valid_len] = doc_tensor
        attention_mask[:valid_len] = 1

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
