"""Synthetic associative recall datasets: Multi-Query Associative Recall (MQAR) and Needle-In-A-Haystack (NIAH)."""

from __future__ import annotations

from typing import Any, Sequence
import torch
from torch.utils.data import Dataset


class MQARDataset(Dataset[dict[str, Any]]):
    """Multi-Query Associative Recall (MQAR) dataset.

    Format:
      - Tokens: `[k_0, v_0, ..., k_{M-1}, v_{M-1}, <filler...>, q_0, a_0, ..., q_{Q-1}, a_{Q-1}]`
      - Labels: `[-100, -100, ..., -100, -100, <-100...>, -100, a_0, ..., -100, a_{Q-1}]`

    Disjoint vocabulary ranges (default `vocab_size = 512`):
      - Keys: `[0, 127]`
      - Values: `[128, 255]`
      - Filler / distractors: `[256, 511]`
    """

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 128,
        num_pairs: int = 8,
        num_queries: int = 4,
        vocab_size: int = 512,
        key_range: tuple[int, int] = (0, 128),
        val_range: tuple[int, int] = (128, 256),
        filler_range: tuple[int, int] = (256, 512),
        seed: int = 42,
    ) -> None:
        super().__init__()
        if num_pairs < 1:
            raise ValueError(f"num_pairs must be >= 1, got {num_pairs}")
        if num_queries < 1 or num_queries > num_pairs:
            raise ValueError(f"num_queries must be in [1, num_pairs={num_pairs}], got {num_queries}")

        min_len = 2 * num_pairs + 2 * num_queries
        if seq_len < min_len:
            raise ValueError(
                f"seq_len ({seq_len}) is too short for num_pairs={num_pairs} and "
                f"num_queries={num_queries} (requires at least {min_len} tokens)."
            )

        self.num_samples = int(num_samples)
        self.seq_len = int(seq_len)
        self.num_pairs = int(num_pairs)
        self.num_queries = int(num_queries)
        self.vocab_size = int(vocab_size)
        self.key_min, self.key_max = key_range
        self.val_min, self.val_max = val_range
        self.filler_min, self.filler_max = filler_range
        self.seed = int(seed)

        if (self.key_max - self.key_min) < self.num_pairs:
            raise ValueError(
                f"Key range [{self.key_min}, {self.key_max}) has fewer keys "
                f"than required num_pairs ({self.num_pairs})."
            )

        self._examples: list[dict[str, Any]] = []
        self._generate_dataset()

    def _generate_dataset(self) -> None:
        gen = torch.Generator().manual_seed(self.seed)
        num_avail_keys = self.key_max - self.key_min
        num_avail_vals = self.val_max - self.val_min
        num_avail_fillers = self.filler_max - self.filler_min

        kv_len = 2 * self.num_pairs
        q_len = 2 * self.num_queries
        filler_len = self.seq_len - kv_len - q_len

        for _ in range(self.num_samples):
            # 1. Sample unique keys
            key_perm = torch.randperm(num_avail_keys, generator=gen)[: self.num_pairs]
            keys = (key_perm + self.key_min).tolist()

            # 2. Sample values
            val_indices = torch.randint(0, num_avail_vals, (self.num_pairs,), generator=gen)
            vals = (val_indices + self.val_min).tolist()

            # 3. Form KV pairs section
            kv_tokens: list[int] = []
            kv_positions: list[int] = []
            for i, (k, v) in enumerate(zip(keys, vals)):
                pos_k = len(kv_tokens)
                pos_v = pos_k + 1
                kv_tokens.extend([k, v])
                kv_positions.extend([pos_k, pos_v])

            # 4. Form filler gap
            if filler_len > 0:
                filler_indices = torch.randint(0, num_avail_fillers, (filler_len,), generator=gen)
                filler_tokens = (filler_indices + self.filler_min).tolist()
                filler_positions = list(range(kv_len, kv_len + filler_len))
            else:
                filler_tokens = []
                filler_positions = []

            # 5. Form query section: sample num_queries distinct query indices from pairs
            q_idx_perm = torch.randperm(self.num_pairs, generator=gen)[: self.num_queries].tolist()
            q_tokens: list[int] = []
            q_positions: list[int] = []
            target_positions: list[int] = []
            query_pairs: list[tuple[int, int]] = []

            base_q_pos = kv_len + filler_len
            q_filler_indices = torch.randint(
                0, num_avail_fillers, (self.num_queries,), generator=gen
            )
            q_fillers = (q_filler_indices + self.filler_min).tolist()

            labels = torch.full((self.seq_len,), fill_value=-100, dtype=torch.long)
            for j, qi in enumerate(q_idx_perm):
                qk = keys[qi]
                qv = vals[qi]
                cur_k_pos = base_q_pos + len(q_tokens)
                cur_v_pos = cur_k_pos + 1
                # Place a neutral filler token in input_ids at cur_v_pos so earlier
                # answers are not leaked into subsequent queries' context.
                q_tokens.extend([qk, q_fillers[j]])
                q_positions.append(cur_k_pos)
                target_positions.append(cur_v_pos)
                query_pairs.append((qk, qv))
                labels[cur_v_pos] = qv

            input_ids = torch.tensor(kv_tokens + filler_tokens + q_tokens, dtype=torch.long)

            metadata = {
                "kv_pairs": list(zip(keys, vals)),
                "queries": query_pairs,
                "kv_positions": kv_positions,
                "filler_positions": filler_positions,
                "query_positions": q_positions,
                "target_positions": target_positions,
            }

            self._examples.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "metadata": metadata,
                }
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._examples[index]


class NIAHDataset(Dataset[dict[str, Any]]):
    """Needle-In-A-Haystack (NIAH) synthetic token-level dataset.

    A random filler 'haystack' sequence of length `seq_len` with a key-value needle
    inserted at relative `depth` in `[0, 1]`, and a query for the needle key at the end.

    Tokens: `[<filler...>, needle_key, needle_val, <filler...>, query_key, target_val]`
    Labels: `[-100, ...,   -100,       -100,       -100, ...,   -100,      target_val]`
    """

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 128,
        depth: float = 0.5,
        num_distractors: int = 0,
        vocab_size: int = 512,
        key_range: tuple[int, int] = (0, 128),
        val_range: tuple[int, int] = (128, 256),
        filler_range: tuple[int, int] = (256, 512),
        seed: int = 42,
    ) -> None:
        super().__init__()
        if seq_len < 6:
            raise ValueError(f"seq_len must be >= 6, got {seq_len}")
        if not (0.0 <= depth <= 1.0):
            raise ValueError(f"depth must be in [0.0, 1.0], got {depth}")

        self.num_samples = int(num_samples)
        self.seq_len = int(seq_len)
        self.depth = float(depth)
        self.num_distractors = int(num_distractors)
        self.vocab_size = int(vocab_size)
        self.key_min, self.key_max = key_range
        self.val_min, self.val_max = val_range
        self.filler_min, self.filler_max = filler_range
        self.seed = int(seed)

        self._examples: list[dict[str, Any]] = []
        self._generate_dataset()

    def _generate_dataset(self) -> None:
        gen = torch.Generator().manual_seed(self.seed)
        num_avail_keys = self.key_max - self.key_min
        num_avail_vals = self.val_max - self.val_min
        num_avail_fillers = self.filler_max - self.filler_min

        for _ in range(self.num_samples):
            # 1. Fill entire sequence with background random filler tokens
            haystack = (
                torch.randint(0, num_avail_fillers, (self.seq_len,), generator=gen)
                + self.filler_min
            )

            # 2. Sample target key and value
            total_needles = 1 + self.num_distractors
            key_perm = torch.randperm(num_avail_keys, generator=gen)[:total_needles]
            keys = (key_perm + self.key_min).tolist()

            val_indices = torch.randint(0, num_avail_vals, (total_needles,), generator=gen)
            vals = (val_indices + self.val_min).tolist()

            target_key, target_val = keys[0], vals[0]

            # 3. Compute target needle position based on depth
            # Reserve last 2 tokens for query [target_key, target_val]
            max_needle_idx = self.seq_len - 4
            needle_pos = int(round(self.depth * max_needle_idx))
            needle_pos = max(0, min(needle_pos, max_needle_idx))

            haystack[needle_pos] = target_key
            haystack[needle_pos + 1] = target_val

            # 4. Insert optional distractor needles at other positions
            distractor_positions: list[int] = []
            if self.num_distractors > 0:
                available_positions = [
                    p
                    for p in range(0, max_needle_idx, 2)
                    if abs(p - needle_pos) >= 2
                ]
                if len(available_positions) >= self.num_distractors:
                    pos_perm = torch.randperm(len(available_positions), generator=gen)
                    for di in range(self.num_distractors):
                        d_pos = available_positions[pos_perm[di].item()]
                        haystack[d_pos] = keys[1 + di]
                        haystack[d_pos + 1] = vals[1 + di]
                        distractor_positions.extend([d_pos, d_pos + 1])

            # 5. Place query at end of sequence
            query_pos = self.seq_len - 2
            target_pos = self.seq_len - 1
            haystack[query_pos] = target_key
            haystack[target_pos] = target_val

            labels = torch.full((self.seq_len,), fill_value=-100, dtype=torch.long)
            labels[target_pos] = target_val

            metadata = {
                "needle_key": target_key,
                "needle_val": target_val,
                "needle_pos": needle_pos,
                "depth": self.depth,
                "query_pos": query_pos,
                "target_pos": target_pos,
                "distractor_positions": distractor_positions,
            }

            self._examples.append(
                {
                    "input_ids": haystack,
                    "labels": labels,
                    "metadata": metadata,
                }
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._examples[index]
