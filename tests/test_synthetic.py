"""Unit tests for synthetic associative recall datasets (MQARDataset and NIAHDataset)."""

from __future__ import annotations

import pytest
import torch

from sara.data.synthetic import MQARDataset, NIAHDataset


def test_mqar_determinism_and_shapes() -> None:
    """Verify MQARDataset determinism, tensor shapes, and unique keys per sequence."""
    ds1 = MQARDataset(num_samples=10, seq_len=64, num_pairs=8, num_queries=4, seed=123)
    ds2 = MQARDataset(num_samples=10, seq_len=64, num_pairs=8, num_queries=4, seed=123)

    assert len(ds1) == 10
    for i in range(10):
        item1 = ds1[i]
        item2 = ds2[i]
        assert torch.equal(item1["input_ids"], item2["input_ids"])
        assert torch.equal(item1["labels"], item2["labels"])
        assert item1["input_ids"].shape == (64,)
        assert item1["labels"].shape == (64,)


def test_mqar_keys_unique_and_labels_masking() -> None:
    """Verify unique keys, disjoint vocabulary ranges, and exact label masking at query answer positions."""
    num_pairs = 12
    num_queries = 6
    seq_len = 80
    ds = MQARDataset(
        num_samples=20,
        seq_len=seq_len,
        num_pairs=num_pairs,
        num_queries=num_queries,
        seed=42,
    )

    for i in range(len(ds)):
        item = ds[i]
        inp = item["input_ids"]
        lbl = item["labels"]
        meta = item["metadata"]

        # Check unique keys
        kv_pairs = meta["kv_pairs"]
        keys = [k for k, _ in kv_pairs]
        assert len(keys) == len(set(keys)) == num_pairs

        # Check disjoint ranges: keys in [0, 127], values in [128, 255]
        for k, v in kv_pairs:
            assert 0 <= k < 128
            assert 128 <= v < 256

        # Check queries are subset of shown keys and answer matches value
        kv_map = dict(kv_pairs)
        queries = meta["queries"]
        assert len(queries) == num_queries
        for q_key, q_val in queries:
            assert q_key in kv_map
            assert kv_map[q_key] == q_val

        # Check labels masking
        target_positions = meta["target_positions"]
        assert len(target_positions) == num_queries

        # Count of non-masked labels must equal num_queries
        supervised_mask = lbl != -100
        assert supervised_mask.sum().item() == num_queries

        for tp in target_positions:
            # Target label holds the answer value in [128, 256), while input_ids[tp]
            # holds a neutral filler token in [256, 512) so earlier answers are not
            # leaked to subsequent queries.
            assert 128 <= lbl[tp].item() < 256
            assert 256 <= inp[tp].item() < 512


def test_mqar_no_inter_query_answer_leakage() -> None:
    """Verify that MQARDataset does not leak ground-truth answer values into input_ids at query target positions."""
    ds = MQARDataset(
        num_samples=25,
        seq_len=64,
        num_pairs=8,
        num_queries=4,
        vocab_size=512,
        seed=777,
    )
    for i in range(len(ds)):
        item = ds[i]
        inp = item["input_ids"]
        lbl = item["labels"]
        meta = item["metadata"]
        for (qk, qv), q_pos, t_pos in zip(
            meta["queries"], meta["query_positions"], meta["target_positions"]
        ):
            assert inp[q_pos].item() == qk
            assert lbl[t_pos].item() == qv
            # Answer value qv must NOT appear in input_ids[t_pos] (it must be a filler token)
            assert inp[t_pos].item() != qv
            assert 256 <= inp[t_pos].item() < 512


def test_niah_needle_placement_and_retrievability() -> None:
    """Verify NIAH needle placement at specified depth, query targeting needle, and label correctness."""
    seq_len = 100
    depths = [0.1, 0.5, 0.9]

    for d in depths:
        ds = NIAHDataset(num_samples=5, seq_len=seq_len, depth=d, seed=999)
        assert len(ds) == 5

        for i in range(len(ds)):
            item = ds[i]
            inp = item["input_ids"]
            lbl = item["labels"]
            meta = item["metadata"]

            target_k = meta["needle_key"]
            target_v = meta["needle_val"]
            needle_pos = meta["needle_pos"]
            query_pos = meta["query_pos"]
            target_pos = meta["target_pos"]

            # Needle placed at needle_pos
            assert inp[needle_pos].item() == target_k
            assert inp[needle_pos + 1].item() == target_v

            # Query at query_pos and target at target_pos
            assert inp[query_pos].item() == target_k
            assert inp[target_pos].item() == target_v

            # Labels -100 everywhere except target_pos
            assert (lbl != -100).sum().item() == 1
            assert lbl[target_pos].item() == target_v

            # Verify depth proportional position
            expected_pos = int(round(d * (seq_len - 4)))
            assert needle_pos == expected_pos


def test_phase0_shift_convention_and_context_pairs() -> None:
    """exploration Gate: Verify exact single-shift alignment, query key input, and earlier context pair."""
    ds = MQARDataset(num_samples=5, seq_len=32, num_pairs=4, num_queries=4, vocab_size=512, seed=42)
    for idx in range(5):
        item = ds[idx]
        input_ids = item["input_ids"]
        labels = item["labels"]
        meta = item["metadata"]
        kv_dict = dict(meta["kv_pairs"])

        shift_labels = labels[1:]
        sup_pos = (shift_labels != -100).nonzero(as_tuple=False).squeeze(-1).tolist()
        if isinstance(sup_pos, int):
            sup_pos = [sup_pos]
        assert sup_pos == meta["query_positions"]

        for q_pos, t_pos, (qk, qv) in zip(
            meta["query_positions"], meta["target_positions"], meta["queries"]
        ):
            assert t_pos == q_pos + 1
            assert int(input_ids[q_pos]) == qk
            assert int(labels[q_pos]) == -100
            assert int(labels[t_pos]) == qv
            assert int(shift_labels[q_pos]) == qv
            assert kv_dict[qk] == qv
            assert any(
                int(input_ids[p]) == qk and int(input_ids[p + 1]) == qv
                for p in range(0, q_pos - 1)
            )


def test_phase0_loss_path_and_no_label_leakage() -> None:
    """exploration Gate: Verify loss is float32, mean over supervised positions only, and zero self-answer leakage."""
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from sara.baselines.mamba2_ref import Mamba2Config, Mamba2ForCausalLM
    from sara.baselines.transformer_baseline import TransformerConfig, TransformerForCausalLM
    from sara.configuration_sara import SaraLMConfig
    from sara.data.dataset import collate_right_padded
    from sara.modeling_sara import SaraForCausalLM

    ds = MQARDataset(num_samples=4, seq_len=32, num_pairs=4, num_queries=4, vocab_size=512, seed=99)
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_right_padded)))
    input_ids = batch["input_ids"]
    labels = batch["labels"]

    models = [
        SaraForCausalLM(SaraLMConfig(vocab_size=512, d_model=64, n_layers=2, n_heads=4, expand=1, k=4, nb=2)),
        Mamba2ForCausalLM(Mamba2Config(vocab_size=512, d_model=64, d_inner=64, n_heads=4, d_head=16, d_state=16, n_layers=2)),
        TransformerForCausalLM(TransformerConfig(vocab_size=512, d_model=64, n_heads=4, d_head=16, n_layers=2)),
    ]

    for model in models:
        model.eval()
        out = model(input_ids=input_ids, labels=labels, use_cache=False)
        assert out.loss is not None
        assert out.loss.dtype == torch.float32

        shift_logits = out.logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        mask = shift_labels != -100
        assert int(mask.sum().item()) == 16

        expected_loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
        assert torch.allclose(out.loss, expected_loss, atol=1e-6)

        # Verify corrupting answer token at t_pos does not affect logits at q_pos
        for q_pos, t_pos in zip(ds[0]["metadata"]["query_positions"], ds[0]["metadata"]["target_positions"]):
            corrupted = input_ids.clone()
            corrupted[:, t_pos] = 511
            out_corr = model(input_ids=corrupted, use_cache=False)
            assert torch.equal(out.logits[:, q_pos, :], out_corr.logits[:, q_pos, :])


def test_phase0_independent_eval_seeds() -> None:
    """exploration Gate: Verify train and eval datasets across seeds have zero sequence overlap."""
    for seed in [42, 43, 44]:
        train_ds = MQARDataset(num_samples=32, seq_len=64, num_pairs=4, num_queries=4, seed=seed)
        val_ds = MQARDataset(num_samples=32, seq_len=64, num_pairs=4, num_queries=4, seed=seed + 10_000)
        train_set = {tuple(train_ds[i]["input_ids"].tolist()) for i in range(len(train_ds))}
        val_set = {tuple(val_ds[i]["input_ids"].tolist()) for i in range(len(val_ds))}
        assert len(train_set & val_set) == 0

