"""Unit tests for sara.generate fallback and HF model.generate() greedy equivalence."""

from __future__ import annotations

import pytest
import torch

from sara import SaraForCausalLM, SaraLMConfig, generate


def test_sara_generate_greedy_matches_full_forward_rerun() -> None:
    """sara.generate greedy output must equal step-by-step argmax from full forward re-runs."""
    torch.manual_seed(505)
    cfg = SaraLMConfig.from_preset("asm01_tiny", chunk_size=8, eos_token_id=None)
    model = SaraForCausalLM(cfg).to(dtype=torch.float32).eval()

    bsz, prompt_len, max_new_tokens = 2, 11, 7
    prompt = torch.randint(0, cfg.vocab_size, (bsz, prompt_len))

    with torch.no_grad():
        gen_seq = generate(
            model,
            input_ids=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=None,
        )

        # Ground-truth greedy autoregression by re-running full forward at every step
        ref_seq = prompt.clone()
        for _ in range(max_new_tokens):
            logits = model(ref_seq, use_cache=False).logits
            assert logits is not None
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_seq = torch.cat([ref_seq, next_tok], dim=1)

        # Also verify Hugging Face GenerationMixin `model.generate()` matches identically
        hf_seq = model.generate(
            input_ids=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=0,
        )

    assert gen_seq.shape == (bsz, prompt_len + max_new_tokens)
    assert torch.equal(gen_seq, ref_seq)
    assert torch.equal(hf_seq, ref_seq)


def test_sara_generate_top_k_top_p_sampling_and_left_padding_guard() -> None:
    """Verify top-k / top-p sampling works reproducibly and rejects left-padding."""
    torch.manual_seed(506)
    cfg = SaraLMConfig.from_preset("asm01_tiny")
    model = SaraForCausalLM(cfg).eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 6))
    gen1 = torch.Generator().manual_seed(1234)
    gen2 = torch.Generator().manual_seed(1234)

    out1 = generate(
        model,
        prompt,
        max_new_tokens=5,
        do_sample=True,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        generator=gen1,
    )
    out2 = generate(
        model,
        prompt,
        max_new_tokens=5,
        do_sample=True,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        generator=gen2,
    )
    assert out1.shape == (2, 11)
    assert torch.equal(out1, out2)

    bad_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    with pytest.raises(ValueError, match="Left-padding is not supported"):
        _ = generate(model, prompt, max_new_tokens=3, attention_mask=bad_mask)
