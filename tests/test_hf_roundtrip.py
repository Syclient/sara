"""Unit tests for Hugging Face save_pretrained / from_pretrained bit-exact roundtrip and Auto classes."""

from __future__ import annotations

from pathlib import Path
import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from sara import SaraForCausalLM, SaraLMConfig


def test_save_and_from_pretrained_bit_exact_and_auto_registration(
    tmp_path: Path,
) -> None:
    """Verify save_pretrained/from_pretrained with safetensors & tied weights is bit-exact."""
    torch.manual_seed(606)
    cfg = SaraLMConfig.from_preset("asm01_tiny", tie_word_embeddings=True)
    model = SaraForCausalLM(cfg).to(dtype=torch.float32).eval()

    # Perturb special mixer parameters so we verify non-default values survive round-trip
    with torch.no_grad():
        model.model.layers[0].mixer.cayley_m_w.normal_(0.0, 0.5)
        model.model.layers[0].mixer.bias_alpha_e.add_(0.123)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 15))
    with torch.no_grad():
        orig_logits = model(input_ids, use_cache=False).logits

    save_dir = tmp_path / "sara_ckpt"
    model.save_pretrained(save_dir, safe_serialization=True)
    assert (save_dir / "model.safetensors").is_file()
    assert (save_dir / "config.json").is_file()

    # Load via SaraForCausalLM.from_pretrained
    loaded = SaraForCausalLM.from_pretrained(save_dir).to(dtype=torch.float32).eval()
    assert loaded.lm_head.weight is loaded.model.embed_tokens.weight

    with torch.no_grad():
        loaded_logits = loaded(input_ids, use_cache=False).logits

    assert orig_logits is not None and loaded_logits is not None
    # Bit-exact check (atol=0, rtol=0)
    assert torch.equal(orig_logits, loaded_logits)

    # Load via AutoConfig / AutoModelForCausalLM / AutoModel
    auto_cfg = AutoConfig.from_pretrained(save_dir)
    assert isinstance(auto_cfg, SaraLMConfig)

    auto_lm = AutoModelForCausalLM.from_pretrained(save_dir).to(dtype=torch.float32).eval()
    assert isinstance(auto_lm, SaraForCausalLM)
    assert auto_lm.lm_head.weight is auto_lm.model.embed_tokens.weight

    with torch.no_grad():
        auto_logits = auto_lm(input_ids, use_cache=False).logits
    assert auto_logits is not None
    assert torch.equal(orig_logits, auto_logits)

    auto_backbone = AutoModel.from_pretrained(save_dir).to(dtype=torch.float32).eval()
    with torch.no_grad():
        backbone_hidden = auto_backbone(input_ids, use_cache=False).last_hidden_state
        expected_hidden = model.model(input_ids, use_cache=False).last_hidden_state
    assert backbone_hidden is not None and expected_hidden is not None
    assert torch.equal(backbone_hidden, expected_hidden)
