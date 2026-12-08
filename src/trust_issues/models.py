"""Load open-weight models and tokenizers (Qwen2.5-Instruct family)."""

from __future__ import annotations

import torch


def load_model(name: str, device: str | None = None):
    """Return (model, tokenizer) in eval mode, in bf16.

    Teacher-forced scoring needs open weights: API models that only return
    logprobs for tokens they generated cannot run this method.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    return model, tok


def short_name(name: str) -> str:
    """'Qwen/Qwen2.5-1.5B-Instruct' -> 'Qwen2.5-1.5B-Instruct', for cache paths."""
    return name.rstrip("/").split("/")[-1]
