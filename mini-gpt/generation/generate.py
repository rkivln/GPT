from __future__ import annotations

import torch

from model import GPTModel
from tokenizer import CharacterTokenizer


@torch.no_grad()
def generate_text(
    model: GPTModel,
    tokenizer: CharacterTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    device: torch.device | None = None,
    seed: int | None = None,
) -> str:
    """Sample characters autoregressively from learned logits; no hardcoded text is used."""
    if not prompt:
        raise ValueError("prompt must not be empty")
    if max_new_tokens < 0 or temperature <= 0:
        raise ValueError("max_new_tokens must be non-negative and temperature must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when supplied")
    device = device or next(model.parameters()).device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(ids[:, -model.config.block_size:])[:, -1, :] / temperature
        if top_k is not None:
            k = min(top_k, logits.size(-1))
            cutoff = torch.topk(logits, k).values[:, [-1]]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1, generator=generator)
        ids = torch.cat((ids, next_token), dim=1)
    model.train(was_training)
    return tokenizer.decode(ids[0].tolist())
