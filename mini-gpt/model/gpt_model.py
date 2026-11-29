from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from .attention import AttentionDetails
from .config import GPTConfig
from .embeddings import TokenAndPositionEmbeddings
from .transformer_block import TransformerBlock


@dataclass
class ForwardDetails:
    logits: Tensor
    shapes: dict[str, tuple[int, ...]]
    attentions: list[AttentionDetails]


class GPTModel(nn.Module):
    """A small, trainable, decoder-only GPT. It consumes already-tokenized integer IDs."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = TokenAndPositionEmbeddings(config.vocab_size, config.block_size, config.n_embd, config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config.n_embd, config.n_head, config.block_size, config.dropout, config.bias, config.ffw_multiplier)
            for _ in range(config.n_layer)
        ])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.embeddings.token.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _validate_ids(self, token_ids: Tensor) -> None:
        if token_ids.ndim != 2:
            raise ValueError(f"token_ids must have shape [B,T], got {tuple(token_ids.shape)}")
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must be an integer tensor")
        _, time = token_ids.shape
        if time == 0 or time > self.config.block_size:
            raise ValueError(f"T must be in [1, configured block_size={self.config.block_size}], got {time}")
        if torch.any(token_ids < 0) or torch.any(token_ids >= self.config.vocab_size):
            raise ValueError(f"token IDs must be in [0, {self.config.vocab_size - 1}]")

    def forward(self, token_ids: Tensor) -> Tensor:
        """Return raw [B,T,vocab_size] logits. Do not softmax before CrossEntropyLoss."""
        self._validate_ids(token_ids)
        x = self.embeddings(token_ids)
        for block in self.blocks:
            x, _ = block(x)
        return self.lm_head(self.ln_f(x))

    def inspect(self, token_ids: Tensor) -> ForwardDetails:
        """Real forward pass plus detached, memory-safe attention tensors for visualization."""
        self._validate_ids(token_ids)
        x = self.embeddings(token_ids)
        shapes = {"input_ids": tuple(token_ids.shape), "embeddings": tuple(x.shape)}
        attentions: list[AttentionDetails] = []
        for i, block in enumerate(self.blocks, start=1):
            x, detail = block(x, capture_attention=True)
            shapes[f"block_{i}_output"] = tuple(x.shape)
            assert detail is not None
            attentions.append(detail)
        x = self.ln_f(x)
        shapes["final_norm"] = tuple(x.shape)
        logits = self.lm_head(x)
        shapes["logits"] = tuple(logits.shape)
        return ForwardDetails(logits=logits, shapes=shapes, attentions=attentions)

    def loss(self, input_ids: Tensor, targets: Tensor) -> Tensor:
        """Cross entropy for next-token targets, with raw logits (numerically stable)."""
        self._validate_ids(targets)
        if input_ids.shape != targets.shape:
            raise ValueError("input_ids and targets must have matching [B,T] shapes")
        logits = self(input_ids)
        return nn.functional.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))

    @torch.no_grad()
    def generate(self, token_ids: Tensor, max_new_tokens: int, temperature: float = 1.0) -> Tensor:
        if max_new_tokens < 0 or temperature <= 0:
            raise ValueError("max_new_tokens must be non-negative and temperature must be positive")
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.config.block_size:]
            logits = self(context)[:, -1, :] / temperature
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            token_ids = torch.cat((token_ids, next_id), dim=1)
        return token_ids

    def save(self, path: str | Path) -> None:
        torch.save({"config": self.config.to_dict(), "state_dict": self.state_dict()}, Path(path))

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "GPTModel":
        checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
        model = cls(GPTConfig.from_dict(checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"])
        return model
