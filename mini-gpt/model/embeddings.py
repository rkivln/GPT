from __future__ import annotations

import torch
from torch import Tensor, nn


class TokenAndPositionEmbeddings(nn.Module):
    """Adds learned token and absolute-position embeddings: [B,T] -> [B,T,C]."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab_size, n_embd)
        self.position = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: Tensor) -> Tensor:
        _, time = token_ids.shape
        positions = torch.arange(time, device=token_ids.device)
        return self.dropout(self.token(token_ids) + self.position(positions)[None, :, :])
