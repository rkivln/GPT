from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class AttentionDetails:
    """Detached tensors from one real attention forward pass, for inspection only."""

    query: Tensor
    key: Tensor
    value: Tensor
    scores: Tensor
    weights: Tensor
    causal_mask: Tensor


class CausalSelfAttention(nn.Module):
    """Manual multi-head causal attention, avoiding PyTorch Transformer abstractions."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float, bias: bool) -> None:
        super().__init__()
        if n_embd % n_head:
            raise ValueError("n_embd must divide evenly into n_head")
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer("causal_mask", torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)))

    def forward(self, x: Tensor, capture_attention: bool = False) -> tuple[Tensor, AttentionDetails | None]:
        batch, time, channels = x.shape
        if channels != self.n_head * self.head_size:
            raise ValueError(f"expected embedding size {self.n_head * self.head_size}, got {channels}")
        if time > self.causal_mask.size(0):
            raise ValueError("sequence exceeds configured block_size")

        q, k, v = self.qkv(x).split(channels, dim=-1)
        # [B,T,C] -> [B,H,T,head_size], independent attention per head.
        q = q.view(batch, time, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(batch, time, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(batch, time, self.n_head, self.head_size).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
        mask = self.causal_mask[:time, :time]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        attended = self.attn_dropout(weights) @ v
        attended = attended.transpose(1, 2).contiguous().view(batch, time, channels)
        output = self.resid_dropout(self.proj(attended))

        details = None
        if capture_attention:
            details = AttentionDetails(
                query=q.detach(), key=k.detach(), value=v.detach(), scores=scores.detach(),
                weights=weights.detach(), causal_mask=mask.detach(),
            )
        return output, details
