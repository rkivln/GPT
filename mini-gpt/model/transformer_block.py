from __future__ import annotations

from torch import Tensor, nn

from .attention import AttentionDetails, CausalSelfAttention


class MLP(nn.Module):
    """Position-wise MLP: Linear -> GELU -> Linear."""

    def __init__(self, n_embd: int, multiplier: int, dropout: float, bias: bool) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, multiplier * n_embd, bias=bias),
            nn.GELU(),
            nn.Linear(multiplier * n_embd, n_embd, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm residual Transformer block: x + Attn(LN(x)); x + MLP(LN(x))."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float, bias: bool, ffw_multiplier: int) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout, bias)
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = MLP(n_embd, ffw_multiplier, dropout, bias)

    def forward(self, x: Tensor, capture_attention: bool = False) -> tuple[Tensor, AttentionDetails | None]:
        attention_out, details = self.attn(self.ln_1(x), capture_attention)
        x = x + attention_out
        x = x + self.mlp(self.ln_2(x))
        return x, details
