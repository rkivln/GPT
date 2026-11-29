import torch

from model.attention import CausalSelfAttention


def test_attention_weights_normalize_and_future_is_hidden():
    torch.manual_seed(0)
    attention = CausalSelfAttention(n_embd=8, n_head=2, block_size=6, dropout=0.0, bias=True).eval()
    _, details = attention(torch.randn(1, 4, 8), capture_attention=True)
    assert details is not None
    assert torch.allclose(details.weights.sum(dim=-1), torch.ones(1, 2, 4), atol=1e-6)
    assert torch.all(details.weights[:, :, 0, 1:] == 0)
    assert torch.isneginf(details.scores[:, :, 0, 1:]).all()
