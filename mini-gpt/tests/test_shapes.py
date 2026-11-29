import pytest
import torch

from model import GPTConfig, GPTModel


def test_variable_batch_and_sequence_shapes():
    model = GPTModel(GPTConfig(vocab_size=17, block_size=8, n_layer=2, n_head=2, n_embd=12, dropout=0))
    assert model(torch.randint(0, 17, (3, 5))).shape == (3, 5, 17)
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros(1, 9, dtype=torch.long))
    with pytest.raises(ValueError, match="token IDs"):
        model(torch.tensor([[17]]))


def test_inspection_shapes_are_real():
    model = GPTModel(GPTConfig(vocab_size=17, block_size=8, n_layer=2, n_head=2, n_embd=12, dropout=0))
    detail = model.inspect(torch.randint(0, 17, (2, 4)))
    assert detail.shapes["embeddings"] == (2, 4, 12)
    assert detail.attentions[0].query.shape == (2, 2, 4, 6)
    assert detail.logits.shape == (2, 4, 17)
