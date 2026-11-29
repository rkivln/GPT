import torch

from model import GPTConfig, GPTModel


def config() -> GPTConfig:
    return GPTConfig(vocab_size=23, block_size=12, n_layer=2, n_head=2, n_embd=16, dropout=0.0)


def test_causality_and_forward_consistency():
    torch.manual_seed(9)
    model = GPTModel(config()).eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    changed_future = torch.tensor([[1, 2, 3, 9, 10]])
    assert torch.allclose(model(first)[:, :3], model(changed_future)[:, :3], atol=1e-6)
    assert torch.equal(model(first), model(first))


def test_gradients_and_optimizer_update():
    torch.manual_seed(2)
    model = GPTModel(config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    inputs, targets = torch.randint(0, 23, (2, 6)), torch.randint(0, 23, (2, 6))
    before = model.embeddings.token.weight.detach().clone()
    loss = model.loss(inputs, targets)
    loss.backward()
    assert model.embeddings.token.weight.grad is not None
    optimizer.step()
    assert not torch.equal(before, model.embeddings.token.weight)


def test_save_load_and_cpu_inference(tmp_path):
    torch.manual_seed(3)
    model = GPTModel(config()).eval()
    token_ids = torch.randint(0, 23, (1, 4))
    destination = tmp_path / "checkpoint.pt"
    model.save(destination)
    restored = GPTModel.load(destination, map_location="cpu").eval()
    assert next(restored.parameters()).device.type == "cpu"
    assert torch.equal(model(token_ids), restored(token_ids))


def test_parameter_count_is_nonzero_and_tied():
    model = GPTModel(config())
    assert sum(p.numel() for p in model.parameters()) > 0
    assert model.lm_head.weight.data_ptr() == model.embeddings.token.weight.data_ptr()
