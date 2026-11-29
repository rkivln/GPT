import csv

import torch

from generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer import CharacterTokenizer
from training.checkpoint import load_checkpoint
from training.dataset import TextBatcher
from training.trainer import TrainConfig, Trainer


def test_tokenizer_roundtrip_and_batch_targets(tmp_path):
    tokenizer = CharacterTokenizer.from_text("banana bandana")
    path = tmp_path / "vocab.json"
    tokenizer.save(path)
    restored = CharacterTokenizer.load(path)
    assert restored.decode(restored.encode("banana")) == "banana"
    batcher = TextBatcher(restored.encode("banana bandana" * 20), block_size=4)
    x, y = batcher.get_batch("train", 3, torch.device("cpu"))
    assert x.shape == y.shape == (3, 4)
    for row_x, row_y in zip(x, y):
        assert torch.equal(row_x[1:], row_y[:-1])


def test_actual_training_checkpoint_and_generation(tmp_path):
    torch.manual_seed(5)
    text = "alice was curious about the rabbit hole. " * 40
    tokenizer = CharacterTokenizer.from_text(text)
    config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_layer=1, n_head=2, n_embd=8, dropout=0.0)
    model = GPTModel(config)
    batcher = TextBatcher(tokenizer.encode(text), block_size=8)
    train_config = TrainConfig(
        batch_size=2, max_iters=2, learning_rate=1e-2, eval_interval=1, eval_batches=1,
        checkpoint_every=1, output_dir=str(tmp_path / "outputs"),
    )
    before = model.embeddings.token.weight.detach().clone()
    trainer = Trainer(model, tokenizer, batcher, train_config, torch.device("cpu"))
    history = trainer.train()
    assert len(history) == 2 and all(entry["val_loss"] > 0 for entry in history)
    assert not torch.equal(before, model.embeddings.token.weight)
    with (tmp_path / "outputs" / "training_log.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2
    payload = load_checkpoint(tmp_path / "outputs" / "checkpoints" / "latest.pt")
    assert (tmp_path / "outputs" / "checkpoints" / "best.pt").is_file()
    assert (tmp_path / "outputs" / "checkpoints" / "final.pt").is_file()
    assert "best_validation_loss" in payload
    restored_tokenizer = CharacterTokenizer.from_state_dict(payload["tokenizer"])
    restored_model = GPTModel(GPTConfig.from_dict(payload["model_config"]))
    restored_model.load_state_dict(payload["model_state_dict"])
    torch.manual_seed(8)
    output = generate_text(restored_model, restored_tokenizer, "alice", 5, top_k=3, seed=8)
    assert output.startswith("alice") and len(output) == len("alice") + 5
    assert output == generate_text(restored_model, restored_tokenizer, "alice", 5, top_k=3, seed=8)


def test_warmup_then_cosine_learning_rate(tmp_path):
    text = "abc def ghi " * 30
    tokenizer = CharacterTokenizer.from_text(text)
    model = GPTModel(GPTConfig(vocab_size=tokenizer.vocab_size, block_size=4, n_layer=1, n_head=1, n_embd=4, dropout=0))
    trainer = Trainer(
        model, tokenizer, TextBatcher(tokenizer.encode(text), 4),
        TrainConfig(max_iters=100, warmup_iters=10, learning_rate=1e-3, min_learning_rate=1e-4, output_dir=str(tmp_path)),
        torch.device("cpu"),
    )
    assert trainer.learning_rate_at(0) == 1e-4
    assert trainer.learning_rate_at(9) == 1e-3
    assert abs(trainer.learning_rate_at(100) - 1e-4) < 1e-12
