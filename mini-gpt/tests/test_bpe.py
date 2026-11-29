import torch

from generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer import BPETokenizer, tokenizer_from_state_dict
from training.dataset import TextBatcher


def bpe() -> BPETokenizer:
    return BPETokenizer.train("banana bandana banana bandana\n" * 20, vocab_size=260)


def test_bpe_round_trip_and_vocabulary_size():
    tokenizer = bpe()
    text = "banana\nΔ bandana"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.vocab_size == 260


def test_bpe_save_reload_and_state_factory(tmp_path):
    tokenizer = bpe()
    path = tmp_path / "bpe_tokenizer.json"
    tokenizer.save(path)
    restored = BPETokenizer.load(path)
    from_state = tokenizer_from_state_dict(restored.state_dict())
    assert restored.state_dict() == tokenizer.state_dict() == from_state.state_dict()
    assert restored.encode("banana") == tokenizer.encode("banana")


def test_bpe_vocabulary_drives_model_and_generation():
    torch.manual_seed(1)
    tokenizer = bpe()
    text = "banana bandana banana bandana " * 30
    train_ids, val_ids = tokenizer.encode(text[:700]), tokenizer.encode(text[700:])
    batcher = TextBatcher.from_token_splits(train_ids, val_ids, block_size=4)
    model = GPTModel(GPTConfig(vocab_size=tokenizer.vocab_size, block_size=4, n_layer=1, n_head=2, n_embd=8, dropout=0))
    x, y = batcher.get_batch("train", 2, torch.device("cpu"))
    assert model(x).shape == (2, 4, tokenizer.vocab_size)
    assert model.loss(x, y).item() > 0
    output = generate_text(model, tokenizer, "banana", 3, top_k=5, seed=7)
    assert output.startswith("banana")
