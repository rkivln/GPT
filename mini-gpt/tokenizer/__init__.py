from .tokenizer import CharacterTokenizer
from .bpe_tokenizer import BPETokenizer


def tokenizer_from_state_dict(state: dict):
    """Load either legacy character tokenizer state or the new BPE state."""
    return BPETokenizer.from_state_dict(state) if state.get("type") == "byte_bpe" else CharacterTokenizer.from_state_dict(state)

__all__ = ["CharacterTokenizer", "BPETokenizer", "tokenizer_from_state_dict"]
