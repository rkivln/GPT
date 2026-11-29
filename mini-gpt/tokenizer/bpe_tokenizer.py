"""A small, deterministic byte-level BPE tokenizer implemented without external NLP packages."""
from __future__ import annotations

import base64
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


_PIECES = re.compile(r"\s+|\S+", flags=re.UNICODE)


@dataclass(eq=False)
class BPETokenizer:
    """Byte-pair encoding over UTF-8 bytes.

    IDs 0..255 are literal byte values. Each later ID is a learned merge, allowing every Unicode
    prompt to be represented while keeping the vocabulary fixed and fully serializable.
    """

    vocabulary: list[bytes]
    merges: list[tuple[int, int]]

    def __post_init__(self) -> None:
        if len(self.vocabulary) < 256:
            raise ValueError("a byte-level BPE vocabulary must contain all 256 byte tokens")
        if any(self.vocabulary[index] != bytes([index]) for index in range(256)):
            raise ValueError("the first 256 BPE tokens must be literal bytes in ID order")
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("BPE vocabulary contains duplicate byte strings")
        if len(self.merges) != len(self.vocabulary) - 256:
            raise ValueError("each non-byte vocabulary token must have exactly one merge rule")
        for offset, (left, right) in enumerate(self.merges):
            new_id = 256 + offset
            if not (0 <= left < new_id and 0 <= right < new_id):
                raise ValueError("BPE merge references a token that does not yet exist")
            if self.vocabulary[new_id] != self.vocabulary[left] + self.vocabulary[right]:
                raise ValueError("BPE merge does not reproduce its vocabulary token")

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    @classmethod
    def train(
        cls, text: str, vocab_size: int = 512, min_pair_frequency: int = 2, max_training_characters: int | None = 1_000_000,
    ) -> "BPETokenizer":
        """Learn frequent byte pairs from corpus pieces, deterministically.

        ``max_training_characters`` makes CPU training practical; pass ``None`` or ``0`` to use
        all supplied training text. The selected text must be the training split only.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 for byte-level BPE")
        if min_pair_frequency < 1:
            raise ValueError("min_pair_frequency must be positive")
        if not text:
            raise ValueError("cannot train BPE on empty text")
        if max_training_characters:
            text = text[:max_training_characters]
        pieces = _PIECES.findall(text)
        sequences: Counter[tuple[int, ...]] = Counter(tuple(piece.encode("utf-8")) for piece in pieces)
        vocabulary = [bytes([index]) for index in range(256)]
        merges: list[tuple[int, int]] = []

        while len(vocabulary) < vocab_size:
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence, frequency in sequences.items():
                for pair in zip(sequence, sequence[1:]):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break
            # Stable tie-breaking makes independently trained tokenizers reproducible.
            pair, frequency = max(pair_counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1]))
            if frequency < min_pair_frequency:
                break
            new_id = len(vocabulary)
            vocabulary.append(vocabulary[pair[0]] + vocabulary[pair[1]])
            merges.append(pair)
            replaced: Counter[tuple[int, ...]] = Counter()
            for sequence, count in sequences.items():
                merged: list[int] = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                replaced[tuple(merged)] += count
            sequences = replaced
        return cls(vocabulary, merges)

    @lru_cache(maxsize=200_000)
    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        tokens = list(piece.encode("utf-8"))
        for offset, pair in enumerate(self.merges):
            merged: list[int] = []
            index = 0
            new_id = 256 + offset
            while index < len(tokens):
                if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) == pair:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(tokens[index])
                    index += 1
            tokens = merged
        return tuple(tokens)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [token for piece in _PIECES.findall(text) for token in self._encode_piece(piece)]

    def decode(self, ids: list[int]) -> str:
        try:
            encoded = b"".join(self.vocabulary[int(token_id)] for token_id in ids)
        except (IndexError, ValueError) as error:
            raise ValueError("token ID is not in this BPE vocabulary") from error
        # Fresh models can sample arbitrary byte IDs mid-sequence. Replacement is necessary for
        # generation display, while encode()->decode() inputs remain exact UTF-8 round trips.
        return encoded.decode("utf-8", errors="replace")

    def state_dict(self) -> dict[str, object]:
        return {
            "type": "byte_bpe",
            "vocabulary": [base64.b64encode(token).decode("ascii") for token in self.vocabulary],
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "BPETokenizer":
        if state.get("type") != "byte_bpe":
            raise ValueError("not a byte-level BPE tokenizer state")
        raw_vocabulary = state.get("vocabulary")
        raw_merges = state.get("merges")
        if not isinstance(raw_vocabulary, list) or not isinstance(raw_merges, list):
            raise ValueError("invalid BPE tokenizer state")
        vocabulary = [base64.b64decode(token) for token in raw_vocabulary]
        merges = [tuple(int(value) for value in pair) for pair in raw_merges]
        return cls(vocabulary, merges)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_state_dict(json.loads(Path(path).read_text(encoding="utf-8")))
