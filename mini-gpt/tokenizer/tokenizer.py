from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CharacterTokenizer:
    """A deterministic character tokenizer built only from a supplied training corpus."""

    characters: list[str]

    def __post_init__(self) -> None:
        if not self.characters or len(set(self.characters)) != len(self.characters):
            raise ValueError("characters must be a non-empty list of unique symbols")
        self.stoi = {character: index for index, character in enumerate(self.characters)}
        self.itos = {index: character for index, character in enumerate(self.characters)}

    @property
    def vocab_size(self) -> int:
        return len(self.characters)

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        if not text:
            raise ValueError("cannot build a tokenizer from empty text")
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[character] for character in text]
        except KeyError as error:
            raise ValueError(f"character {error.args[0]!r} is not in this tokenizer vocabulary") from error

    def decode(self, ids: list[int]) -> str:
        try:
            return "".join(self.itos[int(index)] for index in ids)
        except KeyError as error:
            raise ValueError(f"token ID {error.args[0]!r} is not in this tokenizer vocabulary") from error

    def state_dict(self) -> dict[str, list[str]]:
        return {"characters": self.characters}

    @classmethod
    def from_state_dict(cls, state: dict[str, list[str]]) -> "CharacterTokenizer":
        return cls(list(state["characters"]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharacterTokenizer":
        return cls.from_state_dict(json.loads(Path(path).read_text(encoding="utf-8")))
