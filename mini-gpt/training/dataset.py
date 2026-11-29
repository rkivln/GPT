from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import unicodedata

import torch
from torch import Tensor


@dataclass(frozen=True)
class CorpusAudit:
    characters: int
    normalized_line_endings: int
    removed_bom: bool
    removed_controls: int
    detected_controls: int
    replacement_characters: int
    wikitext_dash_markers: int

    def to_dict(self) -> dict[str, int | bool]:
        return asdict(self)


def normalize_text(text: str, preserve_internal_controls: bool = True) -> tuple[str, CorpusAudit]:
    """Apply only lossless/safe cleanup while preserving WikiText punctuation and boundaries.

    This function deliberately retains WikiText's ``@-@`` punctuation token and all newlines.
    It strips only an optional *leading* UTF-8 BOM. Resume mode preserves internal controls because
    removing even a harmless-looking character changes the stored tokenizer vocabulary. For a new
    experiment, pass ``preserve_internal_controls=False`` to remove non-printing controls (except
    newlines/tabs). A resume run still checks its derived tokenizer before loading model state.
    """
    normalized_line_endings = text.count("\r\n") + (text.count("\r") - text.count("\r\n"))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    removed_bom = text.startswith("\ufeff")
    if removed_bom:
        text = text[1:]
    detected_controls = sum(
        1 for character in text if character not in "\n\t" and unicodedata.category(character)[0] == "C"
    )
    cleaned = text if preserve_internal_controls else "".join(
        character for character in text if character in "\n\t" or unicodedata.category(character)[0] != "C"
    )
    audit = CorpusAudit(
        characters=len(cleaned), normalized_line_endings=normalized_line_endings, removed_bom=removed_bom,
        removed_controls=len(text) - len(cleaned), detected_controls=detected_controls,
        replacement_characters=cleaned.count("\ufffd"),
        wikitext_dash_markers=cleaned.count("@-@"),
    )
    return cleaned, audit


def load_text(
    path: str | Path, return_audit: bool = False, preserve_internal_controls: bool = True
) -> str | tuple[str, CorpusAudit]:
    """Read UTF-8 text with resume-safe normalization and optional corpus audit."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"training corpus not found: {source}")
    text, audit = normalize_text(source.read_text(encoding="utf-8"), preserve_internal_controls)
    if not text.strip():
        raise ValueError("training corpus is empty")
    return (text, audit) if return_audit else text


class TextBatcher:
    """Samples sliding windows where target[t] is the next token after input[t]."""

    def __init__(self, token_ids: list[int], block_size: int, validation_fraction: float = 0.1) -> None:
        if block_size <= 0 or not 0 < validation_fraction < 1:
            raise ValueError("block_size must be positive and validation_fraction must be in (0, 1)")
        data = torch.tensor(token_ids, dtype=torch.long)
        minimum = block_size + 1
        if data.numel() < 2 * minimum:
            raise ValueError(f"corpus needs at least {2 * minimum} encoded characters for this block_size")
        split = int(data.numel() * (1 - validation_fraction))
        self.train_data, self.val_data = data[:split], data[split:]
        if self.train_data.numel() < minimum or self.val_data.numel() < minimum:
            raise ValueError("both train and validation partitions need at least block_size + 1 tokens")
        self.block_size = block_size

    @classmethod
    def from_token_splits(cls, train_ids: list[int], val_ids: list[int], block_size: int) -> "TextBatcher":
        """Create batches from already-separated token streams without validation leakage."""
        instance = cls.__new__(cls)
        minimum = block_size + 1
        instance.train_data = torch.tensor(train_ids, dtype=torch.long)
        instance.val_data = torch.tensor(val_ids, dtype=torch.long)
        if instance.train_data.numel() < minimum or instance.val_data.numel() < minimum:
            raise ValueError("both explicit token splits need at least block_size + 1 tokens")
        instance.block_size = block_size
        return instance

    def get_batch(self, split: str, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        source = self.train_data if split == "train" else self.val_data
        starts = torch.randint(0, source.numel() - self.block_size, (batch_size,))
        x = torch.stack([source[start : start + self.block_size] for start in starts])
        y = torch.stack([source[start + 1 : start + self.block_size + 1] for start in starts])
        if x.shape != (batch_size, self.block_size) or y.shape != x.shape:
            raise RuntimeError("batch generator produced an unexpected tensor shape")
        return x.to(device), y.to(device)
