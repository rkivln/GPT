"""Auditable WikiText cleanup for a new, independent Mini-GPT experiment."""
from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from training.dataset import load_text
from train_bpe import split_text


MARKERS = {"@-@": "-", "@,@": ",", "@.@": "."}


@dataclass(frozen=True)
class DatasetStats:
    characters: int
    utf8_bytes: int
    total_lines: int
    empty_lines: int
    whitespace_only_lines: int
    nonempty_lines: int
    whitespace_percent: float
    literal_unk_markers: int
    marker_counts: dict[str, int]
    average_nonempty_line_length: float
    repeated_blank_line_runs: int
    longest_blank_line_run: int

    def to_dict(self) -> dict:
        return asdict(self)


def audit_text(text: str) -> DatasetStats:
    lines = text.splitlines()
    empty = sum(line == "" for line in lines)
    whitespace_only = sum(line != "" and not line.strip() for line in lines)
    nonempty = [line for line in lines if line.strip()]
    blank_runs, longest, current = 0, 0, 0
    for line in lines:
        if not line.strip():
            current += 1
        else:
            if current >= 2:
                blank_runs += 1
            longest = max(longest, current)
            current = 0
    if current >= 2:
        blank_runs += 1
    longest = max(longest, current)
    return DatasetStats(
        characters=len(text), utf8_bytes=len(text.encode("utf-8")), total_lines=len(lines),
        empty_lines=empty, whitespace_only_lines=whitespace_only, nonempty_lines=len(nonempty),
        whitespace_percent=round(100 * sum(char.isspace() for char in text) / max(1, len(text)), 4),
        literal_unk_markers=text.count("<unk>"), marker_counts={marker: text.count(marker) for marker in MARKERS},
        average_nonempty_line_length=round(sum(map(len, nonempty)) / max(1, len(nonempty)), 4),
        repeated_blank_line_runs=blank_runs, longest_blank_line_run=longest,
    )


def is_wikitext_heading(line: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= 3 and stripped.startswith("=") and stripped.endswith("=")


def clean_wikitext(text: str) -> tuple[str, dict[str, int]]:
    """Remove source artifacts without dropping lexical content or sentence punctuation."""
    retained: list[str] = []
    changes = Counter()
    for raw_line in text.splitlines():
        if not raw_line.strip():
            changes["removed_blank_or_whitespace_lines"] += 1
            continue
        line = raw_line.strip()
        heading = is_wikitext_heading(line)
        if heading:
            # Preserve the article/section words but discard only structural equals signs.
            line = line.strip("= ")
            changes["normalized_heading_lines"] += 1
        unknowns = line.count("<unk>")
        if unknowns:
            line = line.replace("<unk>", " ")
            changes["removed_literal_unk_markers"] += unknowns
        for marker, replacement in MARKERS.items():
            count = line.count(marker)
            if count:
                if marker == "@-@":
                    line = re.sub(r"\s*@-@\s*", replacement, line)
                else:
                    line = line.replace(marker, replacement)
                changes[f"normalized_{marker}"] += count
        line = re.sub(r"\s+", " ", line)
        line = re.sub(r"\s+([,.;:!?])", r"\1", line)
        line = re.sub(r"([([{])\s+", r"\1", line)
        line = re.sub(r"\s+([)\]}])", r"\1", line).strip()
        if heading and line and line[-1] not in ".!?":
            line += "."
        if line:
            retained.append(line)
    cleaned = " ".join(retained)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, dict(changes)


def write_audit_report(path: str | Path, original: DatasetStats, cleaned: DatasetStats, changes: dict[str, int]) -> None:
    report = f"""# WikiText-2 dataset audit and cleanup report

The project contains the WikiText-2 training file, which is deterministically split 90/10 before cleaning. The tokenizer is trained only on the cleaned training split.

| metric | original source | cleaned combined text |
| --- | ---: | ---: |
| characters | {original.characters:,} | {cleaned.characters:,} |
| UTF-8 bytes | {original.utf8_bytes:,} | {cleaned.utf8_bytes:,} |
| total lines | {original.total_lines:,} | {cleaned.total_lines:,} |
| empty lines | {original.empty_lines:,} | {cleaned.empty_lines:,} |
| whitespace-only lines | {original.whitespace_only_lines:,} | {cleaned.whitespace_only_lines:,} |
| non-empty lines | {original.nonempty_lines:,} | {cleaned.nonempty_lines:,} |
| whitespace percentage | {original.whitespace_percent:.3f}% | {cleaned.whitespace_percent:.3f}% |
| literal `<unk>` markers | {original.literal_unk_markers:,} | {cleaned.literal_unk_markers:,} |
| average non-empty line length | {original.average_nonempty_line_length:.2f} | {cleaned.average_nonempty_line_length:.2f} |
| repeated blank-line runs | {original.repeated_blank_line_runs:,} | {cleaned.repeated_blank_line_runs:,} |

## WikiText structural markers

Original counts: `@-@` = {original.marker_counts['@-@']:,}, `@,@` = {original.marker_counts['@,@']:,}, `@.@` = {original.marker_counts['@.@']:,}. All are converted to normal punctuation in the cleaned dataset.

## Applied changes

{chr(10).join(f'- `{name}`: {count:,}' for name, count in sorted(changes.items()))}

The cleanup removes only whitespace/structural source artifacts and literal unknown placeholders. Heading words, ordinary words, punctuation, and sentence-ending punctuation are preserved. Cleaned train and validation files are written independently after splitting the original source, preventing validation text from reaching BPE training.
"""
    Path(path).write_text(report, encoding="utf-8")


def build_clean_dataset(source: str | Path, output_dir: str | Path, report_path: str | Path) -> tuple[Path, Path]:
    text = load_text(source)
    train_raw, validation_raw = split_text(text)
    train_clean, train_changes = clean_wikitext(train_raw)
    validation_clean, validation_changes = clean_wikitext(validation_raw)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_path, validation_path = destination / "train.txt", destination / "validation.txt"
    train_path.write_text(train_clean, encoding="utf-8")
    validation_path.write_text(validation_clean, encoding="utf-8")
    all_clean = f"{train_clean} {validation_clean}"
    changes = Counter(train_changes)
    changes.update(validation_changes)
    write_audit_report(report_path, audit_text(text), audit_text(all_clean), dict(changes))
    return train_path, validation_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an auditable cleaned WikiText dataset.")
    parser.add_argument("--source", default="data/input.txt")
    parser.add_argument("--output-dir", default="data/cleaned_wikitext")
    parser.add_argument("--report", default="outputs/bpe_1024_clean/dataset_audit.md")
    args = parser.parse_args()
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    train_path, validation_path = build_clean_dataset(args.source, args.output_dir, args.report)
    print(f"Wrote cleaned training data: {train_path}")
    print(f"Wrote cleaned validation data: {validation_path}")
    print(f"Wrote audit report: {args.report}")


if __name__ == "__main__":
    main()
