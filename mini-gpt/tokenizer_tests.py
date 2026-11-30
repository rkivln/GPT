"""Executable integrity checks for a saved byte-level BPE checkpoint and tokenizer file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizer import BPETokenizer, tokenizer_from_state_dict
from training.checkpoint import load_checkpoint


def audit(checkpoint_path: str, tokenizer_path: str, text: str) -> dict[str, object]:
    checkpoint = load_checkpoint(checkpoint_path)
    checkpoint_tokenizer = tokenizer_from_state_dict(checkpoint["tokenizer"])
    file_tokenizer = BPETokenizer.load(tokenizer_path)
    if not isinstance(checkpoint_tokenizer, BPETokenizer):
        raise TypeError("checkpoint does not contain a byte-level BPE tokenizer")
    encoded = checkpoint_tokenizer.encode(text)
    report = {
        "checkpoint": checkpoint_path,
        "checkpoint_vocabulary_size": checkpoint["model_config"]["vocab_size"],
        "tokenizer_vocabulary_size": checkpoint_tokenizer.vocab_size,
        "merge_count": len(checkpoint_tokenizer.merges),
        "file_matches_checkpoint": file_tokenizer.state_dict() == checkpoint_tokenizer.state_dict(),
        "byte_coverage": all(checkpoint_tokenizer.vocabulary[index] == bytes([index]) for index in range(256)),
        "round_trip_input": text,
        "round_trip_output": checkpoint_tokenizer.decode(encoded),
        "round_trip_exact": checkpoint_tokenizer.decode(encoded) == text,
        "encoded_token_count": len(encoded),
        "literal_unk_token_ids": checkpoint_tokenizer.encode("<unk>"),
        "has_tokenizer_special_tokens": False,
    }
    if not all((report["file_matches_checkpoint"], report["byte_coverage"], report["round_trip_exact"])):
        raise RuntimeError("BPE checkpoint/tokenizer integrity check failed")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a saved BPE tokenizer and checkpoint.")
    parser.add_argument("--checkpoint", default="outputs/bpe_1024/checkpoints/best.pt")
    parser.add_argument("--tokenizer", default="outputs/bpe_1024/tokenizer.json")
    parser.add_argument("--text", default="The history of artificial intelligence.")
    args = parser.parse_args()
    print(json.dumps(audit(args.checkpoint, args.tokenizer, args.text), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
