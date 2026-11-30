"""Inspect actual next-token probabilities and compare saved Mini-GPT checkpoints."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer import BPETokenizer, tokenizer_from_state_dict
from train_bpe import split_text
from training.checkpoint import load_checkpoint
from training.dataset import load_text


def load_model(checkpoint_path: str, device: torch.device) -> tuple[GPTModel, object, dict]:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model = GPTModel(GPTConfig.from_dict(checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer_from_state_dict(checkpoint["tokenizer"]), checkpoint


def token_display(tokenizer: object, token_id: int) -> dict[str, object]:
    if isinstance(tokenizer, BPETokenizer):
        raw = tokenizer.vocabulary[token_id]
        return {"id": token_id, "bytes_hex": raw.hex(), "text": raw.decode("utf-8", errors="replace")}
    return {"id": token_id, "text": tokenizer.decode([token_id])}


@torch.no_grad()
def inspect_next_token(checkpoint_path: str, prompt: str, device: torch.device, count: int = 10) -> dict[str, object]:
    model, tokenizer, checkpoint = load_model(checkpoint_path, device)
    ids = tokenizer.encode(prompt)
    context = torch.tensor([ids[-model.config.block_size:]], dtype=torch.long, device=device)
    probabilities = torch.softmax(model(context)[:, -1, :], dim=-1)[0]
    values, token_ids = torch.topk(probabilities, min(count, probabilities.numel()))
    return {
        "checkpoint": checkpoint_path,
        "tokenizer_type": type(tokenizer).__name__,
        "vocab_size": checkpoint["model_config"]["vocab_size"],
        "prompt_token_count": len(ids),
        "context_tokens_used": context.size(1),
        "context_window": model.config.block_size,
        "model_eval_mode": not model.training,
        "top_predictions": [
            {**token_display(tokenizer, int(token_id)), "probability": float(value)}
            for value, token_id in zip(values.cpu(), token_ids.cpu())
        ],
    }


@torch.no_grad()
def bits_per_byte(checkpoint_path: str, validation_text: str, device: torch.device, max_characters: int = 50_000) -> dict[str, float | int]:
    """Evaluate NLL per UTF-8 byte over fixed contiguous blocks; meaningful across tokenizers."""
    model, tokenizer, _ = load_model(checkpoint_path, device)
    text = validation_text[:max_characters]
    ids = tokenizer.encode(text)
    total_nll, total_bytes, predicted = 0.0, 0, 0
    for start in range(0, len(ids) - 1, model.config.block_size):
        length = min(model.config.block_size, len(ids) - start - 1)
        input_ids = ids[start : start + length]
        targets = ids[start + 1 : start + 1 + length]
        x = torch.tensor([input_ids], dtype=torch.long, device=device)
        y = torch.tensor(targets, dtype=torch.long, device=device)
        logits = model(x)[0]
        total_nll += float(F.cross_entropy(logits, y, reduction="sum").item())
        predicted += len(targets)
        if isinstance(tokenizer, BPETokenizer):
            total_bytes += sum(len(tokenizer.vocabulary[token]) for token in targets)
        else:
            total_bytes += sum(len(tokenizer.decode([token]).encode("utf-8")) for token in targets)
    return {"predicted_tokens": predicted, "predicted_bytes": total_bytes, "nats_per_byte": total_nll / total_bytes, "bits_per_byte": total_nll / total_bytes / math.log(2)}


def write_comparison(path: Path, device: torch.device) -> None:
    models = {
        "character_quality_v1": "outputs/quality_v1/checkpoints/best.pt",
        "bpe_512": "outputs/bpe_512/checkpoints/best.pt",
        "bpe_1024": "outputs/bpe_1024/checkpoints/best.pt",
    }
    text = load_text("data/input.txt")
    _, validation_text = split_text(text)
    prompts = ("The history of artificial intelligence.", "The", "In")
    lines = ["# Fixed-seed checkpoint comparison", "settings: temperature=0.8, top_k=40, seed=2026, max_new_tokens=120", ""]
    lines.append("## Byte-normalized held-out evaluation")
    for name, checkpoint in models.items():
        metric = bits_per_byte(checkpoint, validation_text, device)
        lines.append(f"- {name}: {metric['bits_per_byte']:.4f} bits/byte over {metric['predicted_bytes']:,} bytes ({metric['predicted_tokens']:,} predicted tokens)")
    lines.append("")
    for name, checkpoint in models.items():
        model, tokenizer, _ = load_model(checkpoint, device)
        lines.append(f"## {name}")
        for prompt in prompts:
            sample = generate_text(model, tokenizer, prompt, 120, 0.8, 40, device, seed=2026)
            lines.extend((f"Prompt: {prompt!r}", sample, ""))
    lines.append("Raw validation loss/perplexity is intentionally omitted from this comparison because token units differ. Bits per byte uses the same held-out raw-text prefix for all models.")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect GPT next-token probabilities or write model comparisons.")
    parser.add_argument("--checkpoint", default="outputs/bpe_1024/checkpoints/best.pt")
    parser.add_argument("--prompt", default="The history of artificial intelligence.")
    parser.add_argument("--top-count", type=int, default=10)
    parser.add_argument("--comparison-output", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.comparison_output:
        write_comparison(Path(args.comparison_output), device)
    print(json.dumps(inspect_next_token(args.checkpoint, args.prompt, device, args.top_count), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
