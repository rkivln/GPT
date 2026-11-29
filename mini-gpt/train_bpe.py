"""Train a separate Mini-GPT experiment with a newly learned byte-level BPE vocabulary."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch

from generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer import BPETokenizer
from training.checkpoint import load_checkpoint
from training.dataset import TextBatcher, load_text
from training.trainer import TrainConfig, Trainer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a new Mini-GPT with a byte-level BPE tokenizer.")
    parser.add_argument("--data", default="data/input.txt")
    parser.add_argument("--output-dir", default="outputs/bpe_512")
    parser.add_argument("--vocab-size", type=int, default=512, choices=(512, 1024))
    parser.add_argument("--bpe-train-chars", type=int, default=1_000_000, help="0 uses every character in the training split")
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-iters", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def split_text(text: str, validation_fraction: float = 0.1) -> tuple[str, str]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    split = int(len(text) * (1 - validation_fraction))
    if split == 0 or split == len(text):
        raise ValueError("text is too short to split")
    return text[:split], text[split:]


def generate_samples(path: Path, model: GPTModel, tokenizer: BPETokenizer, device: torch.device) -> None:
    lines = ["# BPE Mini-GPT generated samples", "Sampling settings change selection, not learned model weights.", ""]
    for temperature in (0.6, 0.8, 1.0):
        lines.append(f"## temperature={temperature}, top_k=40, seed=2026")
        for prompt in ("The", "In", "= "):
            text = generate_text(model, tokenizer, prompt, 120, temperature, 40, device, seed=2026)
            lines.extend((f"Prompt: {prompt!r}", text, ""))
    path.write_text("\n".join(lines), encoding="utf-8")


def write_comparison(output_dir: Path) -> None:
    bpe_best = load_checkpoint(output_dir / "checkpoints" / "best.pt")
    with (output_dir / "training_log.csv").open(newline="", encoding="utf-8") as handle:
        bpe_final = list(csv.DictReader(handle))[-1]
    character_path = Path("outputs/quality_v1/checkpoints/best.pt")
    character = load_checkpoint(character_path) if character_path.is_file() else None
    bpe_config = bpe_best["model_config"]
    character_rows = "Character baseline checkpoint unavailable."
    if character:
        char_config = character["model_config"]
        character_rows = (
            f"| character quality_v1 | {char_config['vocab_size']} | {char_config['block_size']} | "
            f"{char_config['n_layer']} | {char_config['n_head']} | {char_config['n_embd']} | "
            f"{float(character.get('best_validation_loss', float('nan'))):.4f} |\n"
        )
    report = f"""# Character vs BPE Mini-GPT comparison

## Configuration and best held-out checkpoints

| model | vocabulary | context | layers | heads | embedding | best validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{character_rows}| BPE-512 fresh model | {bpe_config['vocab_size']} | {bpe_config['block_size']} | {bpe_config['n_layer']} | {bpe_config['n_head']} | {bpe_config['n_embd']} | {float(bpe_best['best_validation_loss']):.4f} |

- Character samples: `../quality_v1/generated_samples.txt`
- BPE samples: `generated_samples.txt`
- BPE training config: `experiment_config.json`; tokenizer rules: `tokenizer.json`; tokenizer-training settings: `bpe_tokenizer_config.json`.
- BPE final checkpoint: train loss {float(bpe_final['train_loss']):.4f}, validation loss {float(bpe_final['val_loss']):.4f}, validation perplexity {float(bpe_final['val_perplexity']):.2f}.

Both models use the same Transformer depth/heads/embedding defaults and next-token cross entropy, but **their raw loss and perplexity are not directly comparable**: character tokens and BPE tokens represent different units. Compare each model's held-out trajectory and fixed-seed samples in its own tokenization space. BPE generally gives each context position more textual coverage; it is not a pretrained model and starts from freshly initialized weights.
"""
    (output_dir / "comparison_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = arguments()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir)
    if (output_dir / "checkpoints" / "latest.pt").exists():
        raise FileExistsError(f"{output_dir} already has a BPE checkpoint; use a new --output-dir to avoid overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    text, audit = load_text(args.data, return_audit=True)
    train_text, val_text = split_text(text)
    tokenizer = BPETokenizer.train(train_text, args.vocab_size, max_training_characters=args.bpe_train_chars or None)
    tokenizer.save(output_dir / "tokenizer.json")
    (output_dir / "bpe_tokenizer_config.json").write_text(json.dumps({
        "tokenizer_type": "byte_bpe", "vocab_size_requested": args.vocab_size,
        "vocab_size_learned": tokenizer.vocab_size, "bpe_training_characters": args.bpe_train_chars,
        "trained_on": "training split only", "validation_fraction": 0.1,
    }, indent=2), encoding="utf-8")
    (output_dir / "corpus_audit.json").write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")
    train_ids, val_ids = tokenizer.encode(train_text), tokenizer.encode(val_text)
    if tokenizer.decode(train_ids) != train_text or tokenizer.decode(val_ids) != val_text:
        raise RuntimeError("BPE encode/decode round trip failed; refusing to train")
    batcher = TextBatcher.from_token_splits(train_ids, val_ids, args.block_size)
    model = GPTModel(GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, dropout=0.1,
    ))
    config = TrainConfig(
        batch_size=args.batch_size, max_iters=args.max_iters, learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate, warmup_iters=args.warmup_iters, weight_decay=args.weight_decay,
        eval_interval=args.eval_interval, eval_batches=args.eval_batches, checkpoint_every=args.checkpoint_every,
        output_dir=str(output_dir),
    )
    trainer = Trainer(model, tokenizer, batcher, config, device)
    print(f"Training fresh BPE model: vocab={tokenizer.vocab_size}, train tokens={len(train_ids):,}, val tokens={len(val_ids):,}, device={device}")
    history = trainer.train()
    generate_samples(output_dir / "generated_samples.txt", model, tokenizer, device)
    write_comparison(output_dir)
    print(f"Saved BPE tokenizer and checkpoints under {output_dir}")


if __name__ == "__main__":
    main()
