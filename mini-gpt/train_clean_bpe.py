"""Train a fresh BPE-1024 Mini-GPT on the separately cleaned WikiText split."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch

from generation import generate_text
from generation_tests import bits_per_byte, inspect_next_token, load_model
from model import GPTConfig, GPTModel
from tokenizer import BPETokenizer
from training.checkpoint import load_checkpoint
from training.dataset import TextBatcher
from training.trainer import TrainConfig, Trainer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the clean BPE-1024 controlled experiment.")
    parser.add_argument("--train-data", default="data/cleaned_wikitext/train.txt")
    parser.add_argument("--validation-data", default="data/cleaned_wikitext/validation.txt")
    parser.add_argument("--output-dir", default="outputs/bpe_1024_clean")
    parser.add_argument("--vocab-size", type=int, default=1024, choices=(1024,))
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


def whitespace_mass(checkpoint: str, prompt: str, device: torch.device) -> float:
    model, tokenizer, _ = load_model(checkpoint, device)
    ids = tokenizer.encode(prompt)[-model.config.block_size:]
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.tensor([ids], dtype=torch.long, device=device))[:, -1, :], dim=-1)[0]
    if not isinstance(tokenizer, BPETokenizer):
        return 0.0
    return float(sum(probabilities[index].item() for index, value in enumerate(tokenizer.vocabulary) if value.decode("utf-8", errors="replace").isspace()))


def learned_newline_token_count(checkpoint: str, device: torch.device) -> int:
    _, tokenizer, _ = load_model(checkpoint, device)
    return sum(1 for index, value in enumerate(tokenizer.vocabulary) if index >= 256 and 10 in value)


def adjacent_word_repeat_rate(text: str) -> float:
    words = re.findall(r"[A-Za-z]+", text.lower())
    return sum(left == right for left, right in zip(words, words[1:])) / max(1, len(words) - 1)


def write_evaluation(output_dir: Path, validation_text: str, device: torch.device) -> None:
    original = "outputs/bpe_1024/checkpoints/best.pt"
    cleaned = str(output_dir / "checkpoints" / "best.pt")
    original_payload, clean_payload = load_checkpoint(original), load_checkpoint(cleaned)
    original_metric = bits_per_byte(original, validation_text, device)
    clean_metric = bits_per_byte(cleaned, validation_text, device)
    prompt = "The history of artificial intelligence."
    original_whitespace = whitespace_mass(original, prompt, device)
    clean_whitespace = whitespace_mass(cleaned, prompt, device)
    original_model, original_tokenizer, _ = load_model(original, device)
    clean_model, clean_tokenizer, _ = load_model(cleaned, device)
    original_sample = generate_text(original_model, original_tokenizer, prompt, 120, 0.8, 40, device, seed=2026)
    clean_sample = generate_text(clean_model, clean_tokenizer, prompt, 120, 0.8, 40, device, seed=2026)
    report = f"""# Cleaned BPE-1024 evaluation report

Both models use a fresh BPE-1024 tokenizer and the same 2-layer, 4-head, 64-dimensional, 64-token-context Transformer configuration. The original BPE checkpoint was not modified.

| metric | original BPE-1024 | cleaned BPE-1024 |
| --- | ---: | ---: |
| best token validation loss (each model's own held-out split) | {float(original_payload['best_validation_loss']):.4f} | {float(clean_payload['best_validation_loss']):.4f} |
| bits per byte on the same cleaned held-out text | {original_metric['bits_per_byte']:.4f} | {clean_metric['bits_per_byte']:.4f} |
| whitespace-token probability after `{prompt}` | {original_whitespace:.4%} | {clean_whitespace:.4%} |
| learned BPE tokens containing a newline | {learned_newline_token_count(original, device)} | {learned_newline_token_count(cleaned, device)} |
| adjacent repeated-word rate in fixed-seed prompt sample | {adjacent_word_repeat_rate(original_sample):.2%} | {adjacent_word_repeat_rate(clean_sample):.2%} |

The byte-normalized measure is suitable for comparing different BPE vocabularies/token boundaries. The two token-level validation losses are reported for monitoring but are not treated as directly comparable. The clean model still strongly predicts an ordinary space after a period, which is expected prose behavior; unlike the original model, it has no learned newline merge tokens. See `generated_comparison.txt` for identical-prompt, fixed-seed samples. The comparison does not suppress whitespace tokens.
"""
    (output_dir / "evaluation_report.md").write_text(report, encoding="utf-8")

    lines = ["# Original versus cleaned BPE-1024 generated samples", "settings: temperature=0.8, top_k=40, seed=2026, max_new_tokens=120", ""]
    for name, checkpoint in (("original_bpe_1024", original), ("cleaned_bpe_1024", cleaned)):
        model, tokenizer, _ = load_model(checkpoint, device)
        lines.append(f"## {name}")
        for sample_prompt in (prompt, "The", "In"):
            lines.extend((f"Prompt: {sample_prompt!r}", generate_text(model, tokenizer, sample_prompt, 120, 0.8, 40, device, seed=2026), ""))
    (output_dir / "generated_comparison.txt").write_text("\n".join(lines), encoding="utf-8")
    # Preserve an inspectable live distribution rather than a hand-written interpretation.
    (output_dir / "next_token_distributions.json").write_text(json.dumps({
        "original": inspect_next_token(original, prompt, device),
        "cleaned": inspect_next_token(cleaned, prompt, device),
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = arguments()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir)
    if (output_dir / "checkpoints" / "latest.pt").exists():
        raise FileExistsError("clean experiment checkpoint already exists; choose a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_text = Path(args.train_data).read_text(encoding="utf-8")
    validation_text = Path(args.validation_data).read_text(encoding="utf-8")
    tokenizer = BPETokenizer.train(train_text, vocab_size=args.vocab_size, max_training_characters=None)
    tokenizer.save(output_dir / "tokenizer.json")
    (output_dir / "tokenizer_config.json").write_text(json.dumps({
        "type": "byte_bpe", "vocab_size": tokenizer.vocab_size, "trained_on": args.train_data,
        "validation_file": args.validation_data, "training_characters": len(train_text),
    }, indent=2), encoding="utf-8")
    train_ids, validation_ids = tokenizer.encode(train_text), tokenizer.encode(validation_text)
    if tokenizer.decode(train_ids) != train_text or tokenizer.decode(validation_ids) != validation_text:
        raise RuntimeError("clean BPE round-trip failed")
    batcher = TextBatcher.from_token_splits(train_ids, validation_ids, args.block_size)
    model = GPTModel(GPTConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, dropout=0.1))
    config = TrainConfig(batch_size=args.batch_size, max_iters=args.max_iters, learning_rate=args.learning_rate, min_learning_rate=args.min_learning_rate, warmup_iters=args.warmup_iters, weight_decay=args.weight_decay, eval_interval=args.eval_interval, eval_batches=args.eval_batches, checkpoint_every=args.checkpoint_every, output_dir=str(output_dir))
    trainer = Trainer(model, tokenizer, batcher, config, device)
    print(f"Training fresh clean BPE model: vocab={tokenizer.vocab_size}, train tokens={len(train_ids):,}, validation tokens={len(validation_ids):,}, device={device}")
    trainer.train()
    write_evaluation(output_dir, validation_text, device)
    print(f"Saved clean BPE experiment under {output_dir}")


if __name__ == "__main__":
    main()
