"""Continue the preserved 300-step baseline with a reproducible quality experiment.

This runner never writes into ``outputs/checkpoints``. It resumes the copied baseline into
``outputs/quality_v1`` and verifies the corpus-derived tokenizer before loading any weights.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer import CharacterTokenizer
from training.checkpoint import load_checkpoint
from training.dataset import TextBatcher, load_text
from training.trainer import TrainConfig, Trainer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume Mini-GPT into an isolated quality_v1 experiment.")
    parser.add_argument("--data", default="data/input.txt")
    parser.add_argument("--resume", default="outputs/baseline_300/checkpoints/latest.pt")
    parser.add_argument("--output-dir", default="outputs/quality_v1")
    parser.add_argument("--max-iters", type=int, default=3000, help="absolute total iteration target")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--sample-tokens", type=int, default=160, help="tokens per fixed-seed evaluation sample")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def configure_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model(payload: dict, device: torch.device) -> tuple[GPTModel, CharacterTokenizer]:
    tokenizer = CharacterTokenizer.from_state_dict(payload["tokenizer"])
    model = GPTModel(GPTConfig.from_dict(payload["model_config"])).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model, tokenizer


def write_samples(path: Path, title: str, model: GPTModel, tokenizer: CharacterTokenizer, device: torch.device, max_new_tokens: int) -> None:
    """Record fixed-seed samples. Temperatures alter sampling, not learned parameters."""
    prompts = ("The", "In", "= ")
    lines = [title, "Sampling changes token selection only; it does not modify model weights.", ""]
    for temperature in (0.6, 0.8, 1.0):
        lines.append(f"## temperature={temperature}, top_k=40, seed=2026")
        for prompt in prompts:
            try:
                sample = generate_text(model, tokenizer, prompt, max_new_tokens, temperature, 40, device, seed=2026)
                lines.extend((f"Prompt: {prompt!r}", sample, ""))
            except ValueError as error:
                lines.extend((f"Prompt: {prompt!r}", f"Skipped: {error}", ""))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_report(path: Path, baseline_losses: dict[str, float], final_history: list[dict[str, float | int]], trainer: Trainer, elapsed: float) -> None:
    final = final_history[-1]
    gap = float(final["val_loss"]) - float(final["train_loss"])
    if gap > 0.25:
        overfit = "Validation loss is materially above training loss; treat this as an overfitting signal."
    else:
        overfit = "No large train/validation loss gap is visible at the final measured point."
    experiment_name = trainer.output_dir.name
    report = f"""# {experiment_name} evaluation report

This is a small character-level GPT; a lower loss is evidence of improved next-character prediction, not fluency or intelligence.

## Checkpoints

- Baseline preserved: `outputs/baseline_300/checkpoints/latest.pt`
- Best validation checkpoint: `checkpoints/best.pt`
- Final checkpoint: `checkpoints/final.pt`

## Measured losses

| point | train loss | validation loss | validation perplexity |
| --- | ---: | ---: | ---: |
| resumed baseline estimate | {baseline_losses['train']:.4f} | {baseline_losses['val']:.4f} | {math.exp(min(baseline_losses['val'], 20)):.2f} |
| final iteration {final['iteration']} | {float(final['train_loss']):.4f} | {float(final['val_loss']):.4f} | {float(final['val_perplexity']):.2f} |

Final train/validation gap: {gap:.4f}. {overfit}

Duration of this runner: {elapsed:.1f} seconds. The actual temperature comparisons are in `generated_samples.txt`; use the same seed and prompt to compare checkpoints fairly.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    args = arguments()
    configure_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text, audit = load_text(args.data, return_audit=True)
    (output_dir / "corpus_audit.json").write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")
    derived_tokenizer = CharacterTokenizer.from_text(text)
    payload = load_checkpoint(args.resume, map_location=device)
    model, tokenizer = _load_model(payload, device)
    if tokenizer.state_dict() != derived_tokenizer.state_dict():
        raise ValueError(
            "normalized corpus vocabulary differs from checkpoint vocabulary. "
            "Create a new experiment from initialized weights instead of resuming this checkpoint."
        )
    if args.max_iters <= int(payload["iteration"]):
        raise ValueError("--max-iters must be greater than the checkpoint iteration")
    batcher = TextBatcher(tokenizer.encode(text), model.config.block_size)
    config = TrainConfig(
        batch_size=args.batch_size, max_iters=args.max_iters, learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate, warmup_iters=args.warmup_iters, weight_decay=args.weight_decay,
        eval_interval=args.eval_interval, eval_batches=args.eval_batches, grad_clip=args.grad_clip,
        checkpoint_every=args.checkpoint_every, output_dir=str(output_dir),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    trainer = Trainer(
        model, tokenizer, batcher, config, device, optimizer, start_iteration=int(payload["iteration"]) + 1,
        best_val_loss=float(payload.get("best_validation_loss", math.inf)),
    )
    baseline_losses = trainer.estimate_loss()
    print(f"Resuming iteration {trainer.start_iteration} -> {config.max_iters - 1} on {device}; baseline val={baseline_losses['val']:.4f}")
    write_samples(output_dir / "generated_samples.txt", "# Baseline samples", model, tokenizer, device, args.sample_tokens)
    started = time.perf_counter()
    history = trainer.train()
    elapsed = time.perf_counter() - started
    write_samples(output_dir / "generated_samples.txt", "# quality_v1 final samples", model, tokenizer, device, args.sample_tokens)
    write_report(output_dir / "evaluation_report.md", baseline_losses, history, trainer, elapsed)
    print(f"Quality experiment complete. Best validation loss: {trainer.best_val_loss:.4f}")


if __name__ == "__main__":
    main()
