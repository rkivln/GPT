from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import GPTConfig, GPTModel
from tokenizer import CharacterTokenizer
from training.checkpoint import load_checkpoint
from training.dataset import TextBatcher, load_text
from training.trainer import TrainConfig, Trainer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Mini-GPT on a local character corpus.")
    parser.add_argument("--data", default="data/input.txt")
    parser.add_argument("--resume", default=None, help="checkpoint path to resume")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    torch.manual_seed(1337)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    text = load_text(args.data)
    tokenizer = CharacterTokenizer.from_text(text)
    batcher = TextBatcher(tokenizer.encode(text), args.block_size)
    train_config = TrainConfig(
        batch_size=args.batch_size, max_iters=args.max_iters, learning_rate=args.learning_rate,
        eval_interval=args.eval_interval, checkpoint_every=args.checkpoint_every, output_dir=args.output_dir,
    )

    start_iteration = 0
    if args.resume:
        payload = load_checkpoint(args.resume, map_location=device)
        checkpoint_tokenizer = CharacterTokenizer.from_state_dict(payload["tokenizer"])
        if checkpoint_tokenizer.state_dict() != tokenizer.state_dict():
            raise ValueError("the current corpus vocabulary differs from the checkpoint tokenizer vocabulary")
        model = GPTModel(GPTConfig.from_dict(payload["model_config"]))
        if model.config.block_size != args.block_size:
            raise ValueError("--block-size must match the resumed checkpoint's model configuration")
        model.load_state_dict(payload["model_state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        start_iteration = int(payload["iteration"]) + 1
        print(f"Resuming from iteration {start_iteration} on {device}.")
    else:
        model = GPTModel(GPTConfig(
            vocab_size=tokenizer.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
            n_head=args.n_head, n_embd=args.n_embd, dropout=0.1,
        ))
        optimizer = None
        print(f"Starting new model: vocab={tokenizer.vocab_size}, device={device}")

    trainer = Trainer(model, tokenizer, batcher, train_config, device, optimizer, start_iteration)
    trainer.train()
    print(f"Saved checkpoint: {Path(args.output_dir) / 'checkpoints' / 'latest.pt'}")


if __name__ == "__main__":
    main()
