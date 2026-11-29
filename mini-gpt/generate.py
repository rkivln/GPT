from __future__ import annotations

import argparse
import sys

import torch

from generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer import tokenizer_from_state_dict
from training.checkpoint import load_checkpoint


def main() -> None:
    # WikiText-2 includes Unicode; Windows consoles may otherwise default to cp1252.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Generate sampled text from a trained Mini-GPT checkpoint.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--checkpoint", default="outputs/checkpoints/latest.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None, help="sampling seed for repeatable output")
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = load_checkpoint(args.checkpoint, map_location=device)
    tokenizer = tokenizer_from_state_dict(payload["tokenizer"])
    model = GPTModel(GPTConfig.from_dict(payload["model_config"])).to(device)
    model.load_state_dict(payload["model_state_dict"])
    print(generate_text(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_k, device, args.seed))


if __name__ == "__main__":
    main()
