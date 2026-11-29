from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import GPTConfig, GPTModel
from visualization.architecture import architecture_diagram
from visualization.attention_viewer import attention_report, save_attention_heatmap


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a real Mini-GPT forward pass and inspect it.")
    parser.add_argument("--device", default=None, help="cpu, cuda, or default automatic selection")
    parser.add_argument("--attention-output", default="artifacts/attention.png")
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(42)
    config = GPTConfig()
    model = GPTModel(config).to(device).eval()
    input_ids = torch.tensor([[1, 5, 12, 3, 9, 20]], dtype=torch.long, device=device)
    details = model.inspect(input_ids)

    print(f"Device: {device}")
    print(architecture_diagram(model))
    print("\nTensor shapes:")
    for name, shape in details.shapes.items():
        print(f"  {name}: {shape}")
    labels = [str(v) for v in input_ids[0].tolist()]
    print("\n" + attention_report(details, labels))
    destination = save_attention_heatmap(details, labels, Path(args.attention_output))
    print(f"\nSaved real-attention heatmap to {destination.resolve()}")
    print("\nLogits are raw: use torch.nn.CrossEntropyLoss directly; it applies stable log-softmax internally.")


if __name__ == "__main__":
    main()
