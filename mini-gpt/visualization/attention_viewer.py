from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import torch

from model.gpt_model import ForwardDetails


def attention_report(details: ForwardDetails, token_labels: Sequence[str], layer: int = 0, head: int = 0) -> str:
    """Textual score/weight report for a captured real forward pass."""
    attention = details.attentions[layer]
    if len(token_labels) != attention.weights.shape[-1]:
        raise ValueError("token_labels length must match the inspected sequence length")
    weights = attention.weights[0, head]
    scores = attention.scores[0, head]
    return (
        f"Layer {layer + 1}, head {head + 1}; query/key tokens: {list(token_labels)}\n"
        f"Causal mask (1=visible):\n{attention.causal_mask.int().cpu()}\n"
        f"Scaled scores (-inf means future token):\n{scores.cpu()}\n"
        f"Attention weights:\n{weights.cpu()}"
    )


def save_attention_heatmap(details: ForwardDetails, token_labels: Sequence[str], output_path: str | Path, layer: int = 0, head: int = 0) -> Path:
    """Save a heatmap of actual attention weights for batch item zero."""
    attention = details.attentions[layer]
    weights = attention.weights[0, head].float().cpu()
    if len(token_labels) != weights.shape[0]:
        raise ValueError("token_labels length must match inspected sequence length")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(5, len(token_labels) * 0.65), max(4, len(token_labels) * 0.55)))
    image = ax.imshow(weights.numpy(), cmap="viridis", vmin=0)
    ax.set(title=f"Actual causal attention: layer {layer + 1}, head {head + 1}", xlabel="Key token", ylabel="Query token")
    ax.set_xticks(range(len(token_labels)), token_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(token_labels)), token_labels)
    fig.colorbar(image, ax=ax, label="attention weight")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output
