from __future__ import annotations

from torch import nn

from model.gpt_model import GPTModel


def parameter_report(model: GPTModel) -> str:
    """Return component counts from this model's real named parameters."""
    counts: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        group = name.split(".")[0]
        if name.startswith("blocks."):
            group = ".".join(name.split(".")[:2])
        counts[group] = counts.get(group, 0) + parameter.numel()
    rows = ["Parameter report (tied weights are counted once):"]
    rows += [f"  {name:<16} {count:>10,}" for name, count in counts.items()]
    rows.append(f"  {'TOTAL':<16} {sum(p.numel() for p in model.parameters()):>10,}")
    return "\n".join(rows)


def architecture_diagram(model: GPTModel) -> str:
    c = model.config
    block_lines = "\n".join(
        f"  Transformer Block {i}: LayerNorm -> {c.n_head}-head causal self-attention -> residual -> LayerNorm -> MLP ({c.n_embd} -> {c.ffw_multiplier * c.n_embd} -> {c.n_embd}) -> residual"
        for i in range(1, c.n_layer + 1)
    )
    return (
        f"Input token IDs [B,T] (T <= {c.block_size})\n"
        f"  -> token embedding [B,T,{c.n_embd}] + learned positional embedding [1,T,{c.n_embd}]\n"
        f"  -> summed embeddings [B,T,{c.n_embd}]\n{block_lines}\n"
        f"  -> final LayerNorm [B,T,{c.n_embd}]\n"
        f"  -> vocabulary projection [B,T,{c.vocab_size}] logits\n\n"
        f"Configuration: layers={c.n_layer}, heads={c.n_head}, head_size={c.n_embd // c.n_head}, embedding={c.n_embd}\n"
        + parameter_report(model)
    )


def model_summary(model: nn.Module) -> str:
    """Native PyTorch repr plus an accurate parameter report."""
    if not isinstance(model, GPTModel):
        raise TypeError("model_summary expects GPTModel")
    return f"{model}\n\n{parameter_report(model)}"
