from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from model import GPTModel
from .checkpoint import save_checkpoint
from .dataset import TextBatcher


@dataclass
class TrainConfig:
    batch_size: int = 8
    max_iters: int = 300
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_iters: int = 100
    weight_decay: float = 0.1
    eval_interval: int = 25
    eval_batches: int = 4
    grad_clip: float | None = 1.0
    checkpoint_every: int = 100
    output_dir: str = "outputs"

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.max_iters <= 0 or self.eval_interval <= 0 or self.eval_batches <= 0:
            raise ValueError("batch_size, max_iters, and evaluation settings must be positive")
        if self.learning_rate <= 0 or self.min_learning_rate < 0 or self.checkpoint_every <= 0:
            raise ValueError("learning rates must be non-negative/positive and checkpoint_every must be positive")
        if self.min_learning_rate > self.learning_rate or self.warmup_iters < 0 or self.weight_decay < 0:
            raise ValueError("min_learning_rate must not exceed learning_rate; warmup/weight_decay must be non-negative")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive or None")


class Trainer:
    """Autoregressive next-token trainer for the existing GPTModel."""

    def __init__(
        self,
        model: GPTModel,
        tokenizer: object,
        batcher: TextBatcher,
        config: TrainConfig,
        device: torch.device,
        optimizer: torch.optim.Optimizer | None = None,
        start_iteration: int = 0,
        best_val_loss: float = math.inf,
    ) -> None:
        if model.config.vocab_size != tokenizer.vocab_size:
            raise ValueError("model vocab_size must equal tokenizer vocab_size")
        if model.config.block_size != batcher.block_size:
            raise ValueError("model block_size must equal the batch sequence length")
        self.model, self.tokenizer, self.batcher = model.to(device), tokenizer, batcher
        self.config, self.device = config, device
        self.optimizer = optimizer or torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        for group in self.optimizer.param_groups:
            group["weight_decay"] = config.weight_decay
        self.start_iteration = start_iteration
        self.best_val_loss = best_val_loss
        self.history: list[dict[str, float | int]] = []
        self.output_dir = Path(config.output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_path = self.output_dir / "training_log.csv"

    def learning_rate_at(self, iteration: int) -> float:
        """Linear warmup followed by cosine decay using absolute (resumed) iteration numbers."""
        if iteration < self.config.warmup_iters:
            return self.config.learning_rate * (iteration + 1) / max(1, self.config.warmup_iters)
        if self.config.max_iters <= self.config.warmup_iters:
            return self.config.min_learning_rate
        progress = min(1.0, (iteration - self.config.warmup_iters) / (self.config.max_iters - self.config.warmup_iters))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.config.min_learning_rate + (self.config.learning_rate - self.config.min_learning_rate) * cosine

    def _set_learning_rate(self, iteration: int) -> float:
        learning_rate = self.learning_rate_at(iteration)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate

    @torch.no_grad()
    def estimate_loss(self) -> dict[str, float]:
        was_training = self.model.training
        self.model.eval()
        losses: dict[str, float] = {}
        for split in ("train", "val"):
            samples = []
            for _ in range(self.config.eval_batches):
                x, y = self.batcher.get_batch(split, self.config.batch_size, self.device)
                samples.append(float(self.model.loss(x, y).item()))
            losses[split] = sum(samples) / len(samples)
        self.model.train(was_training)
        return losses

    def _checkpoint_payload(self, iteration: int) -> dict:
        training_config = asdict(self.config)
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_config": self.model.config.to_dict(),
            "tokenizer": self.tokenizer.state_dict(),
            "iteration": iteration,
            "training_config": training_config,
            "best_validation_loss": self.best_val_loss,
        }

    def save_checkpoint(self, iteration: int, name: str | None = None) -> Path:
        filename = name or f"checkpoint_iter_{iteration:06d}.pt"
        return save_checkpoint(self.checkpoint_dir / filename, self._checkpoint_payload(iteration))

    def _write_log(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        existing = self.log_path.exists() and self.start_iteration > 0
        with self.log_path.open("a" if existing else "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["iteration", "train_loss", "val_loss", "val_perplexity", "learning_rate", "elapsed_seconds"])
            if not existing:
                writer.writeheader()
            writer.writerows(self.history)

    def _plot_history(self) -> Path:
        path = self.output_dir / "loss_curve.png"
        if not self.history:
            return path
        iterations = [entry["iteration"] for entry in self.history]
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(iterations, [entry["train_loss"] for entry in self.history], label="train")
        axis.plot(iterations, [entry["val_loss"] for entry in self.history], label="validation")
        axis.set(xlabel="iteration", ylabel="cross-entropy loss", title="Mini-GPT training loss")
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(path, dpi=160)
        plt.close(figure)
        return path

    def _write_config(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "experiment_config.json").write_text(json.dumps(asdict(self.config), indent=2), encoding="utf-8")

    def train(self) -> list[dict[str, float | int]]:
        """Perform actual forward/loss/backward/optimizer iterations and persist measurements."""
        started = time.perf_counter()
        self._write_config()
        self.model.train()
        for iteration in range(self.start_iteration, self.config.max_iters):
            learning_rate = self._set_learning_rate(iteration)
            x, y = self.batcher.get_batch("train", self.config.batch_size, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.model.loss(x, y)
            loss.backward()
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()

            should_evaluate = iteration % self.config.eval_interval == 0 or iteration == self.config.max_iters - 1
            if should_evaluate:
                losses = self.estimate_loss()
                record: dict[str, float | int] = {
                    "iteration": iteration,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "val_perplexity": math.exp(min(losses["val"], 20.0)),
                    "learning_rate": learning_rate,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                self.history.append(record)
                print(
                    f"iter {iteration:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                    f"ppl {record['val_perplexity']:.2f} | lr {record['learning_rate']:.2e} | "
                    f"elapsed {record['elapsed_seconds']:.1f}s | device {self.device}"
                )
                if losses["val"] < self.best_val_loss:
                    self.best_val_loss = losses["val"]
                    self.save_checkpoint(iteration, "best.pt")
            if (iteration + 1) % self.config.checkpoint_every == 0:
                self.save_checkpoint(iteration)

        self._write_log()
        self._plot_history()
        self.save_checkpoint(self.config.max_iters - 1, "final.pt")
        self.save_checkpoint(self.config.max_iters - 1, "latest.pt")
        return self.history
