"""Small, educational decoder-only GPT implemented with PyTorch primitives."""

from .config import GPTConfig
from .gpt_model import GPTModel, ForwardDetails

__all__ = ["GPTConfig", "GPTModel", "ForwardDetails"]
