# Character vs BPE Mini-GPT comparison

## Configuration and best held-out checkpoints

| model | vocabulary | context | layers | heads | embedding | best validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| character quality_v1 | 283 | 64 | 2 | 4 | 64 | 2.2406 |
| BPE-512 fresh model | 1024 | 64 | 2 | 4 | 64 | 3.5195 |

- Character samples: `../quality_v1/generated_samples.txt`
- BPE samples: `generated_samples.txt`
- BPE training config: `experiment_config.json`; tokenizer rules: `tokenizer.json`; tokenizer-training settings: `bpe_tokenizer_config.json`.
- BPE final checkpoint: train loss 3.5189, validation loss 3.5739, validation perplexity 35.65.

Both models use the same Transformer depth/heads/embedding defaults and next-token cross entropy, but **their raw loss and perplexity are not directly comparable**: character tokens and BPE tokens represent different units. Compare each model's held-out trajectory and fixed-seed samples in its own tokenization space. BPE generally gives each context position more textual coverage; it is not a pretrained model and starts from freshly initialized weights.
