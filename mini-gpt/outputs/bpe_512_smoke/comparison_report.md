# Character vs BPE Mini-GPT comparison

- Character baseline: see `../quality_v1/evaluation_report.md` and `../quality_v1/generated_samples.txt`.
- BPE configuration: `experiment_config.json`; tokenizer: `tokenizer.json`.
- BPE final: train loss 6.2486, validation loss 6.2510, validation perplexity 518.53.

Both models use the same Transformer depth/heads/embedding defaults and next-token cross entropy, but **their raw loss and perplexity are not directly comparable**: character tokens and BPE tokens represent different units. Compare each model's held-out trajectory and fixed-seed samples in its own tokenization space. BPE generally gives each context position more textual coverage; it is not a pretrained model and starts from freshly initialized weights.
