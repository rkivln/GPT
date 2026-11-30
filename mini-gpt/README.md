# Mini-GPT: decoder-only Transformer from scratch

This project implements a compact GPT-style language model with ordinary PyTorch layers and tensor operations, plus a complete local training engine. It has no pretrained weights or external model APIs. The included character tokenizer, WikiText-2 training corpus, batcher, trainer and sampler train the model's own parameters end-to-end.

## Run it

From this directory in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python generate.py --prompt "The" --max-new-tokens 200
pytest -q
```

`train.py` selects CUDA when available and otherwise uses CPU. Its deliberately small default run performs 300 real CPU-friendly optimizer steps and writes `outputs/training_log.csv`, `outputs/loss_curve.png`, and `outputs/checkpoints/latest.pt`. `main.py` remains the architecture/attention inspector and writes `artifacts/attention.png`.

Resume an interrupted run with a matching data corpus and block size:

```powershell
python train.py --resume outputs/checkpoints/latest.pt --block-size 64 --max-iters 600
```

The official WikiText-2 training split is bundled in `data/input.txt`, so no network connection is required after setup. Its source is the [WikiText dataset from Salesforce](https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset/). Replace it with your own UTF-8 text to build a new character vocabulary and train a new model. For a faster smoke test, pass `--max-iters 5 --block-size 32 --n-embd 32 --n-head 4`.

## Quality experiment (Phase 3)

The original 300-step checkpoint is preserved at `outputs/baseline_300/checkpoints/latest.pt`; its SHA-256 matches the original checkpoint. Do not train into `outputs/baseline_300`. Instead, continue it into an isolated 3,000-step target with warmup, cosine learning-rate decay, AdamW weight decay, gradient clipping, periodic validation/perplexity, best-validation checkpointing, and fixed-seed samples:

```powershell
python train_quality.py --device cpu
python generate.py --checkpoint outputs/quality_v1/checkpoints/best.pt --prompt "The" --max-new-tokens 200 --temperature 0.8 --top-k 40 --seed 2026
```

The quality runner refuses to resume if conservative corpus normalization produces a vocabulary that differs from the checkpoint. Its `corpus_audit.json` records newline/control/BOM cleanup and preserves WikiText's meaningful `@-@` markers. In resume mode it audits—but does not remove—internal control-format symbols already present in the baseline tokenizer, because changing them would invalidate the checkpoint. Results live under `outputs/quality_v1/`: `checkpoints/best.pt`, `checkpoints/final.pt`, `training_log.csv`, `loss_curve.png`, `generated_samples.txt`, and `evaluation_report.md`. A lower validation loss/perplexity measures next-character prediction, not general intelligence or fluency. Temperatures `0.6`, `0.8`, and `1.0` change only sampling behavior, never learned weights.

## Byte-level BPE experiment

`train_bpe.py` learns a byte-level BPE vocabulary from the WikiText-2 **training split only**, then initializes a brand-new GPT output head with that vocabulary size. It never attempts to load a character-level checkpoint, because embedding/output matrices are vocabulary-specific. The existing character checkpoints remain unchanged.

```powershell
# Fresh 512-token BPE model; use --vocab-size 1024 for a larger token vocabulary.
python train_bpe.py --output-dir outputs\bpe_512 --vocab-size 512 --device cpu

# BPE checkpoints are automatically recognized by the same generation CLI.
python generate.py --checkpoint outputs\bpe_512\checkpoints\best.pt --prompt "The" --max-new-tokens 200 --temperature 0.8 --top-k 40 --seed 2026 --device cpu
```

The BPE tokenizer's byte vocabulary and ordered merge rules are saved in `outputs/bpe_512/tokenizer.json` and included in every BPE checkpoint. UTF-8 input round-trips exactly through valid encoded tokens; arbitrary early-generation byte sequences render invalid fragments as `�` rather than crashing. `comparison_report.md` links both models' fixed-seed samples and configurations. Do not compare BPE and character cross-entropy or perplexity as if they share a unit: each BPE token can represent multiple bytes/characters.

## Cleaned WikiText BPE-1024 experiment

`preprocessing.py` builds a separate clean split without altering `data/input.txt` or any existing checkpoint. It removes whitespace-only lines and literal WikiText `<unk>` placeholders, normalizes `@-@`, `@,@`, and `@.@` source markers, converts heading markup to ordinary title text, and preserves lexical words and punctuation. The clean BPE vocabulary is learned only from `data/cleaned_wikitext/train.txt`.

```powershell
python preprocessing.py
python train_clean_bpe.py --output-dir outputs\bpe_1024_clean --device cpu
python generate.py --checkpoint outputs\bpe_1024_clean\checkpoints\best.pt --prompt "The history of artificial intelligence." --max-new-tokens 200 --temperature 0.8 --top-k 40 --seed 2026 --device cpu
```

Read `outputs/bpe_1024_clean/dataset_audit.md` before comparing experiments. The clean experiment uses the same 2-layer, 4-head, embedding-64, context-64 architecture and 3,000-step schedule as BPE-1024. `evaluation_report.md` compares bits per byte on the same cleaned held-out text and reports whitespace/repetition behavior without suppressing any tokens.

## Architecture and dimensions

```text
Input token IDs [B,T]
  -> token embeddings [B,T,C] + learned position embeddings [1,T,C]
  -> Transformer block × n_layer
       LayerNorm -> causal multi-head attention -> residual add
       LayerNorm -> Linear(C,4C) -> GELU -> Linear(4C,C) -> residual add
  -> final LayerNorm
  -> Linear(C,vocab_size)
  -> raw vocabulary logits [B,T,vocab_size]
```

`B` is batch size (independent sequences), `T` sequence length, and `C` the embedding/channel size (`n_embd`). Every head has `head_size = C / n_head`; query, key and value tensors are `[B,n_head,T,head_size]`. Concatenated attention output is `[B,T,C]`.

With the default configuration, vocabulary size is 65, maximum context is 128, there are two blocks, four heads per block, and `C=128`. The executable parameter report is calculated from real model parameters, including correct de-duplication of tied weights.

## Components

- **Token embedding** maps each integer to a trainable `C`-vector; its gradient updates representations of observed token IDs.
- **Position embedding** encodes order, which pure attention otherwise lacks; gradients update the positions observed during training.
- **Pre-norm LayerNorm** normalizes features before each sublayer, making optimization more stable and retaining direct residual gradient paths.
- **Causal multi-head attention** lets position `t` choose relevant positions `0..t` using `softmax((Q K^T / sqrt(d_k)) + causal_mask) V`. Upper-triangle entries are `-inf` before softmax, producing exactly zero probability for the future. The matrix multiplications, softmax, and weighted sum are all differentiable.
- **MLP** is a nonlinear, position-wise `Linear -> GELU -> Linear` feature transformation. It shares weights across positions but does not mix them.
- **Residual connections** preserve the input around attention and MLP transformations, keeping information and gradients flowing through a stack of blocks.
- **Final normalization and language-model head** create one score per vocabulary entry for every sequence position. Default optional weight tying shares the input embedding and output-projection matrix.

Outputs are deliberately **raw logits**. `torch.nn.CrossEntropyLoss` internally applies stable `log_softmax`; adding a softmax first produces the wrong loss computation and worsens numerical stability.

## API

```python
import torch
from model import GPTConfig, GPTModel

model = GPTModel(GPTConfig(vocab_size=65))
ids = torch.randint(0, 65, (4, 32), dtype=torch.long)
logits = model(ids)                 # [4, 32, 65]
loss = model.loss(ids, ids)         # pass shifted targets in a training pipeline
details = model.inspect(ids)        # real shapes plus detached attention tensors
model.save("mini_gpt.pt")
restored = GPTModel.load("mini_gpt.pt")
```

The model validates input rank, integer dtype, ID range, and context length. `inspect()` is separate from regular `forward()` so attention data is retained only on demand. `save()` records configuration and weights together.

## Layout

```text
model/config.py                 configuration and validation
model/embeddings.py             trainable token and position embeddings
model/attention.py              manual Q/K/V, causal mask, softmax and projection
model/transformer_block.py      pre-norm attention/MLP residual block
model/gpt_model.py              composition, loss, generation and persistence
tokenizer/tokenizer.py          vocabulary-building character encoder/decoder with persistence
training/dataset.py             text validation, held-out split, shifted sliding-window batches
training/trainer.py             AdamW optimization, evaluation, CSV/graph monitoring
training/checkpoint.py          atomic model/optimizer/config/tokenizer checkpoints
generation/generate.py          temperature and optional top-k autoregressive sampling
train.py / generate.py          training and independently-loadable inference CLIs
visualization/architecture.py   parameter report and config-derived architecture text
visualization/attention_viewer.py real score/mask/weight reports and heatmaps
tests/                          architecture verification suite
```

Tests cover initialization/parameter presence, shapes, causal isolation (future IDs cannot alter earlier logits with dropout off), normalized attention, gradients, optimizer updates, persistence, CPU inference, tokenizer round-trips, shifted batches, actual held-out validation, checkpoint restoration, and sampled generation.

## Training next

Each training iteration samples `x` with shape `[B,T]` from only the training split and makes `y` the same window shifted one character forward. `GPTModel.loss(x, y)` calculates cross entropy over raw vocabulary logits, then AdamW updates the exact Transformer weights after backpropagation. Periodic evaluation uses separate held-out tokens and never calls `backward()`. The resulting checkpoint stores model weights, optimizer state, model config, tokenizer vocabulary, training config, and iteration so inference and resumption are reproducible.
