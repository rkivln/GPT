# Mini GPT from Scratch

A small, educational **decoder-only Transformer language model** implemented with Python and PyTorch. This project explores how GPT-style models work internally by building the architecture, tokenizers, training pipeline, and text-generation workflow without using a hosted LLM API or pretrained GPT weights.

> **Project status:** Experimental / educational. The model trains and generates text, but current small-model experiments do not yet produce consistently fluent or reliable language. This is not a ChatGPT replacement or a production-ready assistant.

## What this project does

- Implements a GPT-style decoder-only Transformer in PyTorch.
- Includes token and positional embeddings, causal self-attention, multi-head attention, feed-forward layers, residual connections, and normalization.
- Trains model weights from random initialization using next-token prediction.
- Experiments with character-level and byte-level Byte Pair Encoding (BPE) tokenization.
- Trains on the WikiText-2 text corpus.
- Saves model checkpoints and training metrics.
- Generates text autoregressively from a prompt.
- Includes utilities and tests for tokenizer behavior, model inspection, and generation diagnostics.

## How it works

```mermaid
flowchart TD
    A[WikiText-2 training text] --> B[Tokenizer: Character or byte-level BPE]
    B --> C[Token IDs]
    C --> D[Token + positional embeddings]
    D --> E[Decoder-only Transformer blocks]
    E --> F[Vocabulary logits]
    F --> G[Next-token loss]
    G --> H[Backpropagation + AdamW]
    H --> E
    F --> I[Autoregressive text generation]
```

The model learns by predicting the next token in a sequence. During training, the prediction loss is used to update the model's parameters through backpropagation.

## Technology stack

- **Language:** Python
- **Deep learning:** PyTorch
- **Data:** WikiText-2
- **Tokenization experiments:** Character-level tokenization and byte-level BPE
- **Visualization / analysis:** Matplotlib and project visualization utilities
- **Testing:** Python test scripts / pytest-compatible tests

## Repository structure

The project is organized into the following main areas. Some generated folders (such as checkpoints and local datasets) are intentionally excluded from version control.

```text
mini-gpt/
├── model/                 # GPT configuration and Transformer implementation
├── tokenizer/             # Tokenizer implementations
├── training/              # Dataset and training utilities
├── generation/            # Text-generation utilities
├── visualization/         # Architecture and attention visualizations
├── tests/                 # Automated tests
├── data/                  # Local datasets (not committed)
├── outputs/               # Checkpoints and experiment outputs (not committed)
├── train.py               # Character-level training entry point
├── train_bpe.py           # BPE training entry point
├── generate.py             # Text-generation CLI
├── main.py                 # Model inspection / architecture utility
├── requirements.txt
└── README.md
```

Your local project may contain additional diagnostic scripts and experiment-specific files.

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/<YOUR_GITHUB_USERNAME>/mini-gpt-from-scratch.git
cd mini-gpt-from-scratch
```

Replace `<YOUR_GITHUB_USERNAME>` with your GitHub username.

### 2. Create a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks environment activation, you can use the following command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

Install a PyTorch build appropriate for your machine if it is not already covered by `requirements.txt`. Use the official selector at <https://pytorch.org/get-started/locally/> to choose CPU or a supported CUDA build.

## Training

### Character-level experiment

From the project root:

```powershell
python train.py
```

The training script uses the project's configured dataset and training settings. Check its command-line help or configuration before changing the defaults:

```powershell
python train.py --help
```

### Byte-level BPE experiment

Example command used for the 1,024-token vocabulary experiment:

```powershell
python train_bpe.py --output-dir outputs\bpe_1024 --vocab-size 1024 --bpe-train-chars 0 --device cpu
```

This creates a separate BPE experiment and initializes a new model. It does not continue from the character-level checkpoint. The BPE tokenizer and its vocabulary must remain paired with the checkpoint trained using that tokenizer.

For other options:

```powershell
python train_bpe.py --help
```

## Generate text

Example using a BPE-1,024 checkpoint:

```powershell
python generate.py --checkpoint outputs\bpe_1024\checkpoints\best.pt --prompt "The history of" --max-new-tokens 200 --temperature 0.7 --top-k 20 --seed 2026 --device cpu
```

Generation options such as temperature and top-k affect sampling behavior. They do not change the model's learned weights or guarantee better language quality.

**Important:** Always load a checkpoint with the exact tokenizer configuration and vocabulary used during its training. Do not pair a character-level checkpoint with a BPE tokenizer, or a BPE-512 checkpoint with a BPE-1,024 tokenizer.

## Experiments so far

The project has explored these configurations:

| Experiment | Tokenization | Vocabulary | Training | Reported result |
|---|---|---:|---:|---|
| Initial model | Character-level | 283 | 300 iterations | Training and generation pipeline verified |
| Quality experiment | Character-level | 283 | 3,000 iterations | Best validation loss reported: 2.2406 |
| BPE experiment | Byte-level BPE | 512 | 3,000 iterations | Best validation loss reported: 3.2217 |
| BPE experiment | Byte-level BPE | 1,024 | 3,000 iterations | Validation loss at iteration 2,950: 3.5195; final validation loss at iteration 2,999: 3.5739 |

These loss values are **not directly comparable across tokenizers**, because each tokenizer creates a different prediction vocabulary and token sequence. They should not be interpreted as a ranking of model quality. Generated samples and consistent evaluation metrics are also needed.

The current small models produce text, but generation quality remains limited and can include repetition, malformed words, or incoherent passages. Improving data preprocessing, context length, model capacity, and training methodology remains ongoing work.

## Tests and diagnostics

Run the project's test suite with:

```powershell
python -m pytest
```

The repository also includes diagnostic scripts for checking BPE tokenizer/checkpoint compatibility and next-token predictions. For example, if these scripts are present in your checkout:

```powershell
python tokenizer_tests.py --checkpoint outputs\bpe_1024\checkpoints\best.pt --tokenizer outputs\bpe_1024\tokenizer.json

python generation_tests.py --checkpoint outputs\bpe_1024\checkpoints\best.pt --prompt "The history of artificial intelligence." --top-count 12 --device cpu
```

Use the output paths from your own training run. Checkpoint and tokenizer paths can differ between experiments.

## Dataset

This project uses **WikiText-2** for language-model training experiments. Obtain it from the original dataset source and follow the dataset's terms and attribution requirements:

- Hugging Face dataset page: <https://huggingface.co/datasets/Salesforce/wikitext>

The raw dataset is not included in this repository. Do not commit downloaded corpora or generated checkpoints unless you have checked their size, licensing, and redistribution terms.

## Reproducibility and limitations

- Training can run on CPU. CUDA is available only when a compatible NVIDIA GPU and matching PyTorch build are installed.
- Results depend on the dataset version, tokenizer, random seed, configuration, and hardware.
- A small model trained for a few thousand iterations is a learning experiment, not a capable general-purpose language model.
- A lower validation loss is useful evidence, but it does not by itself prove that generated text is coherent or useful.
- Keep experiment configurations, tokenizer files, and checkpoints together so that each result can be reproduced.

## Roadmap

- [x] Implement a decoder-only GPT-style Transformer.
- [x] Build a training pipeline for next-token prediction.
- [x] Save checkpoints and training metrics.
- [x] Generate text from trained checkpoints.
- [x] Experiment with character-level and byte-level BPE tokenization.
- [x] Add tokenizer and generation diagnostics.
- [ ] Improve WikiText-2 preprocessing and dataset auditing.
- [ ] Evaluate model quality with consistent, documented metrics.
- [ ] Expand architecture and context-length experiments.
- [ ] Build a visual dashboard for tokens, attention, and training metrics.

## Contributing

Issues, suggestions, and pull requests are welcome. Please include reproduction steps, configuration details, and relevant logs when reporting a bug. Do not upload private data, API keys, or large generated checkpoints in pull requests.

## License

Choose and add a license before presenting this repository as open source. For example, add an MIT `LICENSE` file only if you intend to distribute your own project code under the MIT License. Dataset and third-party dependency terms remain separate.

---

**Built as a hands-on project to understand how GPT-style language models are implemented and trained.**
