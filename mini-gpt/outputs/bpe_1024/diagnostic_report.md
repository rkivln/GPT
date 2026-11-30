# BPE-1024 diagnostic and quality audit

## Scope and result

No checkpoint, tokenizer, architecture, or training log was modified. The audit found **no BPE-512/BPE-1024 mismatch and no tokenizer loading defect**. The observed incoherence is consistent with a small from-scratch model trained for 3,000 iterations on formatting-heavy, preprocessed WikiText-2—not an invalid checkpoint or broken token mapping.

## Tokenizer integrity

- Checkpoint: `checkpoints/best.pt`; tokenizer file: `tokenizer.json`.
- Checkpoint model vocabulary: 1,024; tokenizer vocabulary: 1,024; merge rules: 768.
- The tokenizer JSON state exactly equals the tokenizer state embedded in the checkpoint.
- IDs `0..255` are all literal byte tokens. This gives complete UTF-8 byte coverage; there is no unknown-token fallback.
- `"The history of artificial intelligence."` encodes to 17 BPE IDs and decodes **exactly** to the original string.
- `<unk>` encodes as learned token ID 276. It is not a special token and the tokenizer declares no special-token inventory.

## Checkpoint compatibility

The checkpoint embedding table and tied language-model projection are both `[1024, 64]`, matching the BPE-1024 tokenizer. The checkpoint stores `type: byte_bpe`, and loading it through `generate.py` reconstructs this tokenizer from the checkpoint state. The BPE-512 tokenizer is never read in this path.

## Corpus and batching audit

- Corpus: 10,780,437 Unicode characters / 10,797,148 UTF-8 bytes.
- Raw split: 9,702,393 training characters and 1,078,044 validation characters; BPE was trained on the training split only.
- Encoded split: 5,268,624 train tokens and 584,789 validation tokens.
- Train and validation tensors have distinct storage; batch verification confirms `target[:, :-1] == input[:, 1:]`.
- Literal `<unk>` occurs 54,625 times (5,067 per million source characters). It is an artifact of the downloaded WikiText representation, not tokenizer unknown-token handling.
- No replacement characters or CRLF/tab issues were found. The source has 36 internal U+FEFF format controls; they were retained for compatibility with existing experiments. Cleaning them would require a new tokenizer/model experiment.
- WikiText formatting is substantial: `" "` appears 1,827,860 times, `" \n "` 10,822 times, and `" \n \n "` 9,440 times. The BPE vocabulary contains 14 whitespace-only tokens and 5 newline-containing tokens, including ID 295 for `" \n "`.

## Generation audit

`generate.py` loads the checkpoint tokenizer, sets the model to evaluation mode, crops input to the configured 64-token context window, applies temperature and optional top-k before multinomial sampling, and appends each sampled token autoregressively.

For prompt `"The history of artificial intelligence."`, the BPE-1024 model's top next-token probabilities were:

| token | probability |
| --- | ---: |
| space | 0.8599 |
| `" \n "` | 0.0688 |
| `" \n \n "` | 0.0457 |
| `" \n \n \n "` | 0.0035 |

Thus 97.8% of probability mass in the top four choices is formatting whitespace. These are ordinary learned tokens, not special tokens that can be safely filtered without changing generation policy. A natural punctuation prompt is also not formatted like much of the training corpus, which spaces punctuation and contains article headings. This is a distribution/quality limitation, not a confirmed implementation bug.

## Three-model comparison

Fixed-seed generated samples and a byte-normalized held-out evaluation are in `generated_comparison.txt`.

| checkpoint | bits per byte on the same held-out raw-text prefix |
| --- | ---: |
| character quality_v1 | 3.2802 |
| BPE-512 | 2.8750 |
| BPE-1024 | 2.7330 |

Lower bits per byte indicates that BPE-1024 predicts the held-out source bytes more efficiently than the saved character and BPE-512 checkpoints. It does **not** establish fluent prose: the fixed-seed samples remain repetitive and incoherent. Raw token loss/perplexity is intentionally not compared across these tokenizers because their token units differ.

## Confirmed-bug decision

No code was changed: there is no verified tokenizer/checkpoint/generation mismatch to fix. The likely next controlled experiment should define a cleaner WikiText representation (for example, removing source `<unk>` artifacts and normalizing formatting) and then train a **new** tokenizer and model. That would deliberately change the data/tokenizer and is outside this diagnostic audit.
