# Cleaned BPE-1024 evaluation report

Both models use a fresh BPE-1024 tokenizer and the same 2-layer, 4-head, 64-dimensional, 64-token-context Transformer configuration. The original BPE checkpoint was not modified.

| metric | original BPE-1024 | cleaned BPE-1024 |
| --- | ---: | ---: |
| best token validation loss (each model's own held-out split) | 3.5195 | 3.7305 |
| bits per byte on the same cleaned held-out text | 3.0596 | 2.8702 |
| whitespace-token probability after `The history of artificial intelligence.` | 97.7884% | 98.1820% |
| learned BPE tokens containing a newline | 4 | 0 |
| adjacent repeated-word rate in fixed-seed prompt sample | 7.69% | 13.95% |

The byte-normalized measure is suitable for comparing different BPE vocabularies/token boundaries. The two token-level validation losses are reported for monitoring but are not treated as directly comparable. The clean model still strongly predicts an ordinary space after a period, which is expected prose behavior; unlike the original model, it has no learned newline merge tokens. See `generated_comparison.txt` for identical-prompt, fixed-seed samples. The comparison does not suppress whitespace tokens.
