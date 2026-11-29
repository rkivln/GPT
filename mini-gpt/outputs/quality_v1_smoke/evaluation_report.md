# quality_v1 evaluation report

This is a small character-level GPT; a lower loss is evidence of improved next-character prediction, not fluency or intelligence.

## Checkpoints

- Baseline preserved: `outputs/baseline_300/checkpoints/latest.pt`
- Best validation checkpoint: `checkpoints/best.pt`
- Final checkpoint: `checkpoints/final.pt`

## Measured losses

| point | train loss | validation loss | validation perplexity |
| --- | ---: | ---: | ---: |
| resumed baseline estimate | 2.5605 | 2.5498 | 12.80 |
| final iteration 300 | 2.4846 | 2.6657 | 14.38 |

Final train/validation gap: 0.1811. No large train/validation loss gap is visible at the final measured point.

Duration of this runner: 0.3 seconds. The actual temperature comparisons are in `generated_samples.txt`; use the same seed and prompt to compare checkpoints fairly.
