# quality_v1 evaluation report

This is a small character-level GPT; a lower loss is evidence of improved next-character prediction, not fluency or intelligence.

## Checkpoints

- Baseline preserved: `outputs/baseline_300/checkpoints/latest.pt`
- Best validation checkpoint: `checkpoints/best.pt`
- Final checkpoint: `checkpoints/final.pt`

## Measured losses

| point | train loss | validation loss | validation perplexity |
| --- | ---: | ---: | ---: |
| resumed baseline estimate | 2.5964 | 2.7203 | 15.18 |
| final iteration 309 | 2.6708 | 2.7070 | 14.98 |

Final train/validation gap: 0.0361. No large train/validation loss gap is visible at the final measured point.

Duration of this runner: 0.5 seconds. The actual temperature comparisons are in `generated_samples.txt`; use the same seed and prompt to compare checkpoints fairly.
