# quality_v1 evaluation report

This is a small character-level GPT; a lower loss is evidence of improved next-character prediction, not fluency or intelligence.

## Checkpoints

- Baseline preserved: `outputs/baseline_300/checkpoints/latest.pt`
- Best validation checkpoint: `checkpoints/best.pt`
- Final checkpoint: `checkpoints/final.pt`

## Measured losses

| point | train loss | validation loss | validation perplexity |
| --- | ---: | ---: | ---: |
| resumed baseline estimate | 2.6807 | 2.6810 | 14.60 |
| final iteration 2999 | 2.2593 | 2.2910 | 9.88 |

Final train/validation gap: 0.0317. No large train/validation loss gap is visible at the final measured point.

Duration of this runner: 61.0 seconds. The actual temperature comparisons are in `generated_samples.txt`; use the same seed and prompt to compare checkpoints fairly.
