
**region 1: 180 checkpoints of 45 runs** (truth change from -0.42 to +0.17; 34 collapsed, 74 improved by more than 0.02)
| scorer | Spearman, all checkpoints | Spearman, not collapsed | mean truth change at the picked step (always step 100: -0.044; best possible: +0.042) | runs where the pick loses > 0.01 | runs where the pick gains > 0.01 |
|---|---|---|---|---|---|
| current scorer (R192) | +0.683 | +0.787 | +0.002 | 8 / 45 | 28 / 45 |
| Idea 5 (letter backbone) | +0.838 | +0.804 | +0.027 | 1 / 45 | 23 / 45 |
| Idea 5 + stroke-band share | +0.757 | +0.720 | +0.020 | 1 / 45 | 13 / 45 |
| Idea 5 control, ImageNet backbone | +0.861 | +0.832 | +0.034 | 4 / 45 | 28 / 45 |
| Idea 5 control, untrained backbone | +0.532 | +0.448 | -0.003 | 12 / 45 | 24 / 45 |
| stroke-band share alone | +0.230 | +0.155 | -0.016 | 5 / 45 | 4 / 45 |

**region 2: 120 checkpoints of 30 runs** (truth change from -0.32 to +0.13; 39 collapsed, 5 improved by more than 0.02)
| scorer | Spearman, all checkpoints | Spearman, not collapsed | mean truth change at the picked step (always step 100: -0.090; best possible: +0.008) | runs where the pick loses > 0.01 | runs where the pick gains > 0.01 |
|---|---|---|---|---|---|
| current scorer (R192) | +0.083 | +0.663 | -0.049 | 9 / 30 | 3 / 30 |
| Idea 5 (letter backbone) | +0.051 | +0.389 | -0.068 | 18 / 30 | 3 / 30 |
| Idea 5 + stroke-band share | -0.323 | +0.014 | -0.067 | 13 / 30 | 0 / 30 |
| Idea 5 control, ImageNet backbone | +0.030 | +0.421 | -0.048 | 13 / 30 | 3 / 30 |
| Idea 5 control, untrained backbone | -0.522 | -0.292 | -0.094 | 25 / 30 | 1 / 30 |
| stroke-band share alone | -0.483 | -0.364 | -0.058 | 11 / 30 | 0 / 30 |
