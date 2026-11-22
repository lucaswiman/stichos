
**region 1: 248 checkpoints of 62 runs** (truth change from -0.42 to +0.18; 35 collapsed, 136 improved by more than 0.02)
| scorer | Spearman, all checkpoints | Spearman, not collapsed | mean truth change at the picked step (always step 100: -0.005; best possible: +0.059) | runs where the pick loses > 0.01 | runs where the pick gains > 0.01 |
|---|---|---|---|---|---|
| current scorer (R192) | +0.778 | +0.839 | +0.029 | 8 / 62 | 45 / 62 |
| Idea 5 (letter backbone) | +0.766 | +0.688 | +0.043 | 1 / 62 | 38 / 62 |
| Idea 5 + stroke-band share | +0.626 | +0.535 | +0.022 | 1 / 62 | 19 / 62 |
| Idea 5 control, ImageNet backbone | +0.889 | +0.859 | +0.053 | 4 / 62 | 45 / 62 |
| Idea 5 control, untrained backbone | +0.485 | +0.404 | +0.023 | 12 / 62 | 40 / 62 |
| stroke-band share alone | +0.048 | -0.051 | -0.010 | 5 / 62 | 5 / 62 |
| idea7_weave | +0.894 | +0.865 | +0.054 | 0 / 62 | 42 / 62 |
| idea7_maze_r1 | +0.889 | +0.842 | +0.049 | 0 / 62 | 39 / 62 |
| idea7_maze_r2 | +0.902 | +0.861 | +0.051 | 0 / 62 | 42 / 62 |

**region 2: 212 checkpoints of 53 runs** (truth change from -0.35 to +0.13; 67 collapsed, 9 improved by more than 0.02)
| scorer | Spearman, all checkpoints | Spearman, not collapsed | mean truth change at the picked step (always step 100: -0.091; best possible: +0.008) | runs where the pick loses > 0.01 | runs where the pick gains > 0.01 |
|---|---|---|---|---|---|
| current scorer (R192) | +0.261 | +0.590 | -0.042 | 17 / 53 | 8 / 53 |
| Idea 5 (letter backbone) | +0.166 | +0.375 | -0.061 | 28 / 53 | 8 / 53 |
| Idea 5 + stroke-band share | -0.115 | +0.096 | -0.054 | 21 / 53 | 0 / 53 |
| Idea 5 control, ImageNet backbone | +0.121 | +0.368 | -0.057 | 25 / 53 | 8 / 53 |
| Idea 5 control, untrained backbone | -0.321 | -0.266 | -0.077 | 40 / 53 | 3 / 53 |
| stroke-band share alone | -0.277 | -0.248 | -0.045 | 16 / 53 | 0 / 53 |
| idea7_weave | +0.115 | +0.289 | -0.062 | 30 / 53 | 7 / 53 |
| idea7_maze_r1 | +0.314 | +0.409 | -0.051 | 28 / 53 | 8 / 53 |
| idea7_maze_r2 | +0.468 | +0.490 | -0.019 | 19 / 53 | 8 / 53 |
