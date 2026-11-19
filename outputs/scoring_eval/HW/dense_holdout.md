
**region 1: 196 checkpoints of 49 runs** (truth change from -0.42 to +0.17; 34 collapsed, 87 improved by more than 0.02)
| scorer | Spearman, all checkpoints | Spearman, not collapsed | mean truth change at the picked step (always step 100: -0.034; best possible: +0.046) | runs where the pick loses > 0.01 | runs where the pick gains > 0.01 |
|---|---|---|---|---|---|
| current scorer (R192) | +0.711 | +0.799 | +0.008 | 8 / 49 | 32 / 49 |
| Idea 5 (letter backbone) | +0.839 | +0.797 | +0.031 | 1 / 49 | 27 / 49 |
| Idea 5 + stroke-band share | +0.767 | +0.724 | +0.025 | 1 / 49 | 17 / 49 |
| Idea 5 control, ImageNet backbone | +0.875 | +0.847 | +0.038 | 4 / 49 | 32 / 49 |
| Idea 5 control, untrained backbone | +0.502 | +0.409 | +0.002 | 12 / 49 | 27 / 49 |
| stroke-band share alone | +0.177 | +0.085 | -0.014 | 5 / 49 | 4 / 49 |
| idea7_weave | +0.882 | +0.855 | +0.040 | 0 / 49 | 29 / 49 |

**region 2: 160 checkpoints of 40 runs** (truth change from -0.32 to +0.13; 48 collapsed, 6 improved by more than 0.02)
| scorer | Spearman, all checkpoints | Spearman, not collapsed | mean truth change at the picked step (always step 100: -0.080; best possible: +0.008) | runs where the pick loses > 0.01 | runs where the pick gains > 0.01 |
|---|---|---|---|---|---|
| current scorer (R192) | +0.251 | +0.730 | -0.048 | 12 / 40 | 6 / 40 |
| Idea 5 (letter backbone) | +0.163 | +0.444 | -0.061 | 21 / 40 | 6 / 40 |
| Idea 5 + stroke-band share | -0.184 | +0.151 | -0.059 | 16 / 40 | 0 / 40 |
| Idea 5 control, ImageNet backbone | +0.176 | +0.488 | -0.048 | 16 / 40 | 6 / 40 |
| Idea 5 control, untrained backbone | -0.467 | -0.271 | -0.082 | 30 / 40 | 3 / 40 |
| stroke-band share alone | -0.378 | -0.251 | -0.051 | 13 / 40 | 0 / 40 |
| idea7_weave | +0.177 | +0.411 | -0.049 | 19 / 40 | 6 / 40 |
