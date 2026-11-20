### PHerc. 1447 w058 + w060

| Map | kind | letter score (no labels) | AUC | AP |
|---|---|---|---|---|
| argus256tta | models | +0.0037 | 0.831 | 0.700 |
| argus256 | models | -0.0010 | 0.825 | 0.698 |
| v8in | models | +0.0168 | 0.833 | 0.678 |
| argus | models | -0.0122 | 0.810 | 0.670 |
| lr4null0_050 | adapted | +0.0038 | 0.808 | 0.654 |
| lr4extend0_050 | adapted | +0.0015 | 0.805 | 0.650 |
| lr4reinforce0_050 | adapted | -0.0003 | 0.798 | 0.645 |
| ymnloo | models | +0.0116 | 0.808 | 0.634 |
| lr4reinforce0_100 | adapted | +0.0088 | 0.779 | 0.615 |
| lr4null0_100 | adapted | +0.0221 | 0.790 | 0.614 |
| lr4extend0_100 | adapted | +0.0138 | 0.789 | 0.613 |
| lr4extend0_150 | adapted | +0.0183 | 0.779 | 0.594 |
| lr4null0_150 | adapted | +0.0355 | 0.776 | 0.590 |
| lr4reinforce0_150 | adapted | +0.0182 | 0.778 | 0.587 |
| tequila | models | +0.0048 | 0.707 | 0.521 |
| ink9um | models | -0.0024 | 0.676 | 0.481 |
| extend1_050 | adapted | +0.0747 | 0.730 | 0.469 |
| null0_050 | adapted | +0.0248 | 0.660 | 0.440 |
| reinforce1_150 | adapted | +0.0361 | 0.635 | 0.399 |
| argus_rev | controls | -0.0257 | 0.480 | 0.233 |

| Maps compared | n | Spearman, letter score vs AP | pairs (AP apart >= 0.01) | pairs where the higher letter score is the higher AP |
|---|---|---|---|---|
| models | 7 | +0.11 | 19 | 53% |
| + adapted | 19 | -0.62 | 160 | 24% |
| + controls | 20 | -0.39 | 179 | 32% |

### PHerc0841 w00

| Map | kind | letter score (no labels) | AUC | AP |
|---|---|---|---|---|
| argus256tta | models | +0.0507 | 0.923 | 0.807 |
| argus256 | models | +0.0608 | 0.918 | 0.802 |
| argus | models | +0.0341 | 0.894 | 0.756 |
| ink9um | models | +0.0089 | 0.758 | 0.570 |
| tequila | models | -0.0104 | 0.717 | 0.509 |
| argus_rev | controls | -0.0194 | 0.518 | 0.237 |

| Maps compared | n | Spearman, letter score vs AP | pairs (AP apart >= 0.01) | pairs where the higher letter score is the higher AP |
|---|---|---|---|---|
| models | 5 | +0.90 | 9 | 100% |
| + adapted | 5 | +0.90 | 9 | 100% |
| + controls | 6 | +0.94 | 14 | 100% |

