## Held-out-panel AUROC, 678 labelled windows
| arm | AUROC |
|---|---|
| R192 | 0.9900 |
| R384 | 0.9870 |
| H384 | 0.9905 |
| H384lo | 0.9925 |
| H384fz | 0.9380 |

## E4, Scroll 1 sweep (24 settings, 48 frames). Gate: concordance >= 0.80 and regret <= 0.01 in >= 4 of 5 knobs
| arm | concordance (pairs) | regret K1 scale | regret K2 depth | regret K4 gain | regret K5 weight noise | regret K6 stride | knobs <= 0.01 | K1 pick | score: s0.84 minus base256 (labels: -0.0189 AP) |
|---|---|---|---|---|---|---|---|---|---|
| R192 | 0.888 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +0.996 |
| R384 | 0.884 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +0.988 |
| H384 | 0.880 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +1.329 |
| H384lo | 0.900 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +1.077 |
| H384fz | 0.819 (249) | 0.1939 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.5 | +0.064 |

## E5, the scale 0.84 question (stride 128, 48 frames). Labels prefer the unscaled gain-0.5 map in 43/48 frames (mean AP 0.8659 vs 0.8453); gain 0.5 beats default in 33/48
| arm | frames preferring unscaled | mean score unscaled / scaled | frames preferring gain 0.5 over default | pick among stride-128 maps | regret of pick |
|---|---|---|---|---|---|
| R192 | 16/48 | 8.83 / 9.48 | 36/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |
| R384 | 18/48 | 8.43 / 8.70 | 37/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |
| H384 | 15/48 | 10.12 / 10.83 | 39/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |
| H384lo | 19/48 | 6.94 / 6.92 | 39/48 | custom:gain=0.5,stride=128 | 0.0000 |
| H384fz | 7/48 | 1.74 / 1.99 | 33/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |

## E6, three other scrolls (23 settings, 48 frames; maps are blobs). Same gate
| arm | concordance (pairs) | regret K1 scale | regret K2 depth | regret K4 gamma | regret K5 weight noise | regret K6 stride | knobs <= 0.01 | 0814 / 0841 / 0009B | frames preferring s0.5 over base (labels: 17/48) | s0.84 over base (labels: 27/48) | mean base score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R192 | 0.774 (217) | 0.0770 | 0.0281 | 0.0126 | 0.0185 | 0.0000 | 1/5 | 0.58 / 0.90 / 0.66 | 47/48 | 39/48 | -4.20 |
| R384 | 0.765 (217) | 0.0770 | 0.0281 | 0.0126 | 0.0185 | 0.0000 | 1/5 | 0.59 / 0.86 / 0.68 | 48/48 | 38/48 | -3.84 |
| H384 | 0.682 (217) | 0.0770 | 0.0281 | 0.0000 | 0.0185 | 0.0000 | 2/5 | 0.56 / 0.75 / 0.60 | 47/48 | 32/48 | -6.09 |
| H384lo | 0.802 (217) | 0.0770 | 0.0000 | 0.0126 | 0.0000 | 0.0000 | 3/5 | 0.65 / 0.89 / 0.68 | 47/48 | 33/48 | -6.30 |
| H384fz | 0.760 (217) | 0.0770 | 0.0000 | 0.0126 | 0.0000 | 0.0000 | 3/5 | 0.64 / 0.80 / 0.64 | 48/48 | 45/48 | +0.57 |
