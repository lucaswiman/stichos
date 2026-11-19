Label-AP change at step 100 on the untouched half (Scroll 1) or the 24 held-out frames (other scrolls): mean (per seed).
| variant | Scroll 1 region 1 | Scroll 1 region 2 | three other scrolls | mean over testbeds |
|---|---|---|---|---|
| real labels on the adapted half (ceiling) | +0.190 (+0.19) | -0.019 (-0.02) | - | +0.085 (2 of 3) |
| pseudo-labels | -0.004 (-0.01, -0.02, -0.03, +0.04) | -0.027 (-0.02, -0.03) | +0.053 (+0.07, +0.03) | +0.007 (3 of 3) |
| Idea 5 + coarse agreement | +0.066 (+0.03, +0.08, +0.03, +0.13) | -0.004 (-0.03, -0.00, +0.01, +0.00) | +0.022 (-0.00, +0.01, +0.04, +0.04) | +0.028 (3 of 3) |
| pseudo-labels + spectral | +0.006 (+0.01, -0.00) | -0.214 (-0.20, -0.23) | -0.080 (-0.01, -0.15) | -0.096 (3 of 3) |
| Idea 5 + coarse agreement + spectral | +0.073 (+0.11, +0.03) | -0.042 (-0.04, -0.05) | +0.030 (+0.02, +0.04) | +0.020 (3 of 3) |
| pseudo-labels + 0.3 x Idea 5 | +0.132 (+0.14, +0.13) | -0.133 (-0.18, -0.08) | -0.170 (-0.14, -0.20) | -0.057 (3 of 3) |
| pseudo-labels + 0.3 x Idea 5 + coarse agreement | +0.008 (+0.00, +0.01) | -0.024 (+0.00, -0.05) | +0.019 (+0.02, +0.02) | +0.001 (3 of 3) |
| spectral + coarse agreement only | +0.014 (+0.01, +0.02) | -0.049 (-0.08, -0.02) | +0.041 (+0.04, +0.05) | +0.002 (3 of 3) |
| pseudo-labels + TV | -0.081 (-0.08, -0.08) | -0.123 (-0.13, -0.11) | - | -0.102 (2 of 3) |
| Idea 5 + coarse agreement + fibre-scale penalty | +0.069 (+0.06, +0.08) | -0.013 (-0.02, -0.01) | - | +0.028 (2 of 3) |
| Idea 5 + cons, rerun (batch 3) | +0.016 (-0.08, +0.12) | -0.024 (-0.02) | - | -0.004 (2 of 3) |
|   same run, moving average of weights | +0.050 (-0.00, +0.10) | - | - | +0.050 (1 of 3) |

Same runs, label-AP change at step 100 on the data the adaptation trained on (no labels were used there either, so this is the use case: adapt on the scroll, read the same scroll).
| variant | Scroll 1 region 1 | Scroll 1 region 2 | three other scrolls |
|---|---|---|---|
| real labels on the adapted half (ceiling) | +0.129 | +0.178 | - |
| pseudo-labels | +0.002 | -0.017 | +0.060 |
| Idea 5 + coarse agreement | +0.019 | +0.005 | +0.023 |
| pseudo-labels + spectral | -0.218 | -0.148 | -0.044 |
| Idea 5 + coarse agreement + spectral | -0.026 | -0.040 | +0.043 |
| pseudo-labels + 0.3 x Idea 5 | +0.030 | -0.121 | -0.172 |
| pseudo-labels + 0.3 x Idea 5 + coarse agreement | -0.018 | -0.020 | +0.029 |
| spectral + coarse agreement only | -0.011 | -0.067 | +0.052 |
| pseudo-labels + TV | -0.102 | -0.139 | - |
| Idea 5 + coarse agreement + fibre-scale penalty | +0.029 | -0.013 | - |
| Idea 5 + cons, rerun (batch 3) | -0.008 | -0.047 | - |
|   same run, moving average of weights | +0.018 | - | - |
