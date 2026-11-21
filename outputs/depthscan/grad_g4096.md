Letter-score gradients on geometry through the depth volume (control grid every 4096 px = 6 heights, 300 steps, injected error max +-10 planes of 9.6 um, RMS 3.8). Truth: height 0, w058 human labels.

| Objective | volume | start | depth error RMS, planes (before -> after) | correction vs injected error (corr) | AUC vs labels | AP | letter score A (optimised) | letter score B (held out) | ink share |
|---|---|---|---|---|---|---|---|---|---|
| letters | real | injected | 3.79 -> 3.35 | +0.95 | 0.810 -> 0.855 | 0.655 -> 0.733 | +0.055 -> +0.060 | +0.052 -> +0.054 | 0.140 -> 0.160 |
| ink | real | injected | 3.79 -> 1.98 | -0.15 | 0.810 -> 0.862 | 0.655 -> 0.748 | +0.055 -> +0.059 | +0.052 -> +0.061 | 0.140 -> 0.180 |
| smooth | real | injected | 3.79 -> 3.79 | +nan | 0.810 -> 0.810 | 0.655 -> 0.655 | +0.055 -> +0.055 | +0.052 -> +0.052 | 0.140 -> 0.140 |
| letters | real | truth | 0.00 -> 3.41 |  | 0.860 -> 0.858 | 0.746 -> 0.740 | +0.063 -> +0.072 | +0.065 -> +0.073 | 0.178 -> 0.172 |
| ink | real | truth | 0.00 -> 2.02 |  | 0.860 -> 0.862 | 0.746 -> 0.748 | +0.063 -> +0.060 | +0.065 -> +0.061 | 0.178 -> 0.180 |
| letters | wrong depth order (null) | injected | 3.79 -> 2.88 | +0.99 | 0.508 -> 0.493 | 0.233 -> 0.223 | -0.006 -> -0.004 | -0.017 -> -0.019 | 0.364 -> 0.359 |
| ink | wrong depth order (null) | injected | 3.79 -> 3.28 | +0.92 | 0.508 -> 0.501 | 0.233 -> 0.228 | -0.006 -> -0.002 | -0.017 -> -0.014 | 0.364 -> 0.366 |
| letters | wrong depth order (null) | truth | 0.00 -> 1.82 |  | 0.480 -> 0.463 | 0.218 -> 0.210 | -0.006 -> +0.004 | -0.034 -> -0.023 | 0.342 -> 0.303 |
