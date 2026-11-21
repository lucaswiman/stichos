Letter-score gradients on geometry through the depth volume (control grid every 1024 px = 30 heights, 300 steps, injected error max +-10 planes of 9.6 um, RMS 4.6). Truth: height 0, w058 human labels.

| Objective | volume | start | depth error RMS, planes (before -> after) | correction vs injected error (corr) | AUC vs labels | AP | letter score A (optimised) | letter score B (held out) | ink share |
|---|---|---|---|---|---|---|---|---|---|
| letters | real | injected | 4.63 -> 4.17 | +0.25 | 0.851 -> 0.859 | 0.725 -> 0.743 | +0.050 -> +0.078 | +0.052 -> +0.073 | 0.123 -> 0.155 |
| ink | real | injected | 4.63 -> 5.04 | +0.50 | 0.851 -> 0.863 | 0.725 -> 0.748 | +0.050 -> +0.065 | +0.052 -> +0.072 | 0.123 -> 0.194 |
| smooth | real | injected | 4.63 -> 4.63 | +nan | 0.851 -> 0.851 | 0.725 -> 0.725 | +0.050 -> +0.050 | +0.052 -> +0.052 | 0.123 -> 0.123 |
| letters | real | truth | 0.00 -> 3.00 |  | 0.860 -> 0.855 | 0.746 -> 0.736 | +0.063 -> +0.085 | +0.065 -> +0.082 | 0.178 -> 0.178 |
| ink | real | truth | 0.00 -> 5.97 |  | 0.860 -> 0.863 | 0.746 -> 0.746 | +0.063 -> +0.058 | +0.065 -> +0.062 | 0.178 -> 0.196 |
| letters | wrong depth order (null) | injected | 4.63 -> 3.96 | +0.67 | 0.478 -> 0.492 | 0.218 -> 0.224 | -0.010 -> +0.012 | -0.028 -> -0.011 | 0.340 -> 0.355 |
| ink | wrong depth order (null) | injected | 4.63 -> 6.56 | +0.39 | 0.478 -> 0.500 | 0.218 -> 0.231 | -0.010 -> -0.016 | -0.028 -> -0.022 | 0.340 -> 0.385 |
| letters | wrong depth order (null) | truth | 0.00 -> 2.13 |  | 0.480 -> 0.462 | 0.218 -> 0.211 | -0.006 -> +0.013 | -0.034 -> -0.009 | 0.342 -> 0.317 |
