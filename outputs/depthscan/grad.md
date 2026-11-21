Letter-score gradients on geometry through the depth volume (300 steps, injected error max +-10 planes of 9.6 um, RMS 4.1). Truth: height 0, w058 human labels.

| Objective | volume | start | depth error RMS, planes (before -> after) | correction vs injected error (corr) | AUC vs labels | AP | letter score A (optimised) | letter score B (held out) | ink share |
|---|---|---|---|---|---|---|---|---|---|
| letters | real | injected | 4.09 -> 4.55 | +0.02 | 0.817 -> 0.821 | 0.692 -> 0.696 | +0.058 -> +0.145 | +0.057 -> +0.134 | 0.163 -> 0.157 |
| ink | real | injected | 4.09 -> 5.01 | +0.29 | 0.817 -> 0.867 | 0.692 -> 0.752 | +0.058 -> +0.072 | +0.057 -> +0.078 | 0.163 -> 0.228 |
| smooth | real | injected | 4.09 -> 3.68 | +0.51 | 0.817 -> 0.844 | 0.692 -> 0.727 | +0.058 -> +0.061 | +0.057 -> +0.061 | 0.163 -> 0.169 |
| letters | real | truth | 0.00 -> 2.02 |  | 0.860 -> 0.847 | 0.746 -> 0.727 | +0.063 -> +0.150 | +0.065 -> +0.136 | 0.178 -> 0.167 |
| ink | real | truth | 0.00 -> 4.02 |  | 0.860 -> 0.867 | 0.746 -> 0.752 | +0.063 -> +0.068 | +0.065 -> +0.075 | 0.178 -> 0.225 |
| letters | wrong depth order (null) | injected | 4.09 -> 4.66 | -0.08 | 0.469 -> 0.461 | 0.213 -> 0.210 | -0.019 -> +0.103 | -0.035 -> +0.063 | 0.312 -> 0.298 |
| ink | wrong depth order (null) | injected | 4.09 -> 4.46 | +0.54 | 0.469 -> 0.505 | 0.213 -> 0.233 | -0.019 -> -0.000 | -0.035 -> -0.019 | 0.312 -> 0.396 |
| letters | wrong depth order (null) | truth | 0.00 -> 1.78 |  | 0.480 -> 0.482 | 0.218 -> 0.219 | -0.006 -> +0.095 | -0.034 -> +0.059 | 0.342 -> 0.311 |
