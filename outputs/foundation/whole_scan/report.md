# Whole-scan random-angle pretraining

Every model in this table receives the same 12 randomly oriented native CT views at each labeled location. The control called surface-oriented was pretrained on surface-oriented patches. Its ink readout receives the same arbitrary angles as all other models here. The readout was fitted on 11,113 sites from three physical donors. Paris 4 contributes 9,760 labeled sites in 71 blocks with 2,044 marked positives. Seven blocks contain both labels.

| Encoder | Updates | Paris 4 AP | Paris 4 within-block AUROC | Donor leave-one-scroll-out within-block AUROC |
|---|---:|---:|---:|---:|
| Local voxel mean | — | 0.238 | 0.486 | 0.458 |
| Surface-oriented pretraining | 19,200 | 0.225 | 0.442 | 0.491 |
| Random small | — | 0.234 | 0.425 | 0.526 |
| Random large | — | 0.235 | 0.452 | 0.532 |
| Whole grid, small | 9,600 | 0.259 | 0.509 | 0.528 |
| Whole grid, small | 19,200 | 0.254 | 0.466 | 0.510 |
| Whole grid, large | 9,600 | 0.240 | 0.581 | 0.491 |
| Whole grid, large | 19,200 | 0.238 | 0.572 | 0.487 |
| Exactly-zero patches excluded, small | 9,600 | 0.262 | 0.525 | 0.515 |
| Exactly-zero patches excluded, small | 19,200 | 0.240 | 0.541 | 0.494 |
| Exactly-zero patches excluded, large | 9,600 | 0.246 | 0.535 | 0.543 |
| Exactly-zero patches excluded, large | 19,200 | 0.211 | 0.542 | 0.524 |

The donor metric averages AUROC across mixed blocks within each held-out donor and then across the three donors. The Paris 4 AP intervals below resample whole blocks within each of the three annotated cohorts, conditional on this scroll and one training seed.

- nonzero small minus local mean. AP difference +0.003 with 95% interval [-0.063, +0.062].
- nonzero small minus small. AP difference -0.014 with 95% interval [-0.061, +0.030].
- nonzero small minus oriented. AP difference +0.015 with 95% interval [-0.044, +0.066].
- nonzero small minus random small. AP difference +0.006 with 95% interval [-0.072, +0.069].
- nonzero large minus local mean. AP difference -0.027 with 95% interval [-0.098, +0.032].
- nonzero large minus large. AP difference -0.028 with 95% interval [-0.066, +0.005].
- nonzero large minus oriented. AP difference -0.015 with 95% interval [-0.060, +0.016].
- nonzero large minus random large. AP difference -0.024 with 95% interval [-0.091, +0.023].

[Experiment protocol](protocol.md) · [Scores, uncertainty and sampling audit](results.json)
