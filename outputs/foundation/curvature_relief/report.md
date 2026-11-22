# Curvature and relief on one raw CT encoder

At the primary checkpoint, the joint encoder improved on curvature alone on the four-measurement test and on relief alone on the histogram test. The stronger single objective on each test performed about as well as the joint model. More training reduced both held-out CT losses and left the joint ink scores nearly unchanged. The random frozen encoder was competitive on the four-measurement test. Paris 4 local ink ranking remained near chance.

Two seeds, three pretraining arms and two matched update budgets. Every arm for a seed received identical CT crops and corruptions. One standardized three-plane input and one encoder forward pass feed the active heads on every update. The curvature target uses per-plane intensity ranks. The relief target includes intensity relative to neighboring voxels and depth planes. Losses are scaled by fixed training-only zero-prediction errors. Separate heads make both predictions in the joint arm. [Locked protocol](protocol.md) · [Training](../../../code/foundation/plane_joint.py) · [Frozen readouts](../../../code/foundation/plane_joint_probe.py)

Ink supervision used PHerc0814, PHerc0841 and PHerc1667. PHerc0139 contributed unlabeled pretraining CT. PHerc0009B and PHerc0500P2 were outside both training stages. On the four-measurement test the readout learned from 10,896 within-tile donor pairs matched on absolute CT intensity, local contrast, groove response and through-plane contrast. Regularization was selected independently for each encoder by leave-one-donor-out validation. The histogram test used sitewise logistic regression on 23,445 donor sites and the established 0.1-logit histogram caliper. All encoders stayed frozen. These are reused benchmarks. [Sampling and eligibility](../plane_ssl/report.md)

## 9,600 pretraining updates

Win rates are percentages. Differences are percentage points with 95% paired spatial bootstrap intervals. Tiles have equal weight within segment and segments have equal weight within specimen. Intervals describe the sampled regions, conditional on the two seeds. Random uses the same frozen architecture and readout fitting.

| Test | Pairs | Random | Curvature | Relief | Joint | Joint − curvature | Joint − relief |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0139, material | 690 | 55.6 | 51.3 | 57.1 | 56.9 | +5.6 [+0.1, +11.0] | -0.2 [-4.5, +3.9] |
| PHerc0009B, material | 120 | 60.1 | 50.5 | 56.0 | 54.9 | +4.4 [-2.6, +11.4] | -1.1 [-9.5, +6.9] |
| PHerc0500P2, material | 137 | 52.4 | 43.7 | 47.4 | 49.0 | +5.2 [-2.1, +13.4] | +1.6 [-6.2, +9.6] |
| PHerc0139, histogram | 2,422 | 53.1 | 65.5 | 60.7 | 62.0 | -3.6 [-6.8, -0.3] | +1.3 [-1.0, +3.6] |
| PHerc0009B, histogram | 609 | 55.5 | 63.9 | 64.4 | 66.6 | +2.6 [-1.0, +6.5] | +2.2 [-0.9, +5.6] |
| PHerc0500P2, histogram | 555 | 57.0 | 66.7 | 62.5 | 66.1 | -0.6 [-4.4, +3.2] | +3.6 [-1.0, +8.3] |
| Paris4, hard | 861 | 47.9 | 46.7 | 48.1 | 48.5 | +1.8 [-1.6, +5.3] | +0.4 [-4.1, +5.7] |
| Three-specimen mean, material | — | 56.0 | 48.5 | 53.5 | 53.6 | +5.1 [+1.3, +8.9] | +0.1 [-3.9, +4.2] |
| Three-specimen mean, histogram | — | 55.2 | 65.4 | 62.5 | 64.9 | -0.5 [-2.5, +1.6] | +2.4 [+0.4, +4.4] |

| Annotated site sample | Sites | Ink fraction | Random AP | Curvature AP | Relief AP | Joint AP |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 14,200 | 0.401 | 0.458 | 0.493 | 0.478 | 0.480 |
| PHerc0009B | 2,979 | 0.401 | 0.477 | 0.484 | 0.513 | 0.509 |
| PHerc0500P2 | 2,958 | 0.414 | 0.505 | 0.526 | 0.530 | 0.536 |

AP is average precision over the sampled annotated sites. These samples were enriched for ink and grooved bare papyrus. Whole-scroll deployment precision requires representative sampling.

## 19,200 pretraining updates

Win rates are percentages. Differences are percentage points with 95% paired spatial bootstrap intervals. Tiles have equal weight within segment and segments have equal weight within specimen. Intervals describe the sampled regions, conditional on the two seeds. Random uses the same frozen architecture and readout fitting.

| Test | Pairs | Random | Curvature | Relief | Joint | Joint − curvature | Joint − relief |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0139, material | 690 | 55.6 | 54.4 | 58.8 | 55.7 | +1.3 [-3.4, +5.9] | -3.0 [-8.7, +3.1] |
| PHerc0009B, material | 120 | 60.1 | 51.9 | 61.4 | 55.3 | +3.4 [-6.8, +13.9] | -6.0 [-14.7, +2.7] |
| PHerc0500P2, material | 137 | 52.4 | 44.6 | 51.7 | 48.5 | +3.8 [-3.6, +11.9] | -3.2 [-11.3, +4.5] |
| PHerc0139, histogram | 2,422 | 53.1 | 65.1 | 61.2 | 62.9 | -2.2 [-5.5, +0.8] | +1.7 [-0.6, +4.1] |
| PHerc0009B, histogram | 609 | 55.5 | 65.2 | 63.6 | 65.2 | +0.1 [-3.4, +3.4] | +1.6 [-1.9, +5.6] |
| PHerc0500P2, histogram | 555 | 57.0 | 66.8 | 66.4 | 66.7 | -0.1 [-4.0, +4.0] | +0.2 [-3.9, +4.3] |
| Paris4, hard | 861 | 47.9 | 46.6 | 49.7 | 47.4 | +0.8 [-3.1, +5.4] | -2.3 [-7.2, +4.5] |
| Three-specimen mean, material | — | 56.0 | 50.3 | 57.3 | 53.2 | +2.9 [-1.7, +7.4] | -4.1 [-8.4, +0.4] |
| Three-specimen mean, histogram | — | 55.2 | 65.7 | 63.7 | 64.9 | -0.7 [-2.8, +1.3] | +1.2 [-0.8, +3.3] |

| Annotated site sample | Sites | Ink fraction | Random AP | Curvature AP | Relief AP | Joint AP |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 14,200 | 0.401 | 0.458 | 0.486 | 0.477 | 0.485 |
| PHerc0009B | 2,979 | 0.401 | 0.477 | 0.481 | 0.508 | 0.508 |
| PHerc0500P2 | 2,958 | 0.414 | 0.505 | 0.536 | 0.535 | 0.535 |

AP is average precision over the sampled annotated sites. These samples were enriched for ink and grooved bare papyrus. Whole-scroll deployment precision requires representative sampling.

## Held-out CT loss

Raw smooth L1 losses averaged over both seeds and the last four validation checks at each budget. Each head predicts eight fields. CT loss measures recovery of a pretraining target. The comparisons above measure ink transfer.

| Updates | Curvature alone | Curvature in joint model | Relief alone | Relief in joint model |
|---:|---:|---:|---:|---:|
| 9,600 | 0.0157 | 0.0173 | 0.0180 | 0.0210 |
| 19,200 | 0.0130 | 0.0144 | 0.0156 | 0.0178 |

![Paired spatial comparisons at the primary checkpoint](paired_differences.png)

Each seed used its own GPU. All three arms used the same optimizer, batch size and initialization within a seed. The 35 input files on the two machines matched by SHA-256. Single-objective controls were retrained with the common input pipeline, so historical curvature-only scores with rank-transformed inputs are a different comparison. [Corpus hashes](corpus.sha256) · [Seed 31 curves](seed_31/curve.json) · [Seed 79 curves](seed_79/curve.json) · [Per-seed scores and paired comparisons](results.json)
