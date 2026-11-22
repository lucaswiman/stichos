# Physical through-plane depth for frozen CT ink readouts

Matching the physical spacing reduced raw CT reconstruction error. Increasing the input from three to eleven depth tokens produced little change in ink ranking across two seeds and both training budgets. The eleven-plane encoder learned ink-associated signal on histogram-matched pairs. Its advantage over an untrained encoder disappeared when the pairs were matched on four material measurements.

[Effect sizes by specimen](depth_effect.png) · [Resolution and center-masking experiments](hidden_center/report.md)

At 9,600 updates, Token 11 won 52.9% of the material-matched comparisons across three specimens, compared with 53.3% for Token 3. On the histogram-matched pairs the corresponding rates were 65.9% and 66.1%. Token 11 won 49.3% on Paris 4.

Native 3 used pitch-relative axial offsets during pretraining. Fixed 3 used the common physical depths −19.2, 0 and +19.2 µm with the same channel encoder. Token 3 used those depths with explicit depth tokens. Token 11 used eleven depth tokens spanning −48 to +48 µm. The three thin arms used the same three physical planes at inference. Token 11 on 3 refit the readout with only the physical thin planes and the frozen Token 11 weights. Token 11 clipped depth kept the five central planes and repeated the outermost retained plane in the remaining slots on each side. Both probes refit the donor readout after perturbing the input of the same frozen encoder.

All depth arms used matched curvature and relief targets. Frozen readouts used 144 features pooled at three scales and averaged over four rotations. Sites were eligible when each of the eleven planes had at least 95% nonzero CT support. All original sites and matched pairs passed this check, including 23,445 donor sites, 10,896 donor material pairs and 861 Paris 4 pairs. The archived encoder used its historical three-plane input on the eligible sites. That comparison also includes the historical training protocol and float16 archival rounding.

Ink supervision used PHerc0814, PHerc0841 and PHerc1667. Material pairs compare annotated ink with bare papyrus matched on CT intensity, local contrast, groove response and through-plane contrast. The material readout selected regularization by leave-one-donor-out validation. Histogram pairs retain the established 0.1-logit caliper and use sitewise logistic readout scores. Paris 4 pairs compare nearby annotated ink with grooved bare papyrus. Pair-rate weights are equal for tiles within segments and for segments within each specimen. Macros weight the three PHerc specimens equally. Paired spatial bootstrap intervals resample segments and tiles and are conditional on specimens and the two training seeds. AP is average precision over the enriched annotated sites.

The source layers were rounded to the nearest native depth. The maximum deviation from the requested depths was 0.745 µm. The center-three reconstructed inputs agreed with the historical normalized cache to 0.00195 maximum absolute difference.

[Protocol](protocol.md) · [Frozen evaluation](../../../code/foundation/plane_depth_probe.py) · [Per-seed scores and all paired intervals](results.json) · [Historical benchmark](../curvature_relief/report.md)

## 9,600 pretraining updates

Held-out CT smooth L1 loss averaged over both seeds and the four validation checks ending at this budget.

| Encoder | Curvature loss | Relief loss |
| --- | ---: | ---: |
| Native 3 | 0.0248 | 0.0532 |
| Fixed 3 | 0.0238 | 0.0250 |
| Token 3 | 0.0235 | 0.0266 |
| Token 11 | 0.0230 | 0.0265 |

| Test | Pairs | Native 3 | Fixed 3 | Token 3 | Token 11 | Archived joint | Random channels | Random token 3 | Random token 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0139, material | 690 | 55.8% | 56.0% | 55.3% | 53.9% | 56.9% | 56.4% | 54.8% | 53.3% |
| PHerc0009B, material | 120 | 53.9% | 54.8% | 53.8% | 55.6% | 54.9% | 60.0% | 51.5% | 61.1% |
| PHerc0500P2, material | 137 | 49.1% | 48.4% | 50.8% | 49.1% | 49.0% | 53.1% | 53.4% | 49.3% |
| PHerc0139, histogram | 2,422 | 61.1% | 63.5% | 63.2% | 62.3% | 62.0% | 53.1% | 59.6% | 59.0% |
| PHerc0009B, histogram | 609 | 67.1% | 68.0% | 68.6% | 68.6% | 66.6% | 55.5% | 57.8% | 59.8% |
| PHerc0500P2, histogram | 555 | 65.8% | 65.7% | 66.5% | 66.7% | 66.1% | 56.7% | 63.4% | 63.5% |
| Paris 4 | 861 | 46.2% | 51.3% | 49.8% | 49.3% | 48.5% | 47.9% | 45.1% | 45.7% |
| Macro, material | — | 53.0% | 53.1% | 53.3% | 52.9% | 53.6% | 56.5% | 53.3% | 54.6% |
| Macro, histogram | — | 64.7% | 65.7% | 66.1% | 65.9% | 64.9% | 55.1% | 60.2% | 60.8% |

Differences are percentage points with 95% paired spatial intervals.

| Contrast | Material macro | Histogram macro | Paris 4 |
| --- | ---: | ---: | ---: |
| Fixed 3 − Native 3 | +0.1 [-3.8, +3.9] | +1.1 [-0.8, +2.8] | +5.1 [+1.8, +8.8] |
| Token 3 − Fixed 3 | +0.2 [-2.9, +3.6] | +0.3 [-1.6, +2.4] | -1.5 [-5.6, +2.1] |
| Token 11 − Token 3 | -0.5 [-4.1, +3.0] | -0.2 [-1.6, +1.3] | -0.5 [-5.1, +3.1] |
| Fixed 3 − Random channels | -3.4 [-9.4, +2.1] | +10.6 [+7.3, +14.0] | +3.4 [-1.9, +8.2] |
| Native 3 − Random channels | -3.6 [-8.6, +1.7] | +9.6 [+6.9, +12.3] | -1.7 [-6.7, +2.9] |
| Token 3 − Random token 3 | +0.1 [-5.2, +5.4] | +5.8 [+3.5, +8.1] | +4.7 [-0.4, +11.2] |
| Token 11 − Random token 11 | -1.7 [-7.4, +3.9] | +5.1 [+2.7, +7.7] | +3.6 [+0.3, +7.3] |
| Token 11 − Archived joint | -0.7 [-5.2, +3.6] | +1.0 [-0.6, +2.6] | +0.9 [-3.2, +4.7] |
| Archived joint − Native 3 | +0.7 [-3.9, +5.1] | +0.2 [-1.4, +1.8] | +2.3 [-0.8, +5.8] |
| Native 3 − Chance | +3.0 [-1.7, +7.6] | +14.7 [+11.6, +17.6] | -3.8 [-9.1, +3.0] |
| Fixed 3 − Chance | +3.1 [-2.0, +8.0] | +15.7 [+12.6, +18.8] | +1.3 [-5.8, +9.7] |
| Token 3 − Chance | +3.3 [-1.7, +8.4] | +16.1 [+13.0, +19.1] | -0.2 [-5.2, +5.6] |
| Token 11 − Chance | +2.9 [-2.4, +8.2] | +15.9 [+13.1, +18.7] | -0.7 [-7.9, +7.1] |

| Annotated sites | Sites | Ink fraction | Native 3 AP | Fixed 3 AP | Token 3 AP | Token 11 AP | Archived joint AP | Random channels AP | Random token 3 AP | Random token 11 AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0139 | 14,200 | 0.401 | 0.482 | 0.483 | 0.480 | 0.479 | 0.480 | 0.458 | 0.482 | 0.483 |
| PHerc0009B | 2,979 | 0.401 | 0.500 | 0.515 | 0.523 | 0.520 | 0.509 | 0.477 | 0.476 | 0.477 |
| PHerc0500P2 | 2,958 | 0.414 | 0.529 | 0.540 | 0.536 | 0.527 | 0.536 | 0.505 | 0.522 | 0.514 |

## 19,200 pretraining updates

Held-out CT smooth L1 loss averaged over both seeds and the four validation checks ending at this budget.

| Encoder | Curvature loss | Relief loss |
| --- | ---: | ---: |
| Native 3 | 0.0217 | 0.0486 |
| Fixed 3 | 0.0203 | 0.0214 |
| Token 3 | 0.0204 | 0.0235 |
| Token 11 | 0.0199 | 0.0232 |

| Test | Pairs | Native 3 | Fixed 3 | Token 3 | Token 11 | Archived joint | Random channels | Random token 3 | Random token 11 | Token 11 on 3 | Token 11 clipped depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0139, material | 690 | 53.4% | 57.3% | 55.2% | 53.7% | 55.7% | 56.4% | 54.8% | 53.3% | 53.5% | 53.0% |
| PHerc0009B, material | 120 | 53.9% | 56.5% | 57.6% | 57.5% | 55.3% | 60.0% | 51.5% | 61.1% | 61.2% | 54.1% |
| PHerc0500P2, material | 137 | 47.0% | 47.5% | 46.1% | 49.6% | 48.5% | 53.1% | 53.4% | 49.3% | 47.1% | 46.5% |
| PHerc0139, histogram | 2,422 | 63.2% | 62.8% | 62.3% | 63.0% | 62.9% | 53.1% | 59.6% | 59.0% | 63.2% | 63.5% |
| PHerc0009B, histogram | 609 | 65.4% | 67.2% | 67.6% | 66.7% | 65.2% | 55.5% | 57.8% | 59.8% | 66.8% | 66.3% |
| PHerc0500P2, histogram | 555 | 64.6% | 66.1% | 66.2% | 68.4% | 66.7% | 56.7% | 63.4% | 63.5% | 66.3% | 68.0% |
| Paris 4 | 861 | 48.5% | 48.9% | 49.5% | 48.4% | 47.4% | 47.9% | 45.1% | 45.7% | 48.9% | 48.7% |
| Macro, material | — | 51.4% | 53.8% | 53.0% | 53.6% | 53.2% | 56.5% | 53.3% | 54.6% | 53.9% | 51.2% |
| Macro, histogram | — | 64.4% | 65.4% | 65.4% | 66.0% | 64.9% | 55.1% | 60.2% | 60.8% | 65.4% | 65.9% |

Differences are percentage points with 95% paired spatial intervals.

| Contrast | Material macro | Histogram macro | Paris 4 |
| --- | ---: | ---: | ---: |
| Fixed 3 − Native 3 | +2.3 [-1.2, +5.8] | +0.9 [-0.9, +2.7] | +0.4 [-1.9, +2.4] |
| Token 3 − Fixed 3 | -0.8 [-3.9, +2.2] | +0.0 [-1.6, +1.6] | +0.6 [-2.9, +4.7] |
| Token 11 − Token 3 | +0.6 [-3.1, +4.2] | +0.6 [-0.8, +2.1] | -1.1 [-3.9, +2.0] |
| Token 11 − Token 11 on 3 | -0.4 [-3.2, +2.5] | +0.6 [-0.5, +1.8] | -0.5 [-5.0, +3.8] |
| Token 11 − Token 11 clipped depth | +2.4 [-0.9, +5.9] | +0.1 [-0.5, +0.8] | -0.3 [-1.5, +0.7] |
| Token 11 clipped depth − Token 11 on 3 | -2.7 [-6.8, +1.2] | +0.5 [-0.7, +1.7] | -0.1 [-3.9, +3.3] |
| Token 11 on 3 − Token 3 | +1.0 [-2.6, +4.6] | +0.0 [-1.4, +1.5] | -0.7 [-3.2, +2.2] |
| Fixed 3 − Random channels | -2.7 [-8.3, +2.6] | +10.3 [+7.4, +13.1] | +1.0 [-2.9, +5.0] |
| Native 3 − Random channels | -5.1 [-10.4, +0.2] | +9.3 [+6.5, +12.2] | +0.7 [-4.2, +5.6] |
| Token 3 − Random token 3 | -0.3 [-5.4, +4.8] | +5.1 [+2.9, +7.4] | +4.4 [+0.6, +9.4] |
| Token 11 − Random token 11 | -1.0 [-6.2, +4.1] | +5.3 [+2.9, +7.8] | +2.7 [-1.0, +6.6] |
| Token 11 on 3 − Random token 3 | +0.7 [-5.2, +6.3] | +5.2 [+2.8, +7.6] | +3.8 [-1.1, +10.5] |
| Token 11 − Archived joint | +0.4 [-3.6, +4.3] | +1.1 [-0.7, +2.9] | +1.0 [-2.6, +4.2] |
| Archived joint − Native 3 | +1.7 [-2.0, +5.4] | +0.5 [-1.3, +2.3] | -1.2 [-3.4, +1.2] |
| Native 3 − Chance | +1.4 [-3.5, +6.4] | +14.4 [+11.4, +17.3] | -1.5 [-7.8, +6.0] |
| Fixed 3 − Chance | +3.8 [-1.4, +8.9] | +15.4 [+12.4, +18.3] | -1.1 [-7.6, +6.8] |
| Token 3 − Chance | +3.0 [-2.2, +7.9] | +15.4 [+12.5, +18.2] | -0.5 [-6.1, +5.6] |
| Token 11 − Chance | +3.6 [-1.6, +8.6] | +16.0 [+13.2, +18.8] | -1.6 [-8.6, +6.6] |
| Token 11 on 3 − Chance | +3.9 [-1.6, +9.4] | +15.4 [+12.6, +18.2] | -1.1 [-5.8, +4.4] |

| Annotated sites | Sites | Ink fraction | Native 3 AP | Fixed 3 AP | Token 3 AP | Token 11 AP | Archived joint AP | Random channels AP | Random token 3 AP | Random token 11 AP | Token 11 on 3 AP | Token 11 clipped depth AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0139 | 14,200 | 0.401 | 0.489 | 0.484 | 0.478 | 0.480 | 0.485 | 0.458 | 0.482 | 0.483 | 0.480 | 0.481 |
| PHerc0009B | 2,979 | 0.401 | 0.506 | 0.514 | 0.524 | 0.516 | 0.508 | 0.477 | 0.476 | 0.477 | 0.511 | 0.513 |
| PHerc0500P2 | 2,958 | 0.414 | 0.526 | 0.543 | 0.542 | 0.535 | 0.535 | 0.505 | 0.522 | 0.514 | 0.536 | 0.536 |

