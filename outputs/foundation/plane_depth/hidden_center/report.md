# Depth diagnostics

## Does physical spacing matter more on the finest raw scans?

Each cell gives curvature loss / relief loss. Both seeds saw the same separately seeded validation panel, with 96 random oriented views per scroll. Each scroll has equal weight within its pitch group. The physical relief target uses the planes at nominal ±19.2 µm in every arm.

| Updates | Native pitch | Scrolls | Native 3 | Fixed 3 | Token 3 | Token 11 |
|---:|---|---:|---:|---:|---:|---:|
| 9,600 | 2.4 µm | 13 | 0.0350 / 0.0945 | 0.0341 / 0.0346 | 0.0335 / 0.0389 | 0.0329 / 0.0388 |
| 9,600 | 7.91–9.362 µm | 22 | 0.0191 / 0.0241 | 0.0170 / 0.0192 | 0.0169 / 0.0192 | 0.0165 / 0.0188 |
| 19,200 | 2.4 µm | 13 | 0.0312 / 0.0904 | 0.0303 / 0.0305 | 0.0303 / 0.0356 | 0.0300 / 0.0351 |
| 19,200 | 7.91–9.362 µm | 22 | 0.0159 / 0.0207 | 0.0140 / 0.0161 | 0.0142 / 0.0169 | 0.0138 / 0.0164 |

## Hiding the middle plane during pretraining

Exploratory seed 79. The model saw the center plane on half the training patches. On the other half it had to predict its texture using nearby planes alone. Ink scoring used all measured inputs for each model. Donor readouts were refitted independently. Differences are percentage points with paired 95% spatial intervals on the reused specimens.

| Updates | Comparison | Four-measurement matched | Histogram matched | Paris 4 hard |
|---:|---|---:|---:|---:|
| 9,600 | masked token11 minus masked token3 | +0.2 [-6.0, +6.3] | -2.3 [-5.1, +0.4] | -1.2 [-5.1, +2.1] |
| 9,600 | masked token11 minus ordinary token11 | +2.7 [-3.2, +8.4] | -2.2 [-4.5, +0.0] | -1.3 [-7.1, +3.4] |
| 9,600 | masked token3 minus ordinary token3 | +0.2 [-4.8, +5.0] | +0.4 [-1.9, +2.7] | +0.4 [-6.2, +5.5] |
| 19,200 | masked token11 minus masked token3 | -2.5 [-8.0, +2.7] | -0.4 [-2.7, +1.8] | +1.5 [-2.0, +5.3] |
| 19,200 | masked token11 minus ordinary token11 | -2.4 [-8.1, +3.1] | -1.1 [-3.6, +1.3] | +0.4 [-5.0, +5.6] |
| 19,200 | masked token3 minus ordinary token3 | +2.2 [-2.9, +7.4] | +0.7 [-1.7, +2.9] | -3.0 [-9.2, +3.0] |

Held-out smooth L1 loss on patches drawn with the same masking rule, averaged over the last four validation checks at each budget.

| Updates | Curvature, 3 planes | Curvature, 11 planes | Relief, 3 planes | Relief, 11 planes |
|---:|---:|---:|---:|---:|
| 9,600 | 0.0445 | 0.0333 | 0.1229 | 0.0562 |
| 19,200 | 0.0434 | 0.0303 | 0.1205 | 0.0509 |

[Experiment protocol](../protocol.md) · [Scores and uncertainty](results.json)
