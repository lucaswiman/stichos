# Idea 4: handwriting "cleaner" prior (U-Net on the letter-classifier ResNet-18)

## Training
ResNet-18 encoder from C_realbg (conv1..layer4 + skips), 5-stage decoder, 1-ch sigmoid output. BCE + soft Dice, L~U(0,2), rot 180, mirror, 10% pure-background inputs (pool crops / smooth noise) with zero target.
AdamW (enc 1e-4, dec 3e-4), one-cycle, bf16 autocast. **2500 steps, batch 48** (not 6000: the shared GPU ran ~1.2 s/step), 3030 s. Loss 1.43 -> 0.667 (BCE+Dice, last 100 steps). Code: code/scoring_eval/hw/idea4/{cleaner,evalall}.py, weights cleaner_a.pt.

## Validation (held-out manuscripts, 384 frames per level)
| L | Dice f(S) | Dice S | gain |
|---|---|---|---|
| 0 | 0.800 | 0.758 | +0.043 |
| 0.4 | 0.757 | 0.675 | +0.081 |
| 0.8 | 0.629 | 0.478 | +0.151 |
| 1.2 | 0.558 | 0.466 | +0.092 |
| 1.6 | 0.554 | 0.503 | +0.051 |
| 2.0 | 0.553 | 0.517 | +0.036 |
Gate G0 passed (f(S) > S at every L). Sheet: val_sheet.png.

## Variants (8-view average) vs reference R192
See eval_a.log / bench_results.json (rows idea4_D1..D6). Window AUROC (reference: mean(S) = 0.897):
D1 0.557, D2 0.544, D3 0.376, D4 0.683, D5 0.040, D6 0.537.

| scorer | S1 map / frame | E4 map, knobs | E5 unscaled | E6 map / frame, knobs | L3 map / frame | half-scale |
|---|---|---|---|---|---|---|
| R192 | 0.927 / 0.869 | 0.888, 4/5 | 16 | 0.779 / 0.626, 1/5 | 0.909 / 0.828 | 47 |
| D1 | 0.139 / 0.260 | 0.205, 1/5 | 36 | 0.700 / 0.550, 4/5 | 0.795 / 0.740 | 11 |
| D2 | 0.176 / 0.225 | 0.261, 1/5 | 35 | 0.604 / 0.522, 3/5 | 0.636 / 0.579 | 9 |
| D3 | 0.816 / 0.742 | 0.739, 3/5 | 13 | 0.525 / 0.515, 1/5 | 0.568 / 0.574 | 43 |
| D4 | 0.181 / 0.250 | 0.257, 1/5 | 34 | 0.493 / 0.472, 3/5 | 0.386 / 0.365 | 7 |
| D5 | 0.602 / 0.584 | 0.506, 2/5 | 14 | 0.553 / 0.546, 2/5 | 0.659 / 0.619 | 41 |
| D6 | 0.146 / 0.223 | 0.217, 1/5 | 36 | 0.590 / 0.528, 3/5 | 0.727 / 0.630 | 10 |

## Reading
Negative result. No variant beats R192 on any column except D1's E6 knob count (4/5 vs 1/5), and D1's E6 map/frame concordance is lower (0.700/0.550 vs 0.779/0.626); window AUROC of every variant is far below the 0.897 of mean(S).
The cleaner works on synthetic held-out frames (clearly beats doing nothing) but does not transfer to real maps: real_sheet.png shows f(S) is almost uniformly ~0 on every Scroll 1 "base128" frame, even those with visible letter forms, i.e. the prior rejects real S as non-handwriting (domain gap between the synthetic degradations and real ink maps). Other-scroll frames get a faint, blobby response. Consequently D1/D2/D4/D6 on Scroll 1 are driven by how little the cleaner fires and come out anti-correlated with truth (0.14-0.18), which is a real signal of failure not of usefulness; flipping the sign after the fact was not one of the pre-declared variants and is not reported as a result. D5 stability is near 1 when f is ~0, hence its AUROC of 0.04.
