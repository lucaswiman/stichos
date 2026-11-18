
### E5 blind Fable pair judge (32 pairs, one judge, all maps stride 128 so no seam confound; ratings in outputs/fable_labels/pairs_E5.csv)

Histogram 0:1, 1:9, 2:15, 3:7; 2 coin flips. Agreement is with per-frame label AP on the same frame.

| pair (A vs B) | judge prefers A (all; clear calls) | labels prefer A | D2 blur 0 prefers A | D2 blur 5.12 prefers A | judge agrees with labels (all; abs dAP >= 0.01) | D2 blur 0 agrees | D2 blur 5.12 agrees |
|---|---|---|---|---|---|---|---|
| gain 0.5 vs gain 0.5 + scale 0.84 | 1/16; 0/2 | 15/16 | 6/16 | 9/16 | 2/16; 1/13 | 7/16; 6/13 | 8/16; 6/13 |
| base128 vs gain 0.5 + scale 0.84 | 2/16; 0/6 | 9/16 | 4/16 | 4/16 | 7/16; 6/12 | 11/16; 8/12 | 7/16; 5/12 |

Notes.
- With seams removed, the judge prefers the scale-0.84 map even more strongly than D2 does: 15 of 16 against the same gain without scaling, while labels prefer the unscaled map in 15 of 16 frames (pooled AP 0.914 vs 0.902, ink3d r 0.527 vs 0.513).
- The judge's stated reason is cosmetic: "the same letter structure, with one half smoother and cleaner and the other carrying more speckle dots, small square blocks, grid texture, or ragged strokes". The coordinator looked at one pair (tile 000): same strokes in both halves, small differences in smoothness.
- So scale 0.84 is a case where pixel-label AP and perceived legibility point in opposite directions by small amounts. The E4 edge-tolerance check says the AP deficit is not at stroke edges. Which is "right" is not settled without a human rating; the stake is about 0.012 AP.
