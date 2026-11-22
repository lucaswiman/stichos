# PHerc0841 paired-acquisition stroke test

**Gate failed.**

8 nonoverlapping holdout frames yielded 154 matched 8×8 footprints (0.23% of 66,511 valid guarded footprints and 0.57% of 27,208 eligible low-confidence right-order footprints). The addition is 1.03% of the 14,896 original >= 0.50 Argus anchor footprints.

The 0.50 LetterSeg threshold was reached by 767/27,208 eligible right-order and 3,732/21,556 eligible wrong-order footprints before applying matching quotas. 146/154 matched wrong-order controls reached that threshold.

The Tequila support threshold was 0.7668, frozen on separate calibration frames. Means weight frames equally. The shifted result averages four 128-pixel shifts. The label precision denominator contains only certainty-masked pixels.

| Proposal ranking | Mean native Tequila | Over calibrated threshold | Team label precision | Certainty-masked pixels (frames) |
|---|---:|---:|---:|---:|
| letterseg | 0.4285 | 0.0000 | 0.6984 | 640 (1) |
| raw_argus | 0.4367 | 0.0167 | 0.4766 | 128 (1) |
| gaussian_4 | 0.3893 | 0.0000 | 0.1667 | 384 (1) |
| gaussian_8 | 0.3879 | 0.0000 | 0.3333 | 384 (1) |
| gaussian_16 | 0.3755 | 0.0000 | 0.7344 | 512 (1) |
| gaussian_32 | 0.3690 | 0.0000 | 0.8125 | 384 (1) |
| wrong_order | 0.3774 | 0.0000 | 0.0000 | 64 (1) |
| lateral_shift_mean | 0.4031 | 0.0083 | 0.2113 | 543 (1) |

Paired holdout differences (LetterSeg minus comparator). Brackets give 95% frame bootstrap intervals. The one-sided p-value uses block sign flips. A single informative frame gives a descriptive difference without an across-frame interval or test.

| Comparator | Mean native Tequila difference | Team label precision difference |
|---|---:|---:|
| raw_argus | -0.0082 [-0.0643, +0.0449], n=6, p=0.656 | +0.2219, n=1 (descriptive) |
| gaussian_4 | +0.0392 [+0.0178, +0.0594], n=6, p=0.016 | +0.5318, n=1 (descriptive) |
| gaussian_8 | +0.0406 [+0.0179, +0.0635], n=6, p=0.016 | +0.3651, n=1 (descriptive) |
| gaussian_16 | +0.0531 [+0.0388, +0.0684], n=6, p=0.016 | -0.0359, n=1 (descriptive) |
| gaussian_32 | +0.0596 [+0.0459, +0.0767], n=6, p=0.016 | -0.1141, n=1 (descriptive) |
| wrong_order | +0.0511 [+0.0333, +0.0692], n=6, p=0.016 | +0.6984, n=1 (descriptive) |
| lateral_shift_mean | +0.0254 [+0.0096, +0.0411], n=6, p=0.031 | +0.4871, n=1 (descriptive) |

See the frozen protocol and machine-readable outputs for frame locations, paired coverage, overlap with each baseline, calibration, and direction-specific shift controls. Tequila uses the separate native CT acquisition. The team labels come from the fine acquisition and were registered to the native map grid. Both scan maps share surface geometry.
