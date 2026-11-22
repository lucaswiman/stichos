# Paris 4 3D-ink localization positive control

Mean scores use the registered 3D model projection from the same acquisition. The benchmark covers only its supported footprint. The two proposal inputs are the canonical CT map and a weak CT map trained on three other scrolls. Frozen LetterSeg used other Scroll 1 regions as background. Its recorded training crops are spatially disjoint from the region 1 crop. The published 3D model used surface supervision including Paris 4 and guidance from expert-seeded DINO features of visible deposits. Exact training overlap at this crop is unknown. [Published 3D model methods, Fig. 2 and Supplementary Table 4](https://scrollprize.org/pdf/main.pdf).

At team-annotated stroke positions the 3D projection gave the following aligned versus shifted support.

| Axial displacement | Footprints | Aligned | Shifted | Aligned minus shifted (95% interval) |
|---|---:|---:|---:|---|
| 16 px | 2,115 | 0.7015 | 0.6440 | +0.0575 [+0.0411, +0.0722], n=4, p=0.062 |
| 128 px | 2,115 | 0.7015 | 0.2957 | +0.4058 [+0.3648, +0.4426], n=4, p=0.062 |

## Strong CT map

LetterSeg proposed 115 footprints, 0.31% of 36,864 supported guarded footprints and 0.68% of 16,927 eligible footprints. 482 reached the 0.50 LetterSeg threshold before matching quota.

| Method | Mean 3D projection | LetterSeg minus method (95% interval) |
|---|---:|---|
| letterseg | 0.2267 | — |
| raw_ct | 0.2924 | -0.0657 [-0.2864, +0.1061], n=4, p=0.688 |
| gaussian_4 | 0.1753 | +0.0514 [-0.0336, +0.1583], n=4, p=0.312 |
| gaussian_8 | 0.2569 | -0.0302 [-0.2747, +0.1698], n=4, p=0.625 |
| gaussian_16 | 0.2999 | -0.0732 [-0.2930, +0.1233], n=4, p=0.688 |
| gaussian_32 | 0.2666 | -0.0399 [-0.2668, +0.1689], n=4, p=0.625 |
| lateral_shift | 0.2620 | -0.0353 [-0.3529, +0.1831], n=4, p=0.562 |

## Weak CT map

LetterSeg proposed 1,424 footprints, 3.86% of 36,864 supported guarded footprints and 5.75% of 24,786 eligible footprints. 2,062 reached the 0.50 LetterSeg threshold before matching quota.

| Method | Mean 3D projection | LetterSeg minus method (95% interval) |
|---|---:|---|
| letterseg | 0.1182 | — |
| raw_ct | 0.1650 | -0.0469 [-0.0951, -0.0001], n=7, p=0.953 |
| gaussian_4 | 0.2110 | -0.0928 [-0.1349, -0.0471], n=7, p=1.000 |
| gaussian_8 | 0.2036 | -0.0854 [-0.1284, -0.0430], n=7, p=1.000 |
| gaussian_16 | 0.2165 | -0.0984 [-0.1419, -0.0530], n=7, p=0.992 |
| gaussian_32 | 0.2196 | -0.1014 [-0.1572, -0.0517], n=7, p=1.000 |
| lateral_shift | 0.1643 | -0.0461 [-0.1121, +0.0423], n=7, p=0.844 |

The aligned projection supported the annotated strokes, while LetterSeg additions scored below raw CT in both inputs and below smoothing in the weak input.

The p-values are one-sided paired sign flips across nonoverlapping frames. The projection compares 3D ink localization on the same CT acquisition. The team labels calibrate the registered-versus-shifted control and may have been model-assisted.
