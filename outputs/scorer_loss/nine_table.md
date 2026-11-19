**A. Region 1's weights applied unchanged to every region (whole region; region 1 itself is where they were fitted)**

| | region 1 | region 2 | region 5 | region 8 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|
| unadapted weak model (agreement) | 0.42 | 0.34 | 0.19 | 0.23 | 0.30 | |
| fitted to 3 hand-labelled letters | +0.16 | +0.19 |  |  | +0.175 | 2 / 0 of 2 |
| handwriting gradient, no anchor (3 runs) | +0.07 | +0.08 |  |  | +0.075 | 2 / 0 of 2 |
| handwriting gradient + anchor (4 runs) | +0.05 | +0.05 |  |  | +0.049 | 2 / 0 of 2 |
| pseudo-labels (2 runs) | -0.02 | +0.01 |  |  | -0.003 | 0 / 0 of 2 |

**B. Labels in the region itself: letter-sized boxes of the standard map on the left half; change on the untouched right half**

| | region 1 | region 2 | region 5 | region 8 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|
| unadapted weak model (agreement) | 0.41 | 0.41 | 0.22 | 0.22 | 0.31 | |
| 1 letter (2 draws) | +0.02 |  |  |  | +0.019 | 0 / 0 of 1 |
| 3 letters (2 draws) | +0.14 |  |  |  | +0.143 | 1 / 0 of 1 |
| 10 letters | +0.20 |  |  |  | +0.200 | 1 / 0 of 1 |
| the whole left half | +0.20 |  |  |  | +0.195 | 1 / 0 of 1 |

**C. No labels, adapted in the region itself (left half); change on the untouched right half**

| | region 1 | region 2 | region 5 | region 8 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|
| unadapted weak model (agreement) | 0.41 | 0.41 | 0.22 | 0.22 | 0.31 | |
| handwriting gradient, no anchor | +0.04 |  |  |  | +0.038 | 1 / 0 of 1 |
| handwriting gradient + anchor | +0.02 |  |  |  | +0.017 | 0 / 0 of 1 |
| pseudo-labels | -0.02 |  |  |  | -0.020 | 0 / 1 of 1 |

**C2. The same, whole region**

| | region 1 | region 2 | region 5 | region 8 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|
| unadapted weak model (agreement) | 0.42 | 0.34 | 0.19 | 0.23 | 0.30 | |
| handwriting gradient, no anchor | +0.02 |  |  |  | +0.023 | 1 / 0 of 1 |
| handwriting gradient + anchor | +0.02 |  |  |  | +0.022 | 1 / 0 of 1 |
| pseudo-labels | -0.01 |  |  |  | -0.006 | 0 / 0 of 1 |
