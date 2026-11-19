**A. Region 1's weights applied unchanged to every region (whole region; region 1 itself is where they were fitted)**

| | region 1 | region 2 | region 3 | region 4 | region 5 | region 6 | region 7 | region 8 | region 9 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test tiles (4.9 mm each) | 36 | 36 | 19 | 24 | 10 | 25 | 17 | 10 | 16 | | |
| unadapted weak model (agreement) | 0.42 | 0.34 | 0.34 | 0.27 | 0.19 | 0.30 | 0.30 | 0.23 | 0.27 | 0.30 | |
| fitted to 3 hand-labelled letters | +0.16 | +0.19 | +0.22 | +0.26 | +0.25 | +0.24 | +0.23 | +0.17 | +0.18 | +0.211 | 9 / 0 of 9 |
| handwriting gradient, no anchor (the 3 of 4 runs that did not collapse on region 1) | +0.07 | +0.08 | +0.08 | +0.12 | +0.15 | +0.18 | +0.14 | +0.15 | +0.09 | +0.118 | 9 / 0 of 9 |
| handwriting gradient + anchor (all 4 runs) | +0.05 | +0.05 | +0.04 | +0.08 | +0.09 | +0.09 | +0.07 | +0.08 | +0.06 | +0.068 | 9 / 0 of 9 |
| pseudo-labels (2 runs) | -0.02 | +0.01 | -0.02 | +0.01 | +0.06 | +0.04 | +0.04 | +0.06 | +0.04 | +0.024 | 5 / 0 of 9 |

**B. Labels in the region itself: letter-sized boxes of the standard map on the left half; change on the untouched right half**

| | region 1 | region 2 | region 3 | region 4 | region 5 | region 6 | region 7 | region 8 | region 9 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test tiles (4.9 mm each) | 18 | 18 | 14 | 18 | 6 | 15 | 9 | 1 | 1 | | |
| unadapted weak model (agreement) | 0.41 | 0.41 | 0.38 | 0.24 | 0.22 | 0.32 | 0.29 |  |  | 0.32 | |
| 1 letter (2 draws) | +0.02 | -0.19 | -0.10 | +0.08 | +0.08 | +0.03 | +0.16 |  |  | +0.010 | 4 / 2 of 7 |
| 3 letters (2 draws) | +0.14 | +0.09 | +0.11 | +0.25 | +0.19 | +0.14 | +0.23 |  |  | +0.166 | 7 / 0 of 7 |
| 10 letters | +0.20 | +0.21 | +0.19 | +0.31 | +0.23 | +0.25 | +0.28 |  |  | +0.239 | 7 / 0 of 7 |
| the whole left half | +0.20 | +0.24 | +0.21 | +0.31 | +0.29 | +0.35 | +0.34 |  |  | +0.276 | 7 / 0 of 7 |

**C. No labels, adapted in the region itself (left half); change on the untouched right half**

| | region 1 | region 2 | region 3 | region 4 | region 5 | region 6 | region 7 | region 8 | region 9 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test tiles (4.9 mm each) | 18 | 18 | 14 | 18 | 6 | 15 | 9 | 1 | 1 | | |
| unadapted weak model (agreement) | 0.41 | 0.41 | 0.38 | 0.24 | 0.22 | 0.32 | 0.29 |  |  | 0.32 | |
| handwriting gradient, no anchor | +0.04 | -0.31 | -0.25 | -0.19 | -0.14 | -0.05 | -0.15 |  |  | -0.152 | 1 / 6 of 7 |
| handwriting gradient + anchor | +0.02 | -0.02 | -0.09 | -0.09 | -0.14 | -0.06 | -0.06 |  |  | -0.061 | 0 / 6 of 7 |
| pseudo-labels | -0.02 | -0.04 | -0.13 | -0.04 | -0.07 | -0.02 | -0.01 |  |  | -0.047 | 0 / 6 of 7 |

**C2. The same, whole region**

| | region 1 | region 2 | region 3 | region 4 | region 5 | region 6 | region 7 | region 8 | region 9 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test tiles (4.9 mm each) | 36 | 36 | 19 | 24 | 10 | 25 | 17 | 10 | 16 | | |
| unadapted weak model (agreement) | 0.42 | 0.34 | 0.34 | 0.27 | 0.19 | 0.30 | 0.30 | 0.23 | 0.27 | 0.30 | |
| handwriting gradient, no anchor | +0.02 | -0.29 | -0.23 | -0.25 | -0.12 | -0.07 | -0.19 |  |  | -0.159 | 1 / 6 of 7 |
| handwriting gradient + anchor | +0.02 | -0.02 | -0.08 | -0.10 | -0.11 | -0.04 | -0.08 |  |  | -0.058 | 1 / 5 of 7 |
| pseudo-labels | -0.01 | -0.04 | -0.12 | -0.06 | -0.08 | -0.01 | -0.03 |  |  | -0.048 | 0 / 5 of 7 |

**D. Where to look, and what kind of label: change on the untouched right half (one seed)**

| | region 1 | region 2 | region 3 | region 4 | region 5 | region 6 | region 7 | region 8 | region 9 | mean | regions better / worse by more than 0.02 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test tiles (4.9 mm each) | 18 | 18 | 14 | 18 | 6 | 15 | 9 | 1 | 1 | | |
| unadapted weak model (agreement) | 0.41 | 0.41 | 0.38 | 0.24 | 0.22 | 0.32 | 0.29 |  |  | 0.32 | |
| 10 boxes placed on known text, traced (from B) | +0.20 | +0.21 | +0.19 | +0.31 | +0.23 | +0.25 | +0.28 |  |  | +0.239 | 7 / 0 of 7 |
| 10 boxes chosen by the handwriting scorer, traced | +0.18 | +0.17 | +0.02 | +0.20 |  | +0.33 | +0.30 |  |  | +0.198 | 5 / 0 of 6 |
| 10 boxes at random, traced | +0.17 | +0.20 | +0.09 | +0.22 |  | +0.29 | +0.30 |  |  | +0.214 | 6 / 0 of 6 |
| 10 boxes chosen by the scorer, yes/no on the map's strokes | +0.14 | +0.06 | -0.42 | +0.16 |  | +0.14 | +0.18 |  |  | +0.043 | 5 / 1 of 6 |
| 10 boxes at random, yes/no on the map's strokes | +0.08 | +0.19 | -0.12 | +0.16 |  | +0.03 | +0.25 |  |  | +0.098 | 5 / 1 of 6 |
| 3 boxes placed on known text, traced (from B) | +0.14 | +0.09 | +0.11 | +0.25 | +0.19 | +0.14 | +0.23 |  |  | +0.166 | 7 / 0 of 7 |
| 3 boxes chosen by the scorer, traced | +0.14 | +0.23 | -0.16 | +0.15 |  | +0.21 | +0.27 |  |  | +0.140 | 5 / 1 of 6 |
| 3 boxes chosen by the scorer, yes/no | -0.00 | +0.02 | -0.42 | +0.01 |  | -0.11 | +0.17 |  |  | -0.055 | 1 / 2 of 6 |
| whole left half, traced (from B) | +0.20 | +0.24 | +0.21 | +0.31 | +0.29 | +0.35 | +0.34 |  |  | +0.276 | 7 / 0 of 7 |
| whole left half, yes/no on the map's strokes | +0.15 | +0.16 | -0.23 | +0.24 |  | +0.20 | +0.18 |  |  | +0.115 | 5 / 1 of 6 |
