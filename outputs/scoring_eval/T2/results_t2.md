| measure (official=2.4um scan, p1=1.129um scan) | mean official | mean p1 | diff (pooled SD) | official wins | sign p |
|---|---|---|---|---|---|
| D2 blur 0.0 | 3.5820 | 5.5988 | -0.40 | 22/118 (19%) | 3.3e-12 |
| B2 blur 0.0 | 0.5588 | 0.5583 | +0.01 | 64/118 (54%) | 0.41 |
| B1 ctx blur 0.0 | 1.2153 | 1.2401 | -0.18 | 6/15 (40%) | 0.61 |
| covariate ink (n) blur 0.0 (not a score) | 0.1797 | 0.1704 | +0.16 | 80/118 (68%) | 0.00014 |
| covariate ncomp (n) blur 0.0 (not a score) | 26.3898 | 32.1610 | -0.41 | 43/118 (36%) | 0.018 |
| D2 blur 5.12 | 0.0514 | 0.4322 | -0.18 | 41/118 (35%) | 0.0012 |
| B2 blur 5.12 | 0.5733 | 0.5807 | -0.10 | 55/118 (47%) | 0.52 |
| B1 ctx blur 5.12 | 1.2428 | 1.2569 | -0.12 | 6/15 (40%) | 0.61 |
| covariate ink (n) blur 5.12 (not a score) | 0.1620 | 0.1456 | +0.26 | 97/118 (82%) | 7.3e-13 |
| covariate ncomp (n) blur 5.12 (not a score) | 8.6525 | 8.2712 | +0.15 | 61/118 (52%) | 0.01 |

Label truth axis: 53 native frames with >=1500 label-positive and >=1500 supervised-negative px (9.6um grid, overlap 50%).
Mean AP official 0.907 vs p1 0.921 (official higher in 15/53); mean AUROC 0.961 vs 0.967
- D2 blur 0.0: agrees with label-AP winner in 79% of 53 frames; Spearman(score diff, AP diff) +0.41
- B2 blur 0.0: agrees with label-AP winner in 45% of 53 frames; Spearman(score diff, AP diff) -0.13
- D2 blur 5.12: agrees with label-AP winner in 72% of 53 frames; Spearman(score diff, AP diff) +0.25
- B2 blur 5.12: agrees with label-AP winner in 60% of 53 frames; Spearman(score diff, AP diff) +0.14