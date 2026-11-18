### baseline vs noise40  (global Pearson r with official: baseline 0.9988, noise40 0.8732)

| frame set | blur | signal | mean base | mean lvl | mean d (base-lvl) | base wins | lvl wins | ties | sign p |
|---|---|---|---|---|---|---|---|---|---|
| context 2cm (9) | 0.0 | raw B1 | 1.1940 | 1.1226 | +0.0714 | 9 (100%) | 0 | 0 | 0.00195 |
| context 2cm (9) | 0.0 | s=pct(B1) | 0.6095 | 0.4639 | +0.1455 | 9 (100%) | 0 | 0 | 0.00195 |
| context 2cm (9) | 5.12 | raw B1 | 1.2098 | 1.1518 | +0.0581 | 6 (67%) | 3 | 0 | 0.254 |
| context 2cm (9) | 5.12 | s=pct(B1) | 0.6190 | 0.4715 | +0.1475 | 6 (67%) | 2 | 1 | 0.145 |
| native 1cm (64) | 0.0 | raw B2 | 0.5822 | 0.5727 | +0.0096 | 38 (59%) | 26 | 0 | 0.0843 |
| native 1cm (64) | 0.0 | s=pct(B2) | 0.4154 | 0.3691 | +0.0463 | 38 (59%) | 26 | 0 | 0.0843 |
| native 1cm (64) | 5.12 | raw B2 | 0.5671 | 0.5641 | +0.0030 | 36 (56%) | 28 | 0 | 0.191 |
| native 1cm (64) | 5.12 | s=pct(B2) | 0.3674 | 0.3521 | +0.0153 | 36 (56%) | 28 | 0 | 0.191 |

Covariates (mean over frames, blur 0): 
| frames | map | ink frac | wH (B2, native) | n comps q=.18 | per-frame Pearson r with official |
|---|---|---|---|---|---|
| c | official | 0.225 | nan | 75.1 | 1.000 |
| c | baseline | 0.225 | nan | 74.6 | 0.999 |
| c | noise40 | 0.294 | nan | 96.9 | 0.868 |
| n | official | 0.238 | 0.149 | 20.9 | 1.000 |
| n | baseline | 0.238 | 0.149 | 20.9 | 1.000 |
| n | noise40 | 0.308 | 0.137 | 27.6 | 0.866 |

- n: frames where truth proxy (r with official) falls under the handicap: 100%; sign agreement of s-delta with r-delta: 59%

- c: frames where truth proxy (r with official) falls under the handicap: 100%; sign agreement of s-delta with r-delta: 100%
