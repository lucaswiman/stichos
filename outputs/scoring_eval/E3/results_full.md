| level | measure | mean base | mean lvl | mean diff (SD of base) | base wins | sign p |
|---|---|---|---|---|---|---|
| noise40  | D2 blur 0.0 | 6.8069 | 2.7976 | +1.00 | 64/64 (100%) | 5.4e-20 |
| noise40  | D2 blur 5.12 | 1.3836 | 0.8043 | +0.36 | 45/64 (70%) | 0.00078 |
| noise40  | B2 blur 0.0 | 0.5822 | 0.5727 | +0.22 | 38/64 (59%) | 0.084 |
| noise40  | B1 ctx (9) blur 0.0 | 1.1940 | 1.1226 | +1.64 | 9/9 (100%) | 0.002 |
| noise40  | B2 blur 5.12 | 0.5671 | 0.5641 | +0.05 | 36/64 (56%) | 0.19 |
| noise40  | B1 ctx (9) blur 5.12 | 1.2098 | 1.1518 | +0.64 | 6/9 (67%) | 0.25 |
| noise40 | truth: Pearson vs official, global 0.9988 -> 0.8732; native frames falling 100%, mean drop 0.133; context drop 0.131 | | | | | |
| noise20  | D2 blur 0.0 | 6.8069 | 4.6979 | +0.53 | 63/64 (98%) | 3.5e-18 |
| noise20  | D2 blur 5.12 | 1.3836 | 1.1505 | +0.15 | 44/64 (69%) | 0.0018 |
| noise20  | B2 blur 0.0 | 0.5822 | 0.5812 | +0.02 | 33/64 (52%) | 0.45 |
| noise20  | B1 ctx (9) blur 0.0 | 1.1940 | 1.1182 | +1.74 | 9/9 (100%) | 0.002 |
| noise20  | B2 blur 5.12 | 0.5671 | 0.5612 | +0.10 | 38/64 (59%) | 0.084 |
| noise20  | B1 ctx (9) blur 5.12 | 1.2098 | 1.1574 | +0.58 | 7/9 (78%) | 0.09 |
| noise20 | truth: Pearson vs official, global 0.9988 -> 0.9245; native frames falling 100%, mean drop 0.078; context drop 0.077 | | | | | |
| zshift12  | D2 blur 0.0 | 6.8069 | 7.1462 | -0.08 | 29/64 (45%) | 0.81 |
| zshift12  | D2 blur 5.12 | 1.3836 | 1.7496 | -0.23 | 25/64 (39%) | 0.97 |
| zshift12  | B2 blur 0.0 | 0.5822 | 0.5855 | -0.08 | 29/64 (45%) | 0.81 |
| zshift12  | B1 ctx (9) blur 0.0 | 1.1940 | 1.2065 | -0.29 | 2/9 (22%) | 0.98 |
| zshift12  | B2 blur 5.12 | 0.5671 | 0.5790 | -0.20 | 25/64 (39%) | 0.97 |
| zshift12  | B1 ctx (9) blur 5.12 | 1.2098 | 1.2134 | -0.04 | 4/9 (44%) | 0.75 |
| zshift12 | truth: Pearson vs official, global 0.9988 -> 0.9163; native frames falling 100%, mean drop 0.090; context drop 0.087 | | | | | |

- noise40, D2 blur 0.0: Spearman of D2 diff with cov diffs {'ink': np.float64(-0.47), 'wH': np.float64(-0.05), 'ncomp': np.float64(-0.18), 'lap': np.float64(0.13)}; with Pearson drop +0.01; partial corr with Pearson drop given the 4 covariates +0.00
- noise40, D2 blur 5.12: Spearman of D2 diff with cov diffs {'ink': np.float64(-0.03), 'wH': np.float64(0.18), 'ncomp': np.float64(-0.14), 'lap': np.float64(-0.09)}; with Pearson drop +0.19; partial corr with Pearson drop given the 4 covariates +0.12
- noise40 mean covariate diffs (base-lvl): ink -0.0700, wH +0.0124, ncomp -6.7656, lap +0.0000
- noise20, D2 blur 0.0: Spearman of D2 diff with cov diffs {'ink': np.float64(-0.56), 'wH': np.float64(0.18), 'ncomp': np.float64(-0.38), 'lap': np.float64(-0.3)}; with Pearson drop +0.26; partial corr with Pearson drop given the 4 covariates +0.19
- noise20, D2 blur 5.12: Spearman of D2 diff with cov diffs {'ink': np.float64(-0.17), 'wH': np.float64(0.34), 'ncomp': np.float64(-0.28), 'lap': np.float64(-0.33)}; with Pearson drop +0.22; partial corr with Pearson drop given the 4 covariates +0.03
- noise20 mean covariate diffs (base-lvl): ink -0.0408, wH +0.0069, ncomp -4.3438, lap -0.0000
- zshift12, D2 blur 0.0: Spearman of D2 diff with cov diffs {'ink': np.float64(0.12), 'wH': np.float64(-0.11), 'ncomp': np.float64(-0.52), 'lap': np.float64(0.28)}; with Pearson drop +0.11; partial corr with Pearson drop given the 4 covariates +0.16
- zshift12, D2 blur 5.12: Spearman of D2 diff with cov diffs {'ink': np.float64(0.13), 'wH': np.float64(0.08), 'ncomp': np.float64(-0.27), 'lap': np.float64(0.47)}; with Pearson drop +0.49; partial corr with Pearson drop given the 4 covariates +0.51
- zshift12 mean covariate diffs (base-lvl): ink -0.0058, wH -0.0022, ncomp +0.7500, lap -0.0001