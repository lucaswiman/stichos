| scorer | A2: Spearman with label AP (61 checkpoints) | A2: mean AP change at score-picked step (best possible) | A2: arms where the pick loses > 0.01 AP (of 13) | T2: frames agreeing with labels |
|---|---|---|---|---|
| V, the never-differentiated scorer of the loss experiments (stored values) | +0.653 | +0.023 (+0.035) | 0 | - |
| current scorer (stored values) | +0.534 | -0.069 (+0.035) | 5 | - |
| (T2 has 64 labelled frames; labels prefer the 1.129 um map in 41) | | | | |
| R192 | +0.531 | -0.069 (+0.035) | 5 | 51/64 |
| H192fz | +0.415 | -0.090 (+0.035) | 6 | 47/64 |
| idea5_linear | +0.825 | +0.019 (+0.035) | 1 | 42/64 |
| idea5_mlp | +0.663 | -0.027 (+0.035) | 3 | 44/64 |
