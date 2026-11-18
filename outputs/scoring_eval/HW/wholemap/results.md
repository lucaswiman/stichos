## Scroll 1, 37 maps of the 3 cm crop: concordance with frame-mean label AP (map pairs differing by >= 0.01 AP)
| measure | concordance | E4-only concordance | Spearman |
|---|---|---|---|
| Idea 5, averaged 1 cm frames (reference) | 0.958 | 0.968 | +0.940 |
| evidence | 0.922 | 0.932 | +0.896 |
| coherence | 0.682 | 0.767 | +0.412 |
| conf | 0.868 | 0.880 | +0.845 |
| conf_coherence | 0.861 | 0.859 | +0.831 |
| idea5_whole | 0.958 | 0.960 | +0.949 |

## Held out: 53 adaptation checkpoints of a weak model on Scroll 1 (HOLD half, 1.5 x 3 cm)
| measure | Spearman with label AP | mean AP change at score-picked step (best possible) | runs where the pick loses > 0.01 AP (of 13) |
|---|---|---|---|
| evidence | +0.693 | -0.002 (+0.035) | 3 |
| coherence | -0.284 | -0.099 (+0.035) | 8 |
| conf | +0.457 | -0.031 (+0.035) | 3 |
| conf_coherence | +0.085 | -0.059 (+0.035) | 4 |
| idea5_whole | +0.803 | +0.022 (+0.035) | 1 |
