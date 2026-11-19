# Gestalt scorer G (2 cm frames) vs Idea 5 (1 cm)

G: frozen ResNet-18 backbone + linear head, 5 heads, 8 dihedral views, 1500 steps/head. Input: 2 cm frame rank-normalised at its own resolution, area-resized to 192 px (letters ~32 px).
Training: Pc windows (label, weight, dihedral rot + +-10 deg, zoom so frame covers 1.5-2.2 cm) + generated ordering (frames at out=384, rank at 384, 2x downsample; L1<L2 and noise fields).
Held-out generated check (mean score by level 0/0.5/1/1.5/2, noise): letter 1.19/0.84/0.54/0.29/0.05, noise -1.42; imagenet 2.11/0.68/-0.44/-1.45/-2.74, noise -8.19.

## Scroll 1 (37 maps; concordance with truth over pairs >= 0.01 AP; 24 E4 maps)
| scorer | conc all | conc E4 | Spearman |
|---|---|---|---|
| fine, Idea 5 at 1 cm | 0.958 | 0.968 | 0.940 |
| G letter | 0.980 | 0.964 | 0.968 |
| fine + G letter | 0.966 | 0.968 | 0.958 |
| G imagenet | 0.817 | 0.823 | 0.718 |
| fine + G imagenet | 0.971 | 0.944 | 0.970 |

## Held-out A2 (53 checkpoints, truth = mean of ADAPT and HOLD AP)
| scorer | Spearman | mean AP change at picked step (oracle 0.022) | runs losing > 0.01 (of 13) |
|---|---|---|---|
| fine, Idea 5 on full map (3x3 x 1024 px) | 0.790 | -0.007 | 1 |
| G letter (2x2 x 2048 px) | 0.733 | +0.007 | 1 |
| fine + G letter | 0.781 | +0.012 | 0 |
| G imagenet | 0.587 | -0.027 | 2 |
| fine + G imagenet | 0.692 | -0.028 | 2 |

## Reading
- G with the letter backbone ranks real maps about as well as the 1 cm scorer: Scroll 1 concordance 0.980 (all) vs 0.958, E4 0.964 vs 0.968 (a 2-3 pair difference in either direction out of a few hundred pairs; no clear winner). On held-out checkpoints it is a bit worse in Spearman (0.733 vs 0.790) but picks slightly better steps; with 13 runs these step-pick numbers are very noisy.
- fine + G letter: not a clear gain. Scroll 1 all 0.966 (between the two), E4 unchanged at 0.968, Spearman 0.958 (between). Held-out: Spearman 0.781 (about equal to fine), selected gain +0.012 vs -0.007 and no bad runs (0 vs 1), a one-run difference. Suggestive of complementarity for step-picking, not established.
- ImageNet control is clearly worse alone (Scroll 1 0.817, Spearman 0.718; held-out 0.587), so letter pretraining matters at this scale as well. fine + ImageNet G gives 0.971 on Scroll 1 all but is worse on E4 and on held-out step picking, so I do not read it as a real gain.
- Caveats: single training seed set; Scroll 1 maps are all one 3 cm region, and its 9 frames overlap heavily; the real windows used for training come from Scroll 1 panels (the same scroll as the Scroll 1 test; same as Idea 5).
