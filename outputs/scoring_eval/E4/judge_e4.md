### E4 blind Fable pair judge (64 pairs, 2 judges x 32, ratings in outputs/fable_labels/pairs_E4.csv)

Agreement is with per-frame label AP on the same frame. "all" = every judged frame (all 64 have labels); "clear" = frames with |dAP| >= 0.01.

| pair (A vs B) | pooled AP A / B | judge prefers A | labels prefer A | judge agrees with labels (all ; clear) | D2 blur 0 agrees | D2 blur 5.12 agrees |
|---|---|---|---|---|---|---|
| base256 vs k2_d0.75 | 0.866 / 0.833 | 16/16 | 14/16 | 14/16 ; 10/12 | 14/16 ; 10/12 | 14/16 ; 10/12 |
| k7_tta vs base256 | 0.866 / 0.866 | 2/16 | 6/16 | 8/16 ; 3/5 | 9/16 ; 5/5 | 9/16 ; 5/5 |
| base256 vs k1_s0.84 | 0.866 / 0.859 | 6/16 | 13/16 | 5/16 ; 4/14 | 5/16 ; 5/14 | 9/16 ; 8/14 |
| base128 vs base256 | 0.898 / 0.866 | 16/16 (all 16 "clearly") | 15/16 | 15/16 ; 15/15 | 13/16 ; 13/15 | 8/16 ; 8/15 |
| all | | | | 42/64 ; 32/46 | 41/64 ; 33/46 | 40/64 ; 31/46 |

Notes.
- On these small-difference pairs the blind judge is no better than D2 (32/46 vs 33/46 on clear frames).
- In-plane scale 0.84 fools the judge as well as D2 blur 0: the judge prefers the 0.84 map in 10/16 while labels prefer the unscaled map in 13/16 (ink3d r agrees with labels: 0.505 vs 0.522). Either both are fooled by coarser, bolder blobs, or pixel-label AP penalises a stroke-width change that does not hurt legibility. Not resolved.
- Confound: stride-256 maps have visible square seams (judges described "a grid of square blocks"). The scaled map has seams at a different spacing, so seam appearance may drive some calls. Stride 128 vs 256 is trivially visible to the judge (16/16 clear) and invisible to D2 blur 5.12 (8/15).

### E4 addendum: is the scale-0.84 deficit a stroke-edge artefact of pixel labels? (code/scoring_eval/addenda/band_ap.py, E4/band_ap.json)

Label AP recomputed with supervised pixels within k px of a label boundary ignored (median label pixel is 63 px from a boundary; k = 48 drops 21% of supervised pixels).

| map | k=0 | k=8 | k=16 | k=32 | k=48 |
|---|---|---|---|---|---|
| base256 | 0.8659 | 0.8877 | 0.9055 | 0.9331 | 0.9494 |
| k1_s0.84 | 0.8594 | 0.8807 | 0.8981 | 0.9252 | 0.9426 |
| k4_g0.6 | 0.8819 | 0.9037 | 0.9213 | 0.9478 | 0.9631 |
| base128 | 0.8979 | 0.9170 | 0.9317 | 0.9529 | 0.9656 |

Per-frame mean dAP of k1_s0.84 vs base256: -0.019 (base better in 35/48 frames) at k=0, -0.025 (37/48) at k=48. The deficit does not shrink away from stroke edges, so it is not an edge-placement artefact: by the labels, scale 0.84 finds the strokes slightly less well, and both D2 blur 0 and the blind judge prefer it anyway. Residual caveat: the labels were drawn with model predictions at native scale as a guide, which may favour the default.
