# L3: checkpoint-ladder validation of the automatic ink-map scores (real models, held-out human labels)

Code: code/scoring_eval/l3_{data,train,infer,score,analyze,pairs}.py, l3_pipe.sh. Outputs here: results.md (all tables, copied below), l3_truth_vs_scores.png (figure), split.json, frames.json, scores/*.pkl, maps/*.npy (float16 probability maps of all members on the 48 frames), pairs/tiles/000-095.png, pairs_key/key.json (separate dir), train_*.log, ckpt/.

## Design actually run
- Material: Priyank's donor-studio-resunet-scratch-20260926 prepared tiles (9.36 um; 9B 8.64 um) and sparse labels. Its dirs hold only ONE real checkpoint (epoch 9), so no free ladder: I trained my own.
- Model: HybridInk (34.5M params, code/llm_labels/teacher_model.py architecture) trained FROM SCRATCH on 1800 random 512 px tiles (600 per scroll; 22.2M ink / 44.1M background labelled px), 128 px crops, batch 32, AdamW 3e-4 cosine, flips/rot90, masked BCE+Dice, 1200 steps (about 55 min wall with 4 jobs sharing a busy GPU; this is a SHORT run, about 4% of an epoch of the training pool). Planes: 16 + 1 repeated, robust-MAD per-crop normalisation.
- Ladder (10 members): main run checkpoints at steps 10, 30, 80, 200, 450, 800, 1200; handicapped variants trained to 1200 steps: frac10 (10% of the tiles), noise25 (25% of labelled pixels flipped ink<->background, fixed), half (only the middle 8 of 16 input planes).
- Held-out: 6 WHOLE segments never trained on (2 per scroll: PHerc0814 acw w058, w031; PHerc0841 acw w045, w040; PHerc0009B 9b-expanded-...131352-approved-r000002 and full-9b-published-20250919130642). NOT a whole held-out scroll (the other segments of the same scrolls were in training, adjacent windings of the same scroll share papyrus and hand, so cross-segment generalisation is easier than cross-scroll). Frames: 8 non-overlapping 2x2-tile blocks per segment (>=3000 labelled ink and >=3000 background px), 48 frames, identical for all members. Frame size 1024 px = 0.96 cm (814/841) or 0.885 cm (9B): slightly under the 1 cm asked. Predicted with 64 px context, stride 64, Hann blend.
- Labels: sparse hand-painted letters (1 vs 2 only, unknown excluded); a frame contains only a few labelled letters, but the scores see the whole frame map.
- Scoring: frame area-resampled to the working scale (52.5 um/px, so letters are about 64 px high: 182 px for 9.36 um, 168 px for 8.64 um), rank_maps_eq. D2 = 5 fold models x 8 views, blur 0 and 5.12 px; B2 at blur 0 and 5.12; ink fraction (P>0.5), component count of P>0.5 (ncomp_thr) and of the q=0.18 rank map (ncomp_rank), Laplacian variance. B1 NOT computed (needs 2 cm contexts, 4x4 contiguous tiles; not attempted).
- Truth axis: mean per-frame AP (primary), also AUROC and Dice@0.5, on labelled pixels of the same frames. Bootstrap = resampling the 48 frames (truth and score re-averaged together); it does NOT include uncertainty from having only 10 members or from the correlated frames within a segment, so the CIs are optimistic.

## Headline (read this before the tables)
1. The ladder is weak and coarse. True quality spans AP 0.36 to 0.61 (AUROC 0.50 to 0.71); the best member is far from legible text (maps are blobs; see pairs). Members 1-2 (steps 10, 30) are saturated all-ink maps (ink fraction 0.94-1.0). Truth ties: half vs main_s800 differ by 0.001 AP, main_s1200 vs noise25 by 0.012.
2. The noise25 handicap did NOT hurt (AP 0.606 vs 0.594 for the same-step main run; difference inside noise). It is not a handicap in this short regime, so only frac10 (-0.051 AP) and half (-0.038) are real handicaps.
3. D2 (blur 0) ranks the ladder like truth: Spearman +0.88, Kendall +0.82 over all 10 members (exact permutation p about 0.001 for rho 0.88, n=10). Excluding the three most saturated/blank members (7 members: s200..s1200 + handicaps) Spearman +1.00 (p about 0.0004), Kendall +1.00. Over the 7 main checkpoints alone it is only +0.64 because D2 gives the saturated s10 map a higher score than s30 and s80 (D2 is not valid on blank all-ink maps). With the common blur 5.12 D2 is worse (+0.81 / +0.64; main-only +0.46).
4. B2 has the WRONG SIGN: Spearman -0.79 (blur 0) and -0.75 (blur 5.12) over all members, -0.43/-0.57 on the 7 non-trivial members. B2 is high for smooth blobby/saturated maps and falls as maps sharpen. It cannot be used to rate 9 um maps as is. (B1 not tested.)
5. Trivial baselines are NOT beaten across the whole ladder. Component count of the rank-binarised map (ncomp_rank, fewer is better) has Spearman -0.93 / Kendall -0.87 (all 10) and -1.00 on the main run; Laplacian variance -0.85. Sign was chosen after seeing the data, but "fewer speckle components is better" is the a-priori direction. D2 beats these only on the 7 non-trivial members (D2 +1.00 vs ncomp_rank -0.79, lapvar -0.61), where ink fraction (+0.07) and ncomp_thr (-0.54) fail. Note a CAVEAT: with 7 members, even ncomp_rank -0.79 has a wide interval, and ink/ncomp are driven by the saturated early maps and by noise25 (high ink 0.30, not truly worse).
6. Handicaps: D2 blur 0 drops for frac10 (final>variant in 35/48 frames, mean +0.51 logit) and half (34/48), i.e. catches both real handicaps in sign and mean, but not decisively per frame (about 70%); it scores noise25 HIGHER than final (consistent with truth, which is also higher). B2 does not catch either (26-27/48, mean difference about zero).
7. Adjacent pairs (D2 blur 0 preference for the truly better member, sign test, ties dropped): s30->s80 88%, s80->s200 100%, s200->s450 77%, s450->frac10 96%, s800->s1200 77% (all p<0.001), versus per-frame AP itself preferring the better one in 75-92% of these frames. Fails where truth barely separates (half vs s800, AP diff 0.001: 50%; frac10->half 62%; s1200->noise25 65%, ns) and on the saturated s10->s30 pair (0%, D2 prefers the blank all-ink map). So D2 tracks truth when the AP gap is >= about 0.03 and the maps are not blank.

## Verdict (not rationalised)
- D2 passes the spec L3 bar (Spearman >= 0.8 vs held-out AP) with rho 0.88 (all 10, frame-bootstrap CI [0.84, 0.88]) and 1.00 on the non-saturated 7, but: it does not beat a trivial component-count baseline on the full ladder, it fails on blank all-ink maps (needs an ink-fraction/saturation guard), 10 coarse members, one training seed per arm, a weak model range, same-scroll held-out segments, and D2 was trained on Scroll 1 2.4 um maps (here 9 um blobs, out of domain) so success is not guaranteed to transfer to a ladder of good models.
- B2 fails L3 (negative correlation). The spec's B1+B2 selector should not be used for 9 um maps.
- Not tested: B1; a ladder of near-converged real models; scores' use against the LLM judge (pairs prepared below, no judge run).

## Deviations
Steps: 1200 not the 3000+ planned (GPU shared, about 2.5 s/step per job with 4 concurrent jobs; first launches at 3000 and 2000 steps were killed after about 5 and 10 min as too slow). Held-out is whole segments, not a whole scroll. Frames 0.96/0.885 cm. B1 skipped. Handicap noise25 turned out not to be one. Bootstrap over frames only. Pooled AP in the table is a pixel-weighted mean of per-frame values. Early frames of s10/s30 produce saturated maps, making B2 and component counts degenerate there.

## Blind judge pairs (no judge was run)
96 tiles (4 pairs x 24 frames, shuffled together): outputs/scoring_eval/L3/pairs/tiles/000.png..095.png, 1286x640, gray (raw probability*255, white = ink), thin divider, random side, same random mirror on both halves. Key (separate dir): outputs/scoring_eval/L3/pairs_key/key.json (member_a = nominally truly better; a_side; mirrored). Pairs (A:B, truth AP gap): main_s1200:main_s80 (easy, +0.19), main_s1200:main_s800 (hard, adjacent late, +0.037), main_s1200:half (mild handicap, +0.038), main_s1200:frac10 (+0.051). Note: all maps are blobby, a judge may find none legible; judge preference vs AP gap is the quantity to compare.

# Full tables (results.md)

## Truth per member (held-out frames, labels 1 vs 2 only; mean over 48 frames; pooled in brackets)

| member | mean AP | pooled AP | mean AUROC | pooled AUROC | mean Dice@0.5 | ink frac | D2 b0 | D2 b5.12 | B2 b0 | B2 b5.12 | ncomp(P>.5) | ncomp(rank q.18) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main_s10 | 0.359 | 0.348 | 0.505 | 0.505 | 0.506 | 0.997 | -5.65 | -4.63 | 0.925 | 0.506 | 1.1 | 2036.8 |
| main_s30 | 0.373 | 0.363 | 0.524 | 0.527 | 0.504 | 0.937 | -6.73 | -4.88 | 0.754 | 0.505 | 10.5 | 751.1 |
| main_s80 | 0.405 | 0.396 | 0.563 | 0.566 | 0.281 | 0.139 | -6.56 | -4.44 | 0.763 | 0.520 | 558.8 | 558.7 |
| main_s200 | 0.432 | 0.427 | 0.595 | 0.601 | 0.287 | 0.147 | -6.00 | -4.71 | 0.607 | 0.532 | 296.3 | 271.6 |
| main_s450 | 0.477 | 0.477 | 0.630 | 0.640 | 0.345 | 0.173 | -5.79 | -4.89 | 0.505 | 0.479 | 195.7 | 193.4 |
| main_s800 | 0.557 | 0.560 | 0.679 | 0.690 | 0.405 | 0.161 | -5.12 | -3.56 | 0.433 | 0.492 | 116.9 | 127.5 |
| main_s1200 | 0.594 | 0.598 | 0.702 | 0.712 | 0.398 | 0.114 | -4.74 | -3.17 | 0.417 | 0.460 | 72.8 | 120.5 |
| frac10 | 0.543 | 0.545 | 0.667 | 0.678 | 0.438 | 0.204 | -5.24 | -3.86 | 0.415 | 0.474 | 101.6 | 99.3 |
| noise25 | 0.606 | 0.608 | 0.714 | 0.724 | 0.546 | 0.296 | -4.56 | -3.03 | 0.418 | 0.475 | 123.6 | 97.1 |
| half | 0.556 | 0.561 | 0.673 | 0.685 | 0.351 | 0.121 | -5.14 | -3.46 | 0.408 | 0.476 | 97.6 | 138.3 |

(pooled = pixel-weighted mean of per-frame values, not a re-pooled AP.)

## Rank agreement with truth = mean per-frame AP (Spearman / Kendall, point estimate [bootstrap 95% over frames])

| score | all members | training-time ladder (main_*) | main_s>=100 + handicaps |
|---|---|---|---|
| d2_0 | +0.88 / +0.82 [+0.84,+0.88] | +0.64 / +0.62 [+0.64,+0.64] | +1.00 / +1.00 [+0.89,+1.00] |
| d2_5 | +0.81 / +0.64 [+0.78,+0.89] | +0.46 / +0.33 [+0.39,+0.68] | +0.93 / +0.81 [+0.86,+0.96] |
| b2_0 | -0.79 / -0.64 [-0.94,-0.78] | -0.96 / -0.90 [-1.00,-0.96] | -0.43 / -0.33 [-0.86,-0.39] |
| b2_5 | -0.75 / -0.51 [-0.84,-0.55] | -0.64 / -0.43 [-0.71,-0.32] | -0.57 / -0.43 [-0.86,-0.14] |
| ink | -0.42 / -0.29 [-0.45,-0.36] | -0.68 / -0.52 [-0.68,-0.64] | +0.07 / +0.05 [+0.00,+0.21] |
| ncomp_thr | +0.14 / +0.02 [+0.12,+0.15] | +0.29 / +0.05 [+0.29,+0.29] | -0.54 / -0.43 [-0.61,-0.50] |
| ncomp_rank | -0.93 / -0.87 [-0.96,-0.87] | -1.00 / -1.00 [-1.00,-1.00] | -0.79 / -0.71 [-0.89,-0.61] |
| lapvar | -0.85 / -0.73 [-0.89,-0.81] | -0.86 / -0.71 [-0.86,-0.82] | -0.61 / -0.52 [-0.71,-0.46] |

## Rank agreement with truth = mean per-frame AUC (Spearman / Kendall, point estimate [bootstrap 95% over frames])

| score | all members | training-time ladder (main_*) | main_s>=100 + handicaps |
|---|---|---|---|
| d2_0 | +0.88 / +0.82 [+0.84,+0.88] | +0.64 / +0.62 [+0.64,+0.64] | +1.00 / +1.00 [+0.89,+1.00] |
| d2_5 | +0.81 / +0.64 [+0.78,+0.88] | +0.46 / +0.33 [+0.39,+0.68] | +0.93 / +0.81 [+0.86,+0.96] |
| b2_0 | -0.79 / -0.64 [-0.93,-0.78] | -0.96 / -0.90 [-1.00,-0.96] | -0.43 / -0.33 [-0.82,-0.39] |
| b2_5 | -0.75 / -0.51 [-0.83,-0.56] | -0.64 / -0.43 [-0.71,-0.43] | -0.57 / -0.43 [-0.82,-0.18] |
| ink | -0.42 / -0.29 [-0.45,-0.33] | -0.68 / -0.52 [-0.68,-0.64] | +0.07 / +0.05 [+0.00,+0.21] |
| ncomp_thr | +0.14 / +0.02 [+0.12,+0.15] | +0.29 / +0.05 [+0.29,+0.29] | -0.54 / -0.43 [-0.61,-0.50] |
| ncomp_rank | -0.93 / -0.87 [-0.96,-0.87] | -1.00 / -1.00 [-1.00,-1.00] | -0.79 / -0.71 [-0.89,-0.61] |
| lapvar | -0.85 / -0.73 [-0.89,-0.79] | -0.86 / -0.71 [-0.86,-0.82] | -0.61 / -0.52 [-0.71,-0.43] |

## Adjacent pairs in truth (mean AP) order: fraction of frames where the score prefers the truly better member (sign test, ties dropped)

| worse -> better (AP diff) | frames where AP itself prefers better | d2_0 | d2_5 | b2_0 | b2_5 | ink | ncomp_thr | ncomp_rank | lapvar |
|---|---|---|---|---|---|---|---|---|---|
| main_s10 -> main_s30 (+0.013) | 88% | 0/48 (0%) p=7.1e-15 | 20/48 (42%) p=0.31 | 0/48 (0%) p=7.1e-15 | 24/48 (50%) p=1 | 0/48 (0%) p=7.1e-15 | 47/47 (100%) p=1.4e-14 | 0/48 (0%) p=7.1e-15 | 0/48 (0%) p=7.1e-15 |
| main_s30 -> main_s80 (+0.033) | 85% | 42/48 (88%) p=1e-07 | 31/48 (65%) p=0.059 | 32/48 (67%) p=0.029 | 29/48 (60%) p=0.19 | 0/48 (0%) p=7.1e-15 | 48/48 (100%) p=7.1e-15 | 0/48 (0%) p=7.1e-15 | 30/48 (62%) p=0.11 |
| main_s80 -> main_s200 (+0.027) | 75% | 48/48 (100%) p=7.1e-15 | 17/48 (35%) p=0.059 | 1/48 (2%) p=3.5e-13 | 28/48 (58%) p=0.31 | 32/48 (67%) p=0.029 | 0/48 (0%) p=7.1e-15 | 0/48 (0%) p=7.1e-15 | 0/48 (0%) p=7.1e-15 |
| main_s200 -> main_s450 (+0.044) | 90% | 37/48 (77%) p=0.00022 | 16/48 (33%) p=0.029 | 0/48 (0%) p=7.1e-15 | 7/48 (15%) p=6.2e-07 | 48/48 (100%) p=7.1e-15 | 0/48 (0%) p=7.1e-15 | 0/48 (0%) p=7.1e-15 | 23/48 (48%) p=0.89 |
| main_s450 -> frac10 (+0.066) | 85% | 46/48 (96%) p=8.4e-12 | 42/48 (88%) p=1e-07 | 3/48 (6%) p=1.3e-10 | 21/48 (44%) p=0.47 | 34/48 (71%) p=0.0055 | 0/48 (0%) p=7.1e-15 | 0/48 (0%) p=7.1e-15 | 43/48 (90%) p=1.4e-08 |
| frac10 -> half (+0.014) | 56% | 30/48 (62%) p=0.11 | 32/48 (67%) p=0.029 | 23/48 (48%) p=0.89 | 26/48 (54%) p=0.67 | 0/48 (0%) p=7.1e-15 | 19/47 (40%) p=0.24 | 43/48 (90%) p=1.4e-08 | 5/48 (10%) p=1.4e-08 |
| half -> main_s800 (+0.001) | 44% | 24/48 (50%) p=1 | 22/48 (46%) p=0.67 | 32/48 (67%) p=0.029 | 29/48 (60%) p=0.19 | 46/48 (96%) p=8.4e-12 | 40/47 (85%) p=1.1e-06 | 18/48 (38%) p=0.11 | 47/48 (98%) p=3.5e-13 |
| main_s800 -> main_s1200 (+0.037) | 92% | 37/48 (77%) p=0.00022 | 34/48 (71%) p=0.0055 | 17/48 (35%) p=0.059 | 12/48 (25%) p=0.00072 | 0/48 (0%) p=7.1e-15 | 1/48 (2%) p=3.5e-13 | 14/46 (30%) p=0.011 | 1/48 (2%) p=3.5e-13 |
| main_s1200 -> noise25 (+0.012) | 58% | 31/48 (65%) p=0.059 | 29/48 (60%) p=0.19 | 21/48 (44%) p=0.47 | 27/48 (56%) p=0.47 | 48/48 (100%) p=7.1e-15 | 46/48 (96%) p=8.4e-12 | 6/48 (12%) p=1e-07 | 0/48 (0%) p=7.1e-15 |

## Handicapped variants vs main final (same step count): does the score drop?

| variant | AP diff vs final | d2_0 | d2_5 | b2_0 | b2_5 | ink | ncomp_thr | ncomp_rank | lapvar |
|---|---|---|---|---|---|---|---|---|---|
| frac10 | -0.051 | final>variant 35/48, mean diff +0.506 | final>variant 36/48, mean diff +0.691 | final>variant 26/48, mean diff +0.00214 | final>variant 21/48, mean diff -0.0141 | final>variant 0/48, mean diff -0.0901 | final>variant 3/48, mean diff -28.8 | final>variant 35/47, mean diff +21.2 | final>variant 2/48, mean diff -0.0011 |
| noise25 | +0.012 | final>variant 17/48, mean diff -0.179 | final>variant 19/48, mean diff -0.136 | final>variant 27/48, mean diff -0.000879 | final>variant 21/48, mean diff -0.0147 | final>variant 0/48, mean diff -0.182 | final>variant 2/48, mean diff -50.8 | final>variant 42/48, mean diff +23.5 | final>variant 48/48, mean diff +0.00276 |
| half | -0.038 | final>variant 34/48, mean diff +0.402 | final>variant 30/48, mean diff +0.296 | final>variant 27/48, mean diff +0.00907 | final>variant 16/48, mean diff -0.0161 | final>variant 17/48, mean diff -0.00673 | final>variant 4/48, mean diff -24.7 | final>variant 11/48, mean diff -17.8 | final>variant 8/48, mean diff -0.000337 |
