# Scoring evaluation report (spec: outputs/fable_suggestions/ink_model_scoring_spec.md)

## E1 invariance / cosmetic robustness / dose-response: GATE FAILED (stopped; E2, E3 not run)

Code: code/scoring_eval/{e1_core,e1_run,e1_analyze}.py (+ e1_all.sh). hs_core imported read-only. Data: 120 frames (60 pos / 60 neg, seed 0, Mc.mean>=0.8) from limegs_frames.npz. s = mean(pct(B1 on 2cm), pct(B2 on 1cm)); reference = the 678 raw B1/B2 values in limegs_B.pkl. Runtime ~3 min per full pass (all 27 transforms + K=10 nulls for 6 of them).
Variants run: base (hs_core.rank_maps), fix1 (saturation cap, floor 0.05 in P), eq (cap with monotone-invariant floor = min(P)+1e-6, plus deterministic smoothed-rank tie-break instead of random jitter), eq + common blur 5.12 px (0.08H) and 9.6 px (0.15H).
Tables: outputs/scoring_eval/E1/results_{base,fix,eq_b0,eq_b5.12,eq_b9.6}.md (pickles beside them). No figures were produced for E1 (numeric tables only).

Hazard checks
- Tie-jitter / saturation hazard: confirmed for saturated maps. For a hard 0.5 threshold, 64% of the 678 native frames have ink fraction < 0.28, so the q=0.28 map is filled with random zero pixels. Real (float16) maps are not affected: min P over frames is 0.11 and >=86% of pixels have P>0.05.
- The spec's cap "fraction of pixels above a small floor" is NOT monotone-invariant if the floor is a P value (floor 0.05 broke gamma 2: max|dB2| 0.15). Fixed in my copy by using floor = min(P)+eps.
- With that fix, monotone transforms are exact: |dB1|,|dB2| = 0.0 for gamma 0.5/2, sigmoid, x0.5 (baseline max |dB| was 3e-4 / 6.6e-3). The tie-jitter was the cause.
- hard0.5: s +0.18 (base) -> +0.025 (eq), AUROC 0.894 -> 0.915 (identity 0.939).

Gate table (eq variant, no extra blur, unless noted; SD(s)=0.260, identity AUROC 0.939)
| check | result | verdict |
|---|---|---|
| G flips/quarter-turns, median abs ds <= 0.1 SD | 0.047 to 0.086 SD | pass |
| G flips/quarter-turns, AUROC within 0.01 | hflip 0.919, rot90 0.928, rot180 0.919 (-0.011 to -0.020), vflip 0.941, transpose 0.932 | FAIL (marginal; n=120, 0.02 is ~1 SE) |
| G 17 deg <= 0.25 SD | 0.228 | pass |
| C monotone, abs d raw < 1e-4 | 0 exactly (after fix) | pass |
| C non-monotone: mean ds < 1/4 of alpha=0.25 effect (0.0307/4=0.0077; on positives) | unsharp +0.0116, hard +0.033, erode +0.009, dilate -0.030; AUROC erode 0.905, hard 0.915 (limit 0.02 below 0.939) | FAIL. With common blur 5.12: unsharp 0.0046, hard 0.0024, dilate 0.0014 pass; erode -0.022 fails; AUROCs within 0.02 |
| D alpha monotone for >=80% of positive frames | 43% non-increasing (15% at blur 5.12). alpha .75 and 1 are both pure null so their order is a coin flip, but even so far below 80% | FAIL |
| D alpha=0 beats 0.25, sign p<0.01 | 26 W / 11 L (23 ties), p=0.010 | borderline fail (no blur); at blur 5.12: 38/22 not significant |
| D blur ladder monotone | not monotone at blur 0 (blur 3 raises s by +0.06, B1 rewards slight smoothing); monotone at blur 5.12 and 9.6 | fail as specified |
| D noise and component-drop ladders | monotone (0.59 -> .51/.45/.28; 0.59 -> .41/.27) | pass |
| alpha=0 vs alpha=0.5 | 58 W / 2 L, p=1.6e-15 | strong effect at big dose |

Interpretation: the selector is invariant to monotone intensity maps after the tie fix, nearly invariant to flips (differences come from skeletonisation and interpolation asymmetry in B2/B1, not a logic bug), and falls clearly with large degradations (noise, component drops, alpha>=0.5). It is NOT sensitive to small degradations: alpha=0.25 moves s by only -0.03 (0.12 SD), comparable to the effect of unsharp/erode/dilate, so the "under 1/4 of alpha=0.25" criterion is effectively unreachable and the within-window sensitivity needed to rate close models is not demonstrated. B1 also rises with mild blur. Null-relative zb is no better: hflip median |dz| 0.3 SD, blur6 0.55 SD, AUROC 0.90.

Spec action: the D row says "selector lacks within-window sensitivity: skip to the pairwise judge and E2". The G AUROC row says "bug; fix before anything else" and the non-monotone row says apply the cap + common-blur rule and rerun (done; erode still fails). Because several rows fail and one prescribes a fix I could only partially verify, I stopped here per the instructions; E2 (D2) is the spec-sanctioned next step, plus loosening the G AUROC tolerance (0.01 is below 120-frame sampling noise) if the user agrees.

E2 and E3: not run.

## Update after coordinator approval: adopted G AUROC tolerance 0.02, common blur 0.08H (5.12 px), rank_maps_eq tie-break/floor for all later scoring.

## E3 real model ladder, Scroll 1: GATE FAILED after first level (noise 40); noise 20 / zshift not scored

Code: code/scoring_eval/{infer_handicap,e3_score,e3_analyze,e3_judge_imgs}.py; outputs/scoring_eval/E3/ (pred_noise40.png, results_noise40.md, e3_scores.pkl, judge_noise40/, judge_noise40_answers.txt). Smoke test on a 1024 crop first (noise 0 reproduces baseline, r=0.985 on the sub-crop; noise 40 and zshift 12 visibly change it). noise40 inference: 17 min GPU. I killed the queued noise-20 run after the gate failed (spec: decide after first level).
Deviations: spec strides (5 mm / 2.5 mm) overshoot the 29.5 mm crop, so 3x3 context and 8x8 native frames are evenly spaced instead (heavily overlapping, same counts 9/64). Noise is added to the uint8 volume once (rounded), so overlapping tiles agree. Mask = all valid (the crop is fully papyrus/text).
Truth axis: Pearson r with the official map falls 0.9988 -> 0.8732 globally (per-frame 100% of frames fall), so noise 40 is a real handicap. Ink fraction rises 0.225 -> 0.294 and component count +30% (covariate trip-wires fire: the noisy map has more ink, speckle).
Selector (paired, identical frames), blur 0 / blur 5.12:
- context 2 cm, B1: baseline wins 9/9 (p=0.002) / 6/9 (p=0.25). s mean 0.61 vs 0.46. Gate (>=8/9): pass without blur, fail with blur.
- native 1 cm, B2: baseline wins 38/64 = 59% (p=0.084) / 56%. Mean raw B2 0.582 vs 0.573. Gate (>=75%): FAIL.
Judge (Haiku, 32 native frames, both orders, random mirror): 21/32 pairs order-consistent; baseline preferred in 18/21 = 86% (gate >=80%: pass). 39/64 answers were "L", i.e. strong position bias; Haiku was quick/low-effort, treat as weak evidence. Selector(B2)-judge per-frame sign agreement 62% (n=21; gate >=75%): FAIL.
Verdict: NO-GO for the native-frame selector (B2); B1 on 2 cm context separates only without the common blur. Per spec: fall back to the judge as primary rating and treat B1+B2 as triage. Ambiguity: only 9 heavily overlapping context frames, so the B1 result is thin; a second crop would be needed (fetch cost not incurred; ~12288^2 x 109 layers uint8 = 16 GB per crop, download plus 17 min inference per level).

## E2 D2 (ResNet-18 on soft rank map), 5-fold GroupKFold by panel: numeric gate PASSED, E1 'D' checks partial

Code: code/scoring_eval/e2_{prep,train,metrics,battery}.py; outputs/scoring_eval/E2/ (results_e2.md, battery_blur{0.0,5.12}.md, oof_*.npz, fold models). Soft rank map from rank_maps_eq, 192 px; 40 epochs AdamW 1e-3, rotation 360/flip/scale 0.8-1 aug, 8-view test logit; ~2.5 min per arm (arm b ~7 min). Smoke test (1 fold, 2 epochs) first.
| arm | AUROC all (go >=0.92) | rater tiles | terciles lo/mid/hi (go >=0.85) | vs implied / fibre neg | rank-avg with HS_Bonly (go >=0.93) |
|---|---|---|---|---|---|
| a labels only | 0.990 | 0.983 | 0.982 / 0.997 / 0.990 | 0.987 / 0.996 | 0.966 |
| b + N3a/N5a negatives | 0.981 | 0.978 | 0.980 / 0.998 / 0.986 | 0.977 / 0.990 | 0.958 |
HS_Bonly alone 0.886. The rank average is worse than D2 alone. Caveat: 0.99 exceeds the best rater (Fable 0.96, human 0.93), so D2 may be learning the labelling proxy / panel artifacts rather than legibility; no shuffled-label or cross-scroll control was run. LimeGS labels are partly circular with these maps.
E1 battery on D2 arm a (OOF fold model per frame, 120 frames; blur 0 / blur 5.12):
- D4 flips/quarter-turns: exactly 0 change, AUROC identical (by construction). rot17: 0.08 / 0.13 SD.
- Dose response: blur ladder monotone (was NOT monotone for B1+B2), noise and component-drop ladders monotone; alpha=0 vs 0.5: 56/4 and 52/8. alpha monotone for only 13% / 20% of positive frames (alpha .75 and 1 are both pure null, a coin flip, so the 80% criterion is unreachable as written). alpha=0 vs .25: blur 0 FAILS (1 win, 19 losses, 40 ties); blur 5.12 PASSES (43/17, p=5e-4).
- Non-monotone edits: sigmoid12 shifts the logit 0.7 SD at blur 0 (S is not rank-invariant: its clip thresholds depend on values), fine at blur 5.12 (0.03 SD); hard threshold -14 at blur 0 (AUROC 0.40, fails), +0.25 at blur 5.12. The "quarter of the alpha=.25 effect" criterion again unreachable (alpha .25 moves the logit only 0.03 SD).
Does D2 fix small-degradation insensitivity? Partly: with the common blur it detects alpha .25 by sign (p=5e-4) and has monotone blur/noise ladders, but the per-frame effect at alpha .25 is still ~0.03 SD. D2 not run on E3 frames (E3 gate already failed on B2; a D2 pass on the 64 native frames of the noise40 crop is the obvious next check).

## Follow-ups (D2 on E3 frames; shuffled-label control)
Code: code/scoring_eval/e3_d2.py; E2_SHUF=1 flag in e2_train.py; outputs/scoring_eval/E2/oof_shuf.npz.
1) D2 on the 64 native frames, baseline vs noise40. Segment 20230702185753 is not among the 16 LimeGS panels (w010-w100 series), so no fold model overlaps; used all 5 fold models as an ensemble (x8 views).
- blur 0: base wins 64/64 (p=5e-20), mean logit 6.81 vs 2.80, d=+4.0 = +1.00 SD; agreement with the Pearson-vs-official drop 100%; agreement with the Haiku judge (21 consistent pairs) 86%, which equals the judge's own baseline-preference rate because D2 always picks baseline (uninformative per-frame).
- blur 5.12: base wins 45/64 = 70% (p=7.8e-4), d=+0.58 = +0.36 SD; judge agreement 71%; Pearson-drop agreement 70%.
Gate (>=75% wins, >=75% agreement): passes at blur 0, fails at blur 5.12 (70%). The common blur costs sensitivity for D2 (it also lowers D2's LimeGS AUROC 0.99 -> 0.95); blur 0 is natural for D2 since it is a learned model, not a sharpness-sensitive statistic. Blur 0 D2 beats B2 (59%) decisively on this ladder.
2) Shuffled-label control (labels permuted within panel, GroupKFold by panel, arm a): OOF AUROC 0.65 vs the shuffled labels, 0.88 vs the true labels (per-fold 0.47-0.81). Not ~0.5, because a within-panel shuffle keeps the strong between-panel label prevalence (panel base rate alone gives AUROC 0.84 on true labels), so the model still learns a text-likeness signal; the control therefore bounds only the within-panel part: real D2 within-panel AUROC (true labels, 15 panels with >=3 of each class) is 0.986 (range 0.89-1.0) vs 0.82 for the shuffled-label model. Negative-source split for the real D2: AUROC 0.987 vs implied negatives, 0.996 vs fibre-heuristic negatives, so it is not just recognising the heuristic negatives. Verdict: no evidence of pure panel-identity learning, but a cleaner control (shuffle across panels, or hold out whole scrolls) would be needed to rule out proxy circularity.

## E3 remaining levels, full table (no LLM judge); results_full.md, code e3_full.py / e3_pairs.py
Levels run: noise 40, noise 20, zshift +12 (17 min GPU each, GPU checked free). Truth axis: global Pearson vs official 0.9988 -> noise20 0.9245, noise40 0.8732, zshift12 0.9163; per-frame Pearson falls on 100% of native frames at every level (all three are real handicaps). Diff in SD of the baseline frame distribution; wins = baseline higher.
| level | D2 blur0 | D2 blur5.12 | B2 blur0 | B1 ctx(9) blur0 |
|---|---|---|---|---|
| noise 40 | 64/64, +1.00 SD | 45/64, +0.36 | 38/64 (p=.08), +0.22 | 9/9, +1.64 |
| noise 20 | 63/64, +0.53 | 44/64, +0.15 | 33/64 (p=.45), +0.02 | 9/9, +1.74 |
| zshift +12 | 29/64 (45%), -0.08 | 25/64, -0.23 | 29/64, -0.08 | 2/9, -0.29 |
Mean D2 logit orders baseline 6.81 > noise20 4.70 > noise40 2.80, matching the truth proxy; B2 barely orders (0.582/0.581/0.573). B1 on context frames separates both noise levels 9/9 without blur (7/9 and 6/9 with blur, ns) but with 9 overlapping frames.
zshift +12 is the failure case for every score: truth falls (r 0.916) yet scores do not fall (D2 and B2 slightly higher, B1 context ns). A depth-shifted map stays text-like but wrong; the legibility selector cannot see this, which is exactly the stability/truth-label gap the spec says needs the input-null floor, flip-stability axis and held-out labels.
Covariates (baseline minus level, mean): noise40 ink -0.070, comps -6.8; noise20 ink -0.041, comps -4.3; zshift ink -0.006. D2 diff vs covariate diffs (Spearman, blur 0): noise40 ink -0.47, ncomp -0.18; noise20 ink -0.56, ncomp -0.38, lap -0.30, i.e. part of D2's diff tracks ink-fraction diff in noise runs (the noisy map has more ink and more speckle). Per-frame D2 diff vs Pearson drop: noise40 +0.01 (blur 0) / +0.19 (blur 5.12); noise20 +0.26 / +0.22; zshift +0.11 / +0.49. Partial correlation with the Pearson drop controlling for ink, stroke width, component count, Laplacian variance: noise40 +0.00 / +0.12; noise20 +0.19 / +0.03; zshift +0.16 / +0.51. So D2 separates levels by group mean, but within a level its per-frame diff is only weakly related to per-frame truth loss (partial r <= 0.2 for the noise levels) once covariates are controlled.
Blind pair tiles for human judging: 96 tiles (3 levels x 32 native frames, same 32 frames = checkerboard of the 8x8 grid, spread over the crop), outputs/scoring_eval/E3/pairs/tiles/000..095.png (1286x640, gray, white=ink, rendered from the full-res maps area-downsampled to 640 px per side, raw grayscale values, thin divider, random side and random identical mirror). Key (level, frame, baseline side, mirrored) is in the separate outputs/scoring_eval/E3/pairs_key/key.json. The earlier Haiku judge images (judge_noise40/) are superseded.

# Follow-up tasks T1-T4 (autonomous session)

## T1 independent truth axes for E3 (code t1_prep.py, t1_reg*.py, t1_truth.py; outputs/scoring_eval/T1/, log t1_truth.log, t1_truth.json)
Downloads (data/T1_pred1um, data/T1_labels, data/T1_ink3d; never executed). What exists for this segment:
- (a) 1.129um-scan map: grid 53740x38650, ~1.062x the 2.4um grid (53740/50600). Registration to the official 2.4um grid: nominal scale 1.0620 + patchwise NCC (median NCC 0.8 at 9.6um), residual rigid shifts per 1 cm frame typically 1-2 px at 9.6um (overlay reg_check_official_p1_overlay.png: letters coincide, a few strokes offset ~1 stroke width locally; non-rigid residuals up to ~10 px at 9.6um in places). BUT this map has NO data in our E3 crop: it is zero for rows < ~19760 of the 2.4um grid (crop is rows 3584-15872). So it cannot serve as the E3 independent reference (see segment_overlay_*.png). It is used in T2 on the lower part of the segment.
- (b) ink-labels: inklabels.zarr + supervision.zarr, 2.4um, canvas 50600x36400 = same grid as the official map (canvas_offset ~12 px recorded, label shift scan +-16 px gives best AP at ~0 shift, AP 0.8979 at 0 vs 0.8981 best: aligned). inklabels = hand-style letter masks (255), supervision = mask of the region where the labels are meaningful (blobs around labelled letters; ink=27% of supervised px). In the crop 17.2% of pixels are supervised. Provenance only in zarr attributes (source w01_20230702185753_r15 ink-republish); no README found, so whether labels were model-assisted is unknown.
- (c) not requested but found: a third map, 3D-ink model v3 ("ink3d ... fullsup-L2-3d-ink-max") at 9.6um, whole segment, 31 MB, from the same 2.4um scan, valid in 59% of the crop (a zero band across the middle; noisy). Pearson vs official only 0.53 (very different model). Shift scan: zero shift best.
Results (E3 12288 crop; labels pooled over supervised px, AP/AUROC at 2.4um; ink3d Pearson on 9.6um valid area; per-frame = the 64 native frames, those with >=2000 positive and negative supervised px (48 for labels, 24 for ink3d)):
| map | label AP (pooled) | label AUROC | per-frame AP | ink3d r (pooled) | ink3d per-frame r |
|---|---|---|---|---|---|
| official | .8979 | .9557 | .852 | .5325 | .5168 |
| baseline | .8976 | .9556 | .852 | .5319 | .5167 |
| noise20 | .8751 | .9404 | .821 | .5034 | .4964 |
| noise40 | .8492 | .9248 | .793 | .4652 | .4472 |
| zshift12 | .8968 | .9520 | .849 | .5377 | .5221 |
Paired per-frame wins of baseline over level: noise20 labels-AP 43/48, ink3d r 22/24; noise40 45/48, 24/24; zshift12 23/48 (mean AP diff +0.003), ink3d 13/24 (mean r diff -0.005, zshift slightly higher).
Verdict: noise ordering is preserved on both independent axes (baseline > noise20 > noise40, big and consistent). zshift12 is EQUAL to baseline on both independent axes (differences within noise; ink3d even marginally prefers zshift), i.e. despite Pearson 0.916 vs the official map, the shifted map is not demonstrably worse against independent references: it is "different, not worse", and the scores/judge at chance are the correct answer. Caveat: labels cover only ~6 letters-groups in the crop (supervision blobs) and the AP differences baseline vs official are 3e-4, so the label axis has limited resolution for small differences; ink3d is a weak, different-model reference (r~0.5).

## T2 two-model comparison: official 2.4um-scan map vs 1.129um-scan map (code t2_reg.py, t2_frames.py, t2_score.py, t2_pairs.py; outputs/scoring_eval/T2/: results_t2.md, t2_scores.pkl, frames.pkl, pairs/, pairs_key/)
Method: both maps put on the common 9.6um grid (official area-ds4; 1.129um-scan map area-ds4 then area-resized by 1/1.0620 onto the 2.4um grid), per-frame rigid NCC alignment (median |shift| 2 / 1 px at 9.6um, median NCC 0.8; overlay reg_check_*.png), frames cut where both maps are nonzero: 1 cm native frames (1042 px, stride 521 => 50% overlap, 118 usable of 151; 190 work px as in E3) and 2 cm context (15 usable). Rank-based scoring makes the different global intensity calibration irrelevant. Region: rows >= ~19760 of the segment only (the 1.129um map is empty above).
Paired results (official vs p1; "wins" = official higher):
- D2 blur 0: p1 higher in 96/118 (81%), mean logit 3.58 vs 5.60, p=3e-12. D2 blur 5.12: p1 higher 77/118 (65%), p=0.001.
- B2: no difference (64/118 official, p=.41 blur 0; 55/118, p=.52 blur 5.12). B1 ctx: p1 higher 9/15 (ns).
- Covariates: official has more ink (blur 5.12: 82% of frames), p1 more fragments at blur 0.
- Truth axis = ink labels (AP on supervised px, 53 frames with enough labelled px): mean AP official .907 vs p1 .921 (p1 higher in 38/53); AUROC .961 vs .967. D2 blur 0 agrees with the label-AP winner in 79% of frames (Spearman of score diff vs AP diff +0.41); D2 blur 5.12 72% (+0.25); B2 45%/60% (-0.13/+0.14, chance).
Verdict: D2 (blur 0) picks the sharper higher-resolution-scan map and agrees with the label truth axis, so it ranks a genuine model difference in the right direction (modest effect, AP gap .014; labels weak for fine differences). B1/B2 do not discriminate. Caveats: 50%-overlapping frames (effective n ~ half), p1 vs official frames share a surface so fine D2 differences may partly reflect resolution rather than model quality; D2 never saw these maps' domain.
Blind pairs (NOT judged): 48 tiles outputs/scoring_eval/T2/pairs/tiles/000..047.png (1286x640), key outputs/scoring_eval/T2/pairs_key/key.json (official side, mirror). Deviations from e3_pairs: tile rendered from the 9.6um grid (1042->640 px) with a per-side 1..99.5 percentile stretch (otherwise the p1 map is darker and gives the model away); frames chosen with decreasing minimum separation (27 non-overlapping, rest down to 521 px => some tiles overlap by up to 50%); only frames with >6% official ink.

## T4 D2 sanity with existing labels (code t4_d2.py; e2_train.py gained opt-in E2_SHUF=across; outputs/scoring_eval/T4/: t4_d2.log, set1_d2.json, set2_d2.json, xshuf.log, oof_xshuf.npz)
Set 1 (104 rating tiles, segment 20230702185753, never in D2 training; tiles are 2 cm side = 4 cm^2, D2 was trained on 1 cm frames): rebuilt from hs_core frames exactly as export_tiles.py (nulls regenerated with the key seeds); D2 (5-fold ensemble, x8 views) applied to a 3x3 grid of overlapping 1 cm sub-windows (median 9 valid windows/tile), tile score = mean or max of window logits; "whole" = whole 2 cm tile fed to the 192 px input (scale mismatch, shown as a negative control).
| blur | score | AUROC real+dup > null (83 vs 21) | Spearman human (73 real) | Spearman Fable |
|---|---|---|---|---|
| 0 | mean of windows | 0.935 | +0.49 | +0.58 |
| 0 | max | 0.936 | +0.41 | +0.56 |
| 0 | whole 2 cm tile | 0.633 | +0.06 | -0.02 |
| 0.08H | mean | 0.758 | +0.10 | +0.29 |
| 0.08H | max | 0.806 | +0.12 | +0.26 |
Reference raters: human AUROC real>null 0.983, Fable 1.000. So at the right scale (1 cm windows, blur 0) D2 separates synthetic nulls from real tiles (0.935) and correlates moderately with human/Fable 0-3 ratings (0.5-0.6) on an unseen segment; at the wrong scale (whole tile) it collapses, and the common blur 0.08H hurts on this set (these map frames are sharper than the LimeGS ones). Humans/Fable are still clearly better at real-vs-null.
Set 2 (150 LimeGS rater tiles, out-of-fold D2, blur 0): AUROC vs LimeGS label 0.983. Spearman D2 vs rating: human +0.76, Fable +0.83, Haiku +0.78 (rater AUROC vs label 0.93/0.96/0.94). Within the positive class only: +0.35/+0.40/+0.36, within negatives +0.33/+0.36/+0.34, so D2 tracks the 0-3 ratings beyond the binary label (partly legibility, partly label-correlated content).
Cleaner control: labels (and weights) permuted across ALL windows, GroupKFold by panel, same recipe: OOF AUROC vs the permuted labels 0.437 (per-fold 0.42-0.47; ~chance, slightly below), vs the TRUE labels 0.600 (somewhat above chance: a model trained on random labels still carries a weak true-label signal via the near-duplicate structure of windows/ the soft-rank input statistics; the real model gives 0.990 for contrast). Verdict: D2's 0.98-0.99 is not a leakage artifact of the CV scheme (label noise gives 0.44), though the within-panel/proxy-circularity question (held-out whole scrolls) remains as noted before.

## T3 input-null floor (code t3_null.py, t3_analyze.py; outputs/scoring_eval/T3/: maps/loc{0,3}_{real,block64,depthperm,colshift}.png, results_t3.md, contact_sheet.png, infer*.log)
Canonical model (infer_crop recipe, layers 23..85, clip 200, tile 256 stride 128, Hann, fp16) on two 4096^2 sub-crops (= one ~1 cm native frame each) of the E3 volume: loc0 = crop offset (0,0), loc3 = (8192,8192). Deviation: only 2 of 4 planned locations (GPU shared by 5+ jobs; ~15-18 min per map under contention), so n=2 frames per condition; no B1 (needs 2 cm), no per-frame stats. Nulls: block64 = shuffle of 64x64 in-plane blocks (same permutation every layer); depthperm = one random permutation of the 62 layers; colshift = independent circular depth shift per (y,x) column.
| condition | mean prob | ink>0.5 | components | D2 blur0 | D2 blur5.12 | B2 | Pearson with real map |
|---|---|---|---|---|---|---|---|
| real | .341 | .264 | 20.5 | +9.36 | +1.09 | .625 | 1 |
| block64 | .287 | .173 | 87.5 | -5.21 | -4.56 | .526 | -0.05 |
| depthperm | .191 | .037 | 75.5 | -4.98 | -3.80 | .483 | +0.20 |
| colshift | .142 | .000 | 456 | -5.75 | -3.79 | .692 | +0.02 |
(per location ink: real .230/.298; block64 .141/.205; depthperm .063/.012; colshift 0/0.)
What the model paints from nothing (contact_sheet.png, looked at; shows loc0 and loc3 rows, I inspected loc0): block-shuffled input still gives ~65-69% of the real ink fraction, as many small square-ish blobs about the 64 px block size, no strokes or lines; depth-scrambled input gives sparse fainter blobs and a few streaks (6% / 1% ink); per-column depth shift gives an essentially flat dark map (nothing above 0.5, faint tile-grid texture only; the 456 "components" are sub-threshold speckle of the rank map).
Findings: (1) the model's raw ink amount is a poor legibility proxy: in-plane block shuffle leaves ink fraction at ~2/3 of real. (2) D2 (blur 0) rejects all nulls decisively: -5.0..-5.8 vs +5.5 / +13.3 for real (all 6 null/real comparisons separated by >10 logits); with blur 5.12 also separated on average (-3.8..-4.6 vs +1.1) but real loc0 was -0.6, a much smaller margin. (3) B2 is NOT safe: colshift (blank map with sub-threshold speckle) gets B2 0.69, above real (0.625), since the rank map of near-constant noise looks like thin stroke texture; D2 does not share this failure. (4) Pearson with the real map is ~0 (0.2 for depthperm). Limits: n=2 frames, one null seed each, one model.

## Blind Fable pair judge on T2 and L3 pairs (coordinator; ratings outputs/fable_labels/pairs_T2.csv, pairs_L3.csv; judges opened only the tile PNGs)
- T2 (official 2.4um-scan map vs 1.129um-scan map, 48 pairs, 27 non-overlapping frames): judge prefers the 1.129um map in 47/48; all 27 "clearly better" calls go to it. D2 blur 0 on the same 48 frames: 38/48; judge and D2 agree on 39/48. Label AP also favours the 1.129um map (.921 vs .907). Judge, D2 and labels all point the same way; the judge is the most decisive.
- L3 (weak checkpoint ladder, 24 frames per comparison, final model main_s1200 vs X): judge prefers main_s1200 in 24/24 vs main_s80, 23/24 vs frac10, 21/24 vs main_s800, 20/24 vs half. Clear calls 7/7 and 10/10 for the first two, none for the last two. Maps are blobs; the judge's calls rest on blob cleanliness/sparsity, not letters.
- L3 same 24 frames, count preferring main_s1200 (vs X | judge | D2 blur0 | per-frame AP | judge=AP | D2=AP):
  - main_s80   | 24 | 24 | 24 | 24 | 24
  - frac10     | 23 | 16 | 20 | 19 | 12
  - main_s800  | 21 | 17 | 22 | 19 | 17
  - half       | 20 | 18 | 20 | 18 | 18

## E4 label-free selection: sweep of real inference settings vs label AP (code e4_infer.py, e4_truth.py, e4_score.py, e4_analyze.py, e4_pairs.py, e4_run*.sh, e4_post.sh; outputs/scoring_eval/E4/: results_e4.md (full tables), e4_score_vs_truth.png, maps/, truth/, scores/, pairs/, pairs_key/, judge_e4.md)
Setup. Canonical 2 um ink model on the full 12288^2 crop (not an 8192 sub-crop; stride-256 run takes ~9 min). All sweep maps at tile 256 / stride 256 (Hann + 1e-3 floor, otherwise stride-256 leaves exact-zero seam rows), plus base128 (stride 128, reproduces the E3 baseline map, r=0.99996 on a smoke crop). 24 maps: base256, base128, K1 in-plane scale {0.5,0.71,0.84,1.19,1.41,2.0}, K2 depth scale {0.5,0.75,1.5}, K3 {depth reversed, x-mirror, rot90}, K4 gain {0.6,0.8,1.25,1.6}, K5 weight noise sigma {0.04,0.1 (seeds 1,2),0.15,0.2} (pilot on 2048 crop: map corr with base 0.984/0.856/0.722/0.599 for 0.04/0.1/0.15/0.2), K7 TTA = mean of base256, mirror, rot90 maps. Scale/orientation are applied per tile (grid_sample, Gaussian pre-blur for s<1; mirror/rot90 at tile level). All run; nothing dropped (the run was slow because the GPU was shared).
Truth: label AP (pooled over supervised px; and mean over the 48/64 native 1 cm frames with >=2000 pos and neg supervised px), ink3d r. Frames are 4167 px on a 12288 crop on a stride ~1160 grid, so they overlap heavily: at most 2x2 = 4 non-overlapping frames (3 of the 4 corner frames qualify). All CIs are moving-block bootstraps (4x4-frame blocks) and the real effective sample is a handful of independent frames. Saturation guard (P>0.5 fraction >0.6 or <0.005, or std<0.02): no config tripped (k1_s2.0 has the highest ink fraction 0.39, k2_d0.5 the lowest 0.027).
Pre-registered choices (fixed before seeing results): D2 blur 0 is the primary D2 variant; truth for concordance/regret = per-frame mean AP; trivial baselines (ink fraction, component count, Laplacian variance) are taken in their best orientation (generous to them).

Truth headline. Stride matters most: base128 pooled AP 0.898 vs base256 0.866 (dAP +0.0345 frame-mean, CI [+0.022,+0.042], 45/48 frames). Within stride 256 lowering gain is BETTER than canonical (g0.6 0.882, g0.8 0.876 vs 0.866). Big drops: depth reversed 0.269, depth 0.5x 0.559, scale 2.0 0.620, scale 0.5 0.686, gain 1.6 0.748, weight noise 0.2 0.752. K5 seed noise floor at sigma 0.1: frame-mean AP 0.784 vs 0.797 (pooled .836 vs .843). Mirror/rot90 cost 0.015/0.027 frame-mean AP (pooled -0.0005/-0.022). K7 TTA vs base256: dAP -0.005 [-0.015,+0.001] (pooled +0.0006): truth cannot resolve TTA vs base256 (and TTA is far below base128, -0.039).

Per-knob tables (setting, pooled AP, frame-mean AP, ink3d r, D2 blur0/5.12, B2, B1, trivials) are in results_e4.md. Selection regret (frame-mean AP; pooled-AP version in results_e4.md):
| score | K1 | K2 | K4 | K5 | K6 | knobs with regret<=0.01 (of 5) |
|---|---|---|---|---|---|---|
| D2 blur0 | 0.0189 | 0 | 0 | 0 | 0 | 4 (pooled-AP: 5) |
| D2 blur5.12 | 0 | 0 | 0 | 0 | 0 | 5 |
| B2 blur0 | 0.265 | 0 | 0.010 | 0 | 0.0345 | 2 |
| ncomp (sign -) | 0.064 | 0 | 0 | 0 | 0 | 4 |
| lap (sign -) | 0.194 | 0.344 | 0 | 0 | 0 | 3 |
| ink fraction (sign -) | 0.194 | 0.344 | 0.044 | 0.0055 | 0.0345 | 1 |
Pairwise concordance over all 24 configs (|dAP|>=0.01, n=249 pairs): D2 blur0 0.888 [0.82,0.91], D2 blur5.12 0.940 [0.88,0.94], B2 blur0 0.763, B2 blur5.12 0.775, ncomp 0.803 [0.73,0.83], Laplacian var 0.627, ink fraction 0.538; B1 (9 ctx frames, config level) 0.90/0.89. Within-knob pairs (n=56): D2 blur0 0.929, blur5.12 0.982, ncomp 0.839. Spearman(score, frame-mean AP) over configs: D2 0 +0.86, D2 5.12 +0.94, B2 +0.61/+0.70, ncomp -0.63 (sign), B1 +0.93. Caveat: concordance is dominated by pairs with huge handicaps (ncomp, a count of speckle, gets 0.80 for free); D2 blur0 beats ncomp by 0.085 but the CIs touch.

GATE (pre-registered, D2 blur 0): concordance 0.888 >= 0.80 OK; regret <= 0.01 in 4/5 sweep knobs OK (exactly the minimum; fails K1 with 0.0189); beats every trivial baseline on concordance OK (ncomp 0.803 is the closest). => PASS, narrowly. D2 blur 5.12 passes more comfortably (0.940, 5/5), but it was not the pre-registered primary.
Where D2 is fooled / cannot see: (1) K1 scale 0.84: labels say -0.019 AP (frame-mean; -0.007 pooled, ink3d also lower) but D2 blur0 rises (+1.0, picks 0.84 as best); the blind judge is fooled the same way (below). D2 blur 5.12 is not fooled there. (2) Stride 128 vs 256: D2 blur0 correct (+1.5) but D2 blur5.12 differences small; the judge sees it trivially. (3) TTA vs base256 and mirror vs base256 (|dAP| ~0.005-0.015) are at the truth noise floor; D2 shows TTA/mirror/rot90 as worse by about 0.5-0.9 logits, labels agree in sign for mirror/rot90 on frame-mean but not pooled for mirror. (4) Lowering gain is rewarded by both D2 and labels, so D2 can find settings better than canonical at stride 256 (g0.6: D2 7.4 vs 5.2, AP +0.016): this motivates E5. Not checked: whether labels (hand-style masks, 6 letter groups) share a bias with D2, and that all comparisons are at stride 256 (seams) rather than the production stride 128.

Blind pairs (64 tiles, 16 frames x 4 comparisons: base128 vs base256 [clear degradation], base256 vs k2_d0.75 [subtle, dAP .013], base256 vs k1_s0.84 [D2 and truth disagree], k7_tta vs base256), tiles outputs/scoring_eval/E4/pairs/tiles, key in pairs_key/key.json. Per-side 1-99 percentile stretch is applied to every tile. Judge results (coordinator-run, blind) follow.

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


## E6 label-free selection on three other scrolls (public 9 um model)

Code: code/scoring_eval/e6_{infer,score,truth,analyze,pairs,contact}.py. Outputs: outputs/scoring_eval/E6/ (results_e6.md has all tables, e6_score_vs_truth.png, contact_sheet.png, pairs/tiles 000-047, key in pairs_key/key.json).

**Gate (D2 blur 0): FAIL.** Concordance 0.774 on pairs with |dAP|>=0.01 (217 pairs, need 0.80; 6-segment cluster-bootstrap CI [0.64, 0.86]); regret <= 0.01 AP in only 1/5 sweep knobs (need 4); beats every trivial baseline (ink 0.525, ncomp 0.682 sign -, Laplacian var 0.682 sign -): yes. D2 blur 5.12 also FAILS (0.668, 2/5 knobs, does not beat trivials). Secondary per-scroll target (>=0.75 each) also fails for D2_0: 0814 0.58, 0841 0.90, 0009B 0.66.

Setup: public HybridInk 9 um checkpoint on the 48 L3 frames (stride 64, Hann, 64 px context), 23 configs. Its training corpus is unverified and may include these segments. Baseline mean AP 0.589 (pooled 0.566); per scroll 0814 0.586, 0841 0.623, 0009B 0.557. K4: gain is an exact no-op (robust-MAD normalisation, max abs diff 0.0), so K4 = gamma {0.5, 0.71, 1.41, 2.0}. Nothing cut (K5 has sigma 0.04, 0.1 seeds 1 and 2, 0.15, 0.2). No config tripped the saturation guard.

Concordance (all pairs / per scroll 0814, 0841, 0009B): D2_0 0.774 / 0.58, 0.90, 0.66; D2_5.12 0.668 / 0.49, 0.88, 0.54; B2_0 0.484; B2_5.12 0.461; ink 0.525; ncomp 0.682; lapvar 0.682.

Where D2_0 is fooled (vs baseline, |dAP|>=0.01): K1 s=0.5 (dAP -0.070, D2 +2.36: D2 rewards the over-smoothed upsampled map), K2 d=0.5 (-0.056), K2 d=1.5 (-0.028), K5 sigma 0.04 (-0.019), K5 sigma 0.1 seed 2 (-0.010). Regret D2_0: K1 0.077 (picks s=0.5), K2 0.028, K4 0.013, K5 0.019, K6 0, K3 0.004, K7 0. D2 does correctly choose TTA over baseline (AP +0.052) and rejects reversed depth and heavy weight noise. Truth noise floor is large: sigma 0.1 seed 1 vs 2 differ by 0.094 AP, so K5 truth itself is noisy. Frames are 16 per scroll, 2 segments each, so the per-scroll and bootstrap numbers are weak evidence (6 clusters).

Verdict: E4's finding (D2 ranks knobs like labels) does NOT replicate on these scrolls with this model at the pre-registered bar; D2 beats trivial baselines on concordance but fails mainly by preferring blurrier, lower-resolution maps (K1 small s, K2 small d). Blind pair tiles (48, not judged): (i) base vs s0.84, (ii) base vs s0.5, (iii) base vs d0.75; some tiles contain a patterned invalid-CT region that enters the percentile stretch.

## E5 label-free tuning (code e5_driver.py, e5_analyze.py, e5_pairs.py, e5_run.sh; outputs/scoring_eval/E5/: results_e5.md, e5_summary.png, stageA.json, stageC_pick.json, maps/, scores/, truth/, pairs/, pairs_key/)
Pre-registered pipeline, run unchanged: Stage A (stride 256, gains 0.3/0.4/0.5 added to existing 0.6..1.6, D2 on all 64 frames): g* (D2 blur0) = 0.5 (interior, no 0.2 extension needed), g** (blur5.12) = 0.3. Stage B (stride 128): (a) gain 0.5, (b) gain 0.5 + scale 0.84, (c) gain 0.3. Stage C pick (D2 blur0, over base128 + a,b,c) = (b) gain 0.5 + scale 0.84 (D2 9.14 vs a 8.72, c 7.92, base128 6.80); blur-5.12 pick = (a). Truth computed only after the pick.
| config (stride 128) | D2 blur0 | D2 blur5.12 | AP pooled | AP frame-mean | ink3d r | dAP pooled vs base128 | dAP frame-mean [block-bootstrap CI] |
|---|---|---|---|---|---|---|---|
| base128 | 6.80 | 1.38 | 0.8979 | 0.8521 | 0.5321 | 0 | 0 |
| (a) gain 0.5 (blur-5.12 pick) | 8.72 | 1.88 | 0.9139 | 0.8659 | 0.5274 | +0.0160 | +0.0138 [+0.0066,+0.0256] |
| (b) gain 0.5, scale 0.84 (D2 blur0 PICK) | 9.14 | 1.72 | 0.9021 | 0.8453 | 0.5125 | +0.0042 | -0.0067 [-0.0173,+0.0050] |
| (c) gain 0.3 | 7.92 | 1.85 | 0.9074 | 0.8583 | 0.5099 | +0.0095 | +0.0062 [-0.0050,+0.0224] |
GATE: NEUTRAL for the pre-registered D2 blur0 pick (pooled dAP +0.0042 < +0.005, frame-mean CI includes 0; not below base128 -0.005, so not FAIL). The blur-5.12 pick (a) would have PASSED (+0.016 pooled, CI excludes 0), but it is not the pre-registered primary. Regret of the D2-blur0 pick vs label-best stride-128 config (a): 0.0118 pooled AP. The failure is the scale-0.84 add-on that D2 blur0 liked in E4 and labels (frame-mean, ink3d) dislike again: the gain change alone gave a real gain, scale 0.84 cancels most of it.
Gain curve (stride 256; mean D2 blur0 / pooled AP): 0.3 6.97/.8735, 0.4 7.36/.8803, 0.5 7.49/.8823, 0.6 7.41/.8819, 0.8 6.82/.8756, 1.0 5.48/.8659, 1.25 3.49/.8438, 1.6 -1.64/.7481. D2 blur0 and pooled AP peak at the same gain (0.5); D2 blur5.12 peaks at the edge (0.3, monotone), pooled AP and frame-mean AP at 0.5, ink3d r at 0.6. Net: label-free D2 found a real improvement over the canonical default (gain 0.5 at stride 128: +0.016 AP), but with the pre-registered selection rule the extra scale step was a mistake, so the end-to-end result is neutral. Caveat: one crop / one segment, labels cover ~6 letter groups, effective sample a few independent frames.
Blind pairs for judge: 32 tiles (16 base128 vs pick (b), 16 (a) vs (b)), all stride 128, outputs/scoring_eval/E5/pairs/tiles, key outputs/scoring_eval/E5/pairs_key/key.json. Judge pending (coordinator).

## Coordinator addenda (T1 depth shift per frame; E6 blind judge and post hoc)

### T1 addendum: +12-layer depth shift, frame by frame (maps: E4 base128 vs E3 pred_zshift12, both stride 128)

Pooled label AP is flat (0.8979 unshifted, 0.8968 shifted), but that is an average of frames that gain and frames that lose.
48 of 64 one-centimetre frames have enough labels (they overlap heavily, so the effective sample is a handful of independent frames).

- dAP (shifted minus unshifted): mean -0.003, SD 0.025, range -0.051 to +0.035. Shift better in 23 frames, worse in 25. With |dAP| >= 0.03: better in 2, worse in 10.
- D2 follows the per-frame label change: Spearman(dD2, dAP) = +0.67 (blur 0) and +0.70 (blur 5.12). Sign agreement with labels: 27/36 at |dAP| >= 0.01, 23/27 at >= 0.02, 10/12 at >= 0.03 (blur 0).
- Blind Fable judge (E3 pairs, 32 shifted-vs-unshifted): prefers unshifted in 19/32; agrees with labels in 14/19 frames with |dAP| >= 0.01.

Reading: the earlier "different, not worse" holds only for the pooled number. Locally a 12-layer shift moves AP by up to 0.05 either way (the joint-unroll window R0 lost 0.037), and D2 identifies which frames gained and which lost. Code: code/scoring_eval/addenda/zshift_{frames,cmp,d2}.py; data T1/zshift_frames.json, T1/zshift_d2.json.

### E6 blind Fable pair judge (48 pairs, 2 judges x 24; ratings in outputs/fable_labels/pairs_E6.csv)

Agreement is with per-frame label AP on the same frame. 10 of 48 calls were coin flips, 6 were "clearly"; the judge chose left in 22 of 48 (no side lean this time).

| pair (A vs B) | mean AP A / B | judge prefers A | labels prefer A | D2 blur 0 prefers A | judge agrees with labels (all; abs dAP >= 0.03) | D2 agrees with labels (all; >= 0.03) |
|---|---|---|---|---|---|---|
| base vs k1_s0.84 | 0.589 / 0.596 | 5/16 | 7/16 | 1/16 | 12/16; 11/15 | 10/16; 9/15 |
| base vs k1_s0.5 | 0.589 / 0.519 | 8/16 | 9/16 | 0/16 | 11/16; 11/15 | 7/16; 6/15 |
| base vs k2_d0.75 | 0.589 / 0.584 | 8/16 | 5/16 | 8/16 | 11/16; 4/8 | 9/16; 5/8 |
| all | | 21/48 | 21/48 | 9/48 | 34/48; 26/38 | 26/48; 20/38 |

Notes.
- In this low-legibility test bed the blind judge agrees with labels more often than D2 does (34/48 vs 26/48), the reverse of the near-tie on Scroll 1 (E4: 32/46 vs 33/46).
- D2's miss on in-plane scale is a systematic bias, not noise: it prefers the downscaled (smoother) map in 16/16 frames at scale 0.5 and 15/16 at scale 0.84. The judge does not share it (8/16 and 11/16), and its notes describe the smooth half as "oversized shapeless blobs or smears".
- Per-frame label AP here rests on a few sparsely painted letters per frame, so single-frame truth is itself noisy; the table should be read at the level of the totals.

### E6 post hoc (not pre-registered): agreement with labels vs how legible the baseline map is (code/scoring_eval/addenda/e6_posthoc.py)

```
configs 23 frames 48
per scroll: mean baseline D2 / mean baseline AP / concordance
  0814: D2 -4.51  AP 0.586  concordance 0.581 (222)  frames with base D2>0: 0/16
  0841: D2 -3.77  AP 0.623  concordance 0.902 (234)  frames with base D2>0: 0/16
  0009B: D2 -4.32  AP 0.557  concordance 0.658 (225)  frames with base D2>0: 0/16
frames split by baseline D2 (thirds of 16):
  top: base D2 -3.18 (range -4.10..-1.58), base AP 0.637, concordance 0.804 (230); at |dAP|>=0.03: 0.841 (176); scrolls {np.str_('0009B'): np.int64(3), np.str_('0814'): np.int64(4), np.str_('0841'): np.int64(9)}
  middle: base D2 -4.41 (range -4.69..-4.12), base AP 0.568, concordance 0.718 (220); at |dAP|>=0.03: 0.745 (161); scrolls {np.str_('0009B'): np.int64(8), np.str_('0814'): np.int64(4), np.str_('0841'): np.int64(4)}
  bottom: base D2 -5.02 (range -5.52..-4.69), base AP 0.560, concordance 0.547 (223); at |dAP|>=0.03: 0.531 (160); scrolls {np.str_('0009B'): np.int64(5), np.str_('0814'): np.int64(8), np.str_('0841'): np.int64(3)}
frames split by baseline AP (thirds):
  top: base AP 0.693, base D2 -3.78, concordance 0.779 (231)
  middle: base AP 0.583, base D2 -4.36, concordance 0.766 (222)
  bottom: base AP 0.490, base D2 -4.47, concordance 0.694 (209)
all frames, |dAP|>=0.01: 0.774 (217)
all frames, |dAP|>=0.02: 0.793 (188)
all frames, |dAP|>=0.03: 0.813 (166)
all frames, |dAP|>=0.05: 0.840 (125)
per-frame Spearman(D2, AP) over configs: mean 0.30; frames with base D2>-3: 0.64 (n=4); base D2<=-3: 0.27 (n=44); corr(rho, base D2) = 0.37
```

Reading: no frame in this test bed has a baseline D2 above 0 (range -5.5 to -1.6; the Scroll 1 baseline in E4 averaged +5 to +7). Concordance with labels rises with baseline D2: 0.55 in the bottom third of frames, 0.72 in the middle, 0.80 in the top third. Where the map is illegible blobs, D2 is at chance and prefers smoother maps (scale 0.5). This is one data set, post hoc.

### E4 addendum: is the scale-0.84 deficit a stroke-edge artefact of pixel labels? (code/scoring_eval/addenda/band_ap.py, E4/band_ap.json)

Label AP recomputed with supervised pixels within k px of a label boundary ignored (median label pixel is 63 px from a boundary; k = 48 drops 21% of supervised pixels).

| map | k=0 | k=8 | k=16 | k=32 | k=48 |
|---|---|---|---|---|---|
| base256 | 0.8659 | 0.8877 | 0.9055 | 0.9331 | 0.9494 |
| k1_s0.84 | 0.8594 | 0.8807 | 0.8981 | 0.9252 | 0.9426 |
| k4_g0.6 | 0.8819 | 0.9037 | 0.9213 | 0.9478 | 0.9631 |
| base128 | 0.8979 | 0.9170 | 0.9317 | 0.9529 | 0.9656 |

Per-frame mean dAP of k1_s0.84 vs base256: -0.019 (base better in 35/48 frames) at k=0, -0.025 (37/48) at k=48. The deficit does not shrink away from stroke edges, so it is not an edge-placement artefact: by the labels, scale 0.84 finds the strokes slightly less well, and both D2 blur 0 and the blind judge prefer it anyway. Residual caveat: the labels were drawn with model predictions at native scale as a guide, which may favour the default.

### E5 blind Fable pair judge (32 pairs, one judge, all maps stride 128 so no seam confound; ratings in outputs/fable_labels/pairs_E5.csv)

Histogram 0:1, 1:9, 2:15, 3:7; 2 coin flips. Agreement is with per-frame label AP on the same frame.

| pair (A vs B) | judge prefers A (all; clear calls) | labels prefer A | D2 blur 0 prefers A | D2 blur 5.12 prefers A | judge agrees with labels (all; abs dAP >= 0.01) | D2 blur 0 agrees | D2 blur 5.12 agrees |
|---|---|---|---|---|---|---|---|
| gain 0.5 vs gain 0.5 + scale 0.84 | 1/16; 0/2 | 15/16 | 6/16 | 9/16 | 2/16; 1/13 | 7/16; 6/13 | 8/16; 6/13 |
| base128 vs gain 0.5 + scale 0.84 | 2/16; 0/6 | 9/16 | 4/16 | 4/16 | 7/16; 6/12 | 11/16; 8/12 | 7/16; 5/12 |

Notes.
- With seams removed, the judge prefers the scale-0.84 map even more strongly than D2 does: 15 of 16 against the same gain without scaling, while labels prefer the unscaled map in 15 of 16 frames (pooled AP 0.914 vs 0.902, ink3d r 0.527 vs 0.513).
- The judge's stated reason is cosmetic: "the same letter structure, with one half smoother and cleaner and the other carrying more speckle dots, small square blocks, grid texture, or ragged strokes". The coordinator looked at one pair (tile 000): same strokes in both halves, small differences in smoothness.
- So scale 0.84 is a case where pixel-label AP and perceived legibility point in opposite directions by small amounts. The E4 edge-tolerance check says the AP deficit is not at stroke edges. Which is "right" is not settled without a human rating; the stake is about 0.012 AP.

## HW: does starting the scorer from the handwriting (Greek letter) model help? (coordinator; code/scoring_eval/hw/{hw_cache,hw_model,hw_train,hw_score,hw_analyze}.py; outputs/scoring_eval/HW/: results_hw.md, <arm>/{fold*.pt,oof.npz,scores.npz,train.log}, cache_e{4,5,6}.npz)
Question from the user: the scorer was meant to use the handwriting model as a base; D2 starts from random weights. Not pre-registered; one training run per arm.
Arms (same 678 labelled windows, same E2 recipe: 5-fold GroupKFold by panel, 40 epochs, rot360/flip/zoom, 8-view logit; blur 0; scored on cached rank maps identical across arms):
- R192 = existing D2. R384 = random init, input upsampled x2 (resolution control).
- H384 = ResNet-18 initialised from the letter classifier (one checkpoint per fold: A_plain, B_curriculum, C_realbg, I_realbg_hn, FC_realbg), input x2 so a letter is ~128 px as in letter training, letter-model preprocessing kept, lr 1e-3. H384lo = same, lr 1e-4. H384fz = letter backbone frozen, new linear head only.
Check of the re-implementation: R192 reproduces the reported E4 (0.888 on 249 pairs, K1 regret 0.0189, 4/5 knobs) and E6 (0.774 on 217 pairs, 1/5 knobs, per scroll 0.58/0.90/0.66) numbers exactly.

## Held-out-panel AUROC, 678 labelled windows
| arm | AUROC |
|---|---|
| R192 | 0.9900 |
| R384 | 0.9870 |
| H384 | 0.9905 |
| H384lo | 0.9925 |
| H384fz | 0.9380 |

## E4, Scroll 1 sweep (24 settings, 48 frames). Gate: concordance >= 0.80 and regret <= 0.01 in >= 4 of 5 knobs
| arm | concordance (pairs) | regret K1 scale | regret K2 depth | regret K4 gain | regret K5 weight noise | regret K6 stride | knobs <= 0.01 | K1 pick | score: s0.84 minus base256 (labels: -0.0189 AP) |
|---|---|---|---|---|---|---|---|---|---|
| R192 | 0.888 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +0.996 |
| R384 | 0.884 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +0.988 |
| H384 | 0.880 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +1.329 |
| H384lo | 0.900 (249) | 0.0189 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.84 | +1.077 |
| H384fz | 0.819 (249) | 0.1939 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/5 | k1_s0.5 | +0.064 |

## E5, the scale 0.84 question (stride 128, 48 frames). Labels prefer the unscaled gain-0.5 map in 43/48 frames (mean AP 0.8659 vs 0.8453); gain 0.5 beats default in 33/48
| arm | frames preferring unscaled | mean score unscaled / scaled | frames preferring gain 0.5 over default | pick among stride-128 maps | regret of pick |
|---|---|---|---|---|---|
| R192 | 16/48 | 8.83 / 9.48 | 36/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |
| R384 | 18/48 | 8.43 / 8.70 | 37/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |
| H384 | 15/48 | 10.12 / 10.83 | 39/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |
| H384lo | 19/48 | 6.94 / 6.92 | 39/48 | custom:gain=0.5,stride=128 | 0.0000 |
| H384fz | 7/48 | 1.74 / 1.99 | 33/48 | custom:gain=0.5,stride=128,scale=0.84 | 0.0206 |

## E6, three other scrolls (23 settings, 48 frames; maps are blobs). Same gate
| arm | concordance (pairs) | regret K1 scale | regret K2 depth | regret K4 gamma | regret K5 weight noise | regret K6 stride | knobs <= 0.01 | 0814 / 0841 / 0009B | frames preferring s0.5 over base (labels: 17/48) | s0.84 over base (labels: 27/48) | mean base score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R192 | 0.774 (217) | 0.0770 | 0.0281 | 0.0126 | 0.0185 | 0.0000 | 1/5 | 0.58 / 0.90 / 0.66 | 47/48 | 39/48 | -4.20 |
| R384 | 0.765 (217) | 0.0770 | 0.0281 | 0.0126 | 0.0185 | 0.0000 | 1/5 | 0.59 / 0.86 / 0.68 | 48/48 | 38/48 | -3.84 |
| H384 | 0.682 (217) | 0.0770 | 0.0281 | 0.0000 | 0.0185 | 0.0000 | 2/5 | 0.56 / 0.75 / 0.60 | 47/48 | 32/48 | -6.09 |
| H384lo | 0.802 (217) | 0.0770 | 0.0000 | 0.0126 | 0.0000 | 0.0000 | 3/5 | 0.65 / 0.89 / 0.68 | 47/48 | 33/48 | -6.30 |
| H384fz | 0.760 (217) | 0.0770 | 0.0000 | 0.0126 | 0.0000 | 0.0000 | 3/5 | 0.64 / 0.80 / 0.64 | 48/48 | 45/48 | +0.57 |

Reading:
- Fine-tuned arms are indistinguishable from D2 at this sample size. H384lo is nominally best on all three checks (E4 0.900, E6 0.802, the only arm whose E5 stride-128 pick is the unscaled map), but H384 (same start, lr 1e-3) is nominally worst of the fine-tuned arms (0.880 / 0.682), and the earlier bootstrap CIs for D2 are [0.82, 0.91] (E4) and [0.64, 0.86] (E6). No arm passes the E6 gate (best 3/5 knobs).
- The scale/smoothness bias is unchanged in every arm: all pick scale 0.84 (or 0.5) in E4 K1; on E6 all prefer the half-scale map in 47-48 of 48 frames (labels: 17); in E5 the best arm prefers the unscaled map in 19/48 frames (labels: 43) and its "correct" pick rests on a mean difference of 0.02 logit. So the bias comes from the training labels (text vs no-text windows), not from the starting weights.
- The frozen letter features carry real signal (0.938 held-out AUROC, vs 0.60-0.67 for the old top-10-detection rating A1 built on the same model; E4 0.819, E6 0.760) but have the strongest scale bias (picks scale 0.5 on Scroll 1, regret 0.19 AP; prefers the scaled E5 map in 41/48 frames).
