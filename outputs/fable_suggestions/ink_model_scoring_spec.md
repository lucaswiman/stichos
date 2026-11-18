# Spec: a legibility score for rating and selecting ink-detection models

Status: design only. Nothing here was run. Numbers marked "measured" come from `outputs/hs_v2/limegs_tables.md`, `limegs_A1_flip.md`, `judge_table.md` and the rater study. Supersedes sections 2A, 4 and 7 of `handwriting_score_spec.md` where they conflict.

## 0. Recommendation

1. **Change the question.** The work so far validated "does this window contain text?" across windows of one model. Rating models needs "is model A's map of *this* window more legible than model B's?". That within-window sensitivity is untested, and it is the first thing to test.
2. **Three roles, kept separate.**
   - *Selector* (cheap, dense, used in loops): B1+B2 (`HS_Bonly`, measured AUROC 0.886), later averaged with a small in-domain learned model D2 if it passes its gate.
   - *Judge* (held out, never in a loop): pairwise LLM comparison of the two models' crops of the same window, plus a short human audit.
   - *Truth* (where it exists): pixel labels on held-out Studio datasets; agreement with the official map on Scroll 1.
3. **Drop the letter classifier from the score.** Measured: A1 gives 0.60 to 0.67 in every variant, lowers B1+B2 when added, and scores mirrored windows as well as upright ones. On real maps it is a stroke-blob detector. It gets one bounded retry (section 5) and otherwise stays out.
4. **Score models relative to nulls on both sides of the model**: scrambled outputs (existing N3a/N5a) and scrambled *inputs* (new). A model that paints letter-like strokes from noise gains on both, and gets no credit.
5. **Never backpropagate through any of this.** Selection only, with a logged budget of judge consultations.

## 1. What the measurements say

| Finding (measured) | Consequence |
|---|---|
| B1+B2 0.886 on 678 windows; 0.87 to 0.91 within ink-fraction terciles | Usable selector now; not an ink-amount proxy |
| Raw B1 (0.875) beats its null-relative `zmin` (0.822) | Null-relative z adds noise at K=10. Use raw signals with common random numbers for paired comparisons; keep z for evidence claims |
| Fable 0.960, Haiku 0.936, human 0.927, Terra 0.897, Luna 0.806 | Haiku is a cheap bulk rater at human level; Fable is the judge. Luna is not usable |
| A1 0.60 to 0.67; mirrored 0.63 vs upright 0.61 | Letter identity is not being read on real maps. Orientation was never the bottleneck; the domain gap is |
| LimeGS negatives are weak (implied, heuristic fibre) | Absolute AUROC above about 0.93 is not interpretable on this set. Paired model-comparison tests do not depend on it |

## 2. The score

### 2.1 Frame protocol (unchanged from HS v1)
- Working resolution: area-resample so letter height H = 64 px (about 52 µm). This removes any sharpness advantage below 50 µm.
- Frames: 1 cm native window for B2 and D2; the 2 cm context centred on it for B1.
- Both models are scored on identical boxes, with the mask set to the intersection of their valid masks.

### 2.2 Selector signals
- **B1, B2:** as in `code/handwriting_score/hs_core.py`, on rank-binarised maps.
- **D2 (new, gated by E2):** ResNet-18 on the soft rank map of the 1 cm window, trained on LimeGS labels, output P(legible). Trained with random rotation and flips; at test time the logit is averaged over the 8 flips and quarter-turns.
- **Frame score:** `s = mean(pct(B1_2cm), pct(B2_1cm))`, adding `pct(D2)` once gated. `pct` is the percentile within the fixed 678-window LimeGS reference distribution, so the units stay stable across models and scrolls.

### 2.3 Invariances, by construction
| Change to the map | Mechanism |
|---|---|
| Mirror, 90° turns | B2 uses only stroke-width and orientation-entropy statistics. B1 maximises over line angle in [0°, 180°), and a mirror maps φ to 180° − φ. D2 averages over the 8 views. Exact |
| Any rotation | B1 angle search; D2 rotation augmentation. Approximate; tolerance tested in E1 |
| Any monotone intensity change (gamma, sharper sigmoid, rescaling) | Rank binarisation at fixed ink quantiles q in {0.10, 0.18, 0.28}. Exact, except for ties |
| Sharpness above the working pitch | Report scores at a common extra blur of 0, 0.08 H and 0.15 H; a win must hold at all three |

- **Known hazard, saturation:** a hard-thresholded map with ink fraction below q has ties, and `rank_maps` breaks them with random jitter, filling the frame with noise pixels. Fix if E1 confirms it: cap q at the fraction of pixels above a small floor.
- **Segment-level quantiles:** for model comparison, set the q thresholds once per segment and model, not per frame. Blank frames then stay blank and a model is not forced to show 18% ink everywhere. Per-frame quantiles remain for triage. E1 compares the two.

### 2.4 Comparing two models on one segment
- **Paired statistic:** `d_i = s_A(i) − s_B(i)` per frame. Report the mean, the win fraction and a sign test, with a block bootstrap over non-overlapping 2 cm cells.
- **Where it matters:** also report the mean of `d_i` over frames in the top third of `max(s_A, s_B)`. Blank papyrus should not dilute the comparison.
- **Null-relative version:** z against N3a and N5a with K = 20 and the same seeds for both models.
- **Input-null floor (new):** run each model on a scrambled CT input (xy blocks of 512 px permuted, same permutation for both models) and on a known-blank area. Report `s(real) − s(input null)`. This is the number that goes in a claim.
- **Covariate trip-wires:** ink fraction, median stroke width / H, component count. A winner that moves any of these by more than 2 SD of the between-frame spread is flagged for audit.
- **Stability axis, reported separately:** IoU at q = 0.18 between the prediction and the un-flipped prediction of the flipped volume. Real ink is equivariant; invented strokes less so.

### 2.5 Judge: pairwise LLM comparison
- Show model A's and B's crop of the same window side by side, both tone-mapped through the same rank-based curve.
- Randomise left/right, and apply the same random mirror to both crops. Ask: left, right or tie, plus best reading.
- Run each pair in both orders; discard order-inconsistent answers.
- Fable or a human judges. Haiku labels may train D2, so Haiku is not a judge once D2 is in the selector.
- For more than two models, fit Bradley-Terry.
- Pairwise forced choice is more sensitive than the 0 to 3 rubric and removes the absolute-calibration problem.

## 3. Using it as a selection signal without Goodharting

- **No gradients.** Use the selector only to choose among checkpoints, hyperparameters and label sets.
- **Split frames up front.** Fix a 50/50 split of spatial blocks into selection and audit frames per segment. The judge sees audit frames only.
- **Acceptance rule.** A selector win is accepted only if (a) the judge prefers the same model on audit frames, (b) the input-null floor did not rise, (c) truth metrics, where they exist, did not regress beyond noise, and (d) no covariate trip-wire fired unexamined.
- **Contact-sheet audit each round.** The 20 windows with the largest gain and the 20 with the largest loss, shown to a person. About two minutes.
- **Budget the judge.** One consultation per selection round, logged. Many looks turn the judge into a selector.
- **Independent signals.** B1/B2 are analytic, D2 is learned from human and Haiku labels, the judge is a different model family plus a person. Disagreement between them is the alarm.
- **What the score cannot see.** It measures text-likeness, not truth. Only the input-null floor, the stability axis and held-out labels address hallucination.

## 4. Validation ladder

| Rung | Data | Convincing result | Cost |
|---|---|---|---|
| L0 invariance | LimeGS frames, transformed | Exact under flips, quarter-turns and monotone maps; small under 17° rotation | minutes, CPU |
| L1 map-space dose-response | Official Scroll 1 map, degraded after the fact | Score falls monotonically with degradation and does not rise under cosmetic edits | minutes, CPU |
| L2 real model ladder, Scroll 1 | Canonical model with input handicaps on the 2.4 µm crop | Score orders the ladder, and agrees with the judge and with correlation to the official map | 17 min GPU per level |
| L3 checkpoint ladder with labels, other scrolls | Studio ResUNet short runs on `data/studio-training-data`; held-out `labels.npy` | Spearman of score vs held-out AP at least 0.8 across checkpoints and label-set arms | about 20 min per arm |
| L4 unread scroll | No truth | Selector, judge and a 40-pair human audit agree; input-null floor flat | per decision |

- L2 has only one checkpoint (`r152_3ddec_v2_l5_epoch13.ckpt`), so quality is varied by handicapping the input, not by training time.
- L3 frames are about 1 cm, so B1 is undefined there. L3 tests B2, D2 and the judge only.
- L3 is also the comparison `suggestions.md` item 1 asks for (his labels vs automatic label sets).

## 5. The letter classifier

- **Verdict:** out of the selector and out of the acceptance rule. Rating ink models does not need letter identity.
- **Its only unique value** is as evidence of identity for anti-hallucination claims and, eventually, reading.
- **If retried, fix the domain, not the orientation:**
  1. *Learned forward model.* Skeletonise real ink maps, train a small U-Net to map skeleton to real map (self-supervised, no labels), then render HomerComp glyph skeletons through it. This learns thick, touching, blobby strokes from the real domain.
  2. *Real pseudo-labels.* Have Fable box and read letters on the official Scroll 1 map; keep boxes where two passes agree; fine-tune on those plus the 60 hand labels.
  3. *Handedness.* Keep orientation-specific models. Decide one global handedness bit per segment by vote over frames, and repeat the search on nulls. Do not train mirror invariance; measured cost was 0.90 to 0.73-0.78 upright accuracy.
- **Gate (one attempt, about an hour):** LimeGS AUROC at least 0.80, and upright beats mirrored by at least 0.05 AUROC on real windows. Below that, stop.

## 6. Experiment plan

Conventions: run with `.venv/bin/python -I`; new code in `code/hs_v3/`, outputs in `outputs/hs_v3/`; import `hs_core.py` read-only. Each experiment ends with a one-table `results.md`.

### E1. Invariance, cosmetic robustness and dose-response (CPU, about 20 min)
- **Input:** `outputs/hs_v2/limegs_frames.npz` (`Pn`, `Mn`, `Pc`, `Mc`, `label`) and `outputs/hs_v2/limegs_B.pkl` for the reference distribution. Take 60 positives and 60 negatives with `Mc.mean() >= 0.8`, seed 0.
- **Compute** raw `B1` on the context frame and raw `B2` on the native frame, exactly as `code/hs_v2/limegs_B.py::sig` does, and `s` from section 2.2, for each transform below. Apply every geometric transform to map and mask together.
  - *G:* hflip, vflip, rot90, rot180, transpose, rotate 17°.
  - *C, monotone:* gamma 0.5, gamma 2, `sigmoid(12(P − 0.5))`, P × 0.5.
  - *C, not monotone:* unsharp mask (amount 1, σ = 2 px), hard threshold at 0.5, 1 px erosion, 1 px dilation.
  - *D:* blend with an N5a draw, `max((1 − α)P, α·null)` for α in {0.25, 0.5, 0.75, 1}; Gaussian blur σ in {3, 6, 13} px; smooth additive noise (σ = 6 px field) at amplitude {0.1, 0.2, 0.4}; drop 25% and 50% of the connected components of the top-28% map.
- **Also:** null-relative `zmin` (K = 10, seed `1000 + i`) for identity, hflip, gamma 2, hard threshold, blur 6 and α = 0.5 only.
- **Report per transform:** median |Δs| in units of the between-frame SD, mean paired Δs, AUROC of positives vs negatives.

| Check | Go | No-go action |
|---|---|---|
| G, flips and quarter-turns | median \|Δs\| ≤ 0.1 SD; AUROC within 0.01 | Bug; fix before anything else |
| G, 17° | ≤ 0.25 SD | Widen B1 angle refinement |
| C, monotone | \|Δ raw\| < 1e-4 | Tie handling bug |
| C, not monotone | mean Δs under a quarter of the α = 0.25 effect; AUROC within 0.02 | Apply the saturation cap and the common-blur rule from 2.3, rerun |
| D | On positives: monotone in α for ≥ 80% of frames; α = 0 beats α = 0.25 with sign-test p < 0.01; blur and noise ladders monotone in the mean | Selector lacks within-window sensitivity. Skip to the pairwise judge and E2 |

### E2. D2, the rotation- and mirror-invariant in-domain legibility model (GPU, about 30 min)
- **Data:** the 678 native frames, labels and weights from `data/limegs_labels/train_labels.jsonl`; panel ids from `outputs/hs_v2/limegs_key/all_windows.json`.
- **Split:** 5-fold `GroupKFold` by panel (16 panels), so overlapping windows never straddle folds.
- **Input:** soft rank map `S` from `hs_core.rank_maps`, one channel, invalid pixels 0, resized to 192 px.
- **Model:** torchvision ResNet-18 with a 1-channel stem, random init (no downloads). AdamW 1e-3, 40 epochs, weighted BCE. Augment with random rotation over 360°, flips, and scale 0.8 to 1.
- **Arms:** (a) labels only; (b) plus N3a and N5a draws of training positives as extra negatives.
- **Test:** logit averaged over the 8 views. Out-of-fold AUROC on all 678, on the 150 rater tiles, within ink terciles, against implied and fibre negatives separately, and rank-averaged with `HS_Bonly`. Then rerun the E1 battery on D2.
- **Go:** out-of-fold AUROC ≥ 0.92, rank average with `HS_Bonly` ≥ 0.93, worst tercile ≥ 0.85, and the E1 "D" checks pass. Then `s` includes D2.
- **Kill:** AUROC < 0.88 or it fails the cosmetic checks. Keep the selector as B1+B2 alone.

### E3. Real model ladder on Scroll 1 (GPU, 17 min per level; go/no-go after the first)
- **Baseline (already exists):** `outputs/pred_20230702185753_big_y3584_x14336_12288.png` from `data/crop_20230702185753_big/vol_y3584_x14336_12288.npy` (109 layers, 12288², 2.4 µm). The exact command is in `REPRODUCE.md`.
- **Harness:** copy `code/infer_crop.py` to `code/hs_v3/infer_handicap.py`; add `--noise SIGMA` (Gaussian noise on the 0 to 200 input scale, fixed seed) and `--zshift N` (offset the 62-layer window; baseline is layers 23 to 85, so the slack is ±23).
- **Levels, in this order:** noise 40; noise 20; zshift +12. Run in the background, one at a time.
- **Frames:** letter height is 1400 px at 2.4 µm, so resample by 64/1400. Cut 2 cm context frames at 5 mm stride (9 frames) and 1 cm native frames at 2.5 mm stride (64 frames).
- **Truth proxy:** Pearson correlation with the official map on the same crop (`code/compare_big.py`). If it does not fall for a level, that level is not a handicap; use a stronger one.
- **Judge:** 32 native frames, baseline vs handicapped, per section 2.5, using Haiku agents (D2 is not yet in use).
- **Go after noise 40:** baseline wins on `s` in ≥ 8 of 9 context frames and ≥ 75% of native frames (B2, and D2 if gated); the judge prefers baseline in ≥ 80% of consistent pairs; per-frame sign agreement between selector and judge ≥ 75%.
- **Go after all levels:** mean `s` orders baseline > noise 20 > noise 40, matching the truth proxy.
- **No-go:** the selector cannot rank an obviously worse model. Fall back to the judge as the only rating method and treat B1+B2 as triage.
- **Caveat:** 9 overlapping context frames is thin. If the result is ambiguous, fetch a second crop before changing the score.

### Later, in order
- **E4** (30 min): calibrate the judge. 40 pairs from E3 rated by the user; require ≥ 85% agreement with Fable, and mirrored-pair answers consistent ≥ 90%.
- **E5** (20 min): input-null floor for the canonical model (512 px block-shuffled CT, 6144 crop, 4 min inference). Expect `s` near the N3a level.
- **E6** (about 20 min per arm): L3 checkpoint ladder on Studio data, score vs held-out AP.
- **E7** (1 h, optional): the letter-classifier retry under the gate in section 5.
- **E8:** first real use, one selection decision under the acceptance rule in section 3.
