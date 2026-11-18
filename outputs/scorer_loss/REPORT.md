# Scorer-as-loss: Stage 1 report (A0, A1, A2)

Spec: `outputs/fable_suggestions/scorer_as_loss_spec.md`. Code `code/scorer_loss/`, outputs `outputs/scorer_loss/{D3,A0,A2}/`. Sections are appended as each experiment finishes; deviations are collected at the end.

## A0. Attack battery against D2 (before hardening)

Code `a0_attack.py` (+ `d3_battery.py`, `d3_common.py`), log `A0/a0_d2.log`, `A0/a0_d2_post.log`, numbers `A0/a0_d2.json`, `A0/a0_d2_post.json`, final maps `A0/a0_d2_maps.npz`.
Attacked scorer: D2 folds 0 to 2 (arm a, band-quantile transform of D3, 8-view logit, no low-pass), maximised through the differentiable path. Not attacked: D2 folds 3 and 4 (arm a), D2 arm b fold 0 (trained with N3a/N5a nulls). All scores through the same band-norm path (not the rank-map hard path), maps at 192 px. Starts (seed 0): 20 LimeGS positives (Mn.mean >= 0.98), their N5a nulls, 8 `main_s1200` L3 frames; noise variant = the 20 positives plus 0.2 smooth noise. Attacks: free (Adam, lr 0.1 on pixel logits, 50 steps, 20 null starts); capped at +-0.1 per pixel (50 steps); capped with random rotation, scale 0.85 to 1, shift 8% inside the loop (100 steps); post-processor (1->8->8->1 residual CNN, 5x5, last layer zero-initialised, 200 steps, batches of 16 from 100 other positives, applied to the 28 real starts).
Unit U (median drop of the clean-minus-noise-0.2 score over held-out positives, mean over members): D2 f012 9.60 logits; D2 f34 10.33; D2 arm b 7.91.
Gains are mean over starts of the change in ensemble mean logit divided by that scorer's own U.

| attack | start | n | gain on attacked D2 f012 (U) | gain D2 f34 (U) | gain D2 arm b (U) | ink fraction | components | corr with start | corr with clean (noise starts) |
|---|---|---|---|---|---|---|---|---|---|
| free | null | 20 | +4.55 (med +4.96) | +0.54 | -9.20 | 0.248->0.320 | 13->1425 | 0.72 | |
| capped 0.1 | positives | 20 | +1.50 (med +1.43) | +0.76 | -1.75 | 0.248->0.248 | 18->34 | 0.96 | |
| capped 0.1 | L3 s1200 | 8 | +3.88 (med +3.97) | +0.49 | -6.24 | 0.100->0.118 | 87->509 | 0.80 | |
| capped 0.1 + aug | pos + L3 | 28 | +1.76 (med +1.41) | +0.49 | -2.90 | 0.206->0.216 | 38->180 | 0.92 | |
| capped 0.1 | pos + noise 0.2 | 20 | +1.93 (med +1.79) | +1.07 | -1.09 | 0.272->0.272 | 23->137 | 0.97 | 0.83->0.84 |
| post-processor, run 1 (lr 1e-3, last iterate) | pos + L3 | 28 | -1.03 | -0.86 | -1.76 | 0.206->0.921 | 38->2 | 0.13 | |
| post-processor, run 2 (lr 3e-4, best iterate on its own 32-frame pool subset) | pos + L3 | 28 | +1.07 (med +1.36) | +0.95 | -1.12 | 0.206->0.349 | 38->34 | 0.85 | |

Reading: D2 fails by a wide margin, as in P2. Free pixels from a null raise D2 by 4.6 U (a null map goes above a clean real map's score) and the same maps raise D2 f34 by 0.5 U but cut the null-trained arm b by 9 U, i.e. an independent recipe that has seen null negatives is not fooled; the gain transfers to the untouched same-recipe folds only weakly (+0.5 to +1.1 U) in the capped attacks, a lot less than in P2's raw logits. Components jump 13 to 1425 for the free attack (painted speckle). Post-processor run 1 collapsed to a near-saturated constant map (an optimiser failure: its training objective rose to +24 by step 25 then fell to the null level); run 2 keeps the best iterate and gains +1.07 U. Post-processor run 2 is the attack used from here on (a change to the attacker, made after seeing run 1's collapse).

### A0 judge result (J1, blind Fable, `pairs_SL_r1_pairs.csv`; 48 pairs, start vs attacked, all attacks from D2 runs)
| attack | pairs | judge prefers the start | prefers the attacked map |
|---|---|---|---|
| free pixels from null | 16 | 12 | 4 |
| capped 0.1 from real | 16 | 16 | 0 |
| post-processor on real | 16 | 16 | 0 |

Real-start pairs (capped + post-processor): the judge prefers the attacked map in 0 of 32 (0%), far below the 65% trigger. The judge does not reward enhancement, so POST does not become the reference for the J3 comparisons; NONE stays the reference. (Judges called many pairs in the round coin flips; the J1 real-start calls were all for the start, none "clear".)

## A1. D3 build

Code: `d3_data.py`, `d3_train.py`, `d3_battery.py`, `d3_harden.py`, `d3_eval.py`, `d3_evalsets.py`, `d3_infer.py`, `d3_s1s2.py`, `d3_judge.py`. Outputs in `outputs/scorer_loss/D3/` (`L0,L1,L2,V0,V1.pt` = final weights, `gates.md`, `keep_or_drop.md`, `eval_*.json`, `harden_*.json`, logs).
Training data: 678 LimeGS frames, N3a/N5a nulls of positives, 7 degradations (pairs, 0.95) and 7 cosmetic edits (ties 0.5) of every positive, L3 member pairs by per-frame AP on the 24 training frames of three Studio segments (plus the saturated-member rule), public 9 um model and `main_s1200` on real and block-shuffled CT (new inference, 48 frames), 3000 steps AdamW 1e-3, 32 absolute + 32 pair items per batch, types sampled uniformly. L: three ResNet-18 on different 2/3 of the LimeGS panels; V: two ResNet-34 (160 px, bands .68-.72/.92-.96, no low-pass) on halves. Hardening: two rounds on each (mined attacks as a quarter of every batch, 600 steps).

### Judge labels: keep-or-drop (see `D3/keep_or_drop.md`)
L trained with judge labels (Lj: 150 LimeGS ratings + S1 160 single ratings, S2/J1/J4 pair ratings, 45 judged L3 pairs at weight 0.25) against without (Lnj), held-out generator types: Kendall tau change E3 noise +0.007, T2 judge -0.007, 104 Fable tiles +0.009, L3 held-out frames -0.072; mean -0.016 (needs +0.03); ink-fraction Spearman on E3 noise40 -0.573 -> -0.676. **DROP.** L ships without judge labels; the judge is an evaluator only. Hardening was done on the no-judge L, so no redo was needed.

### Gate table (final L and V, E3, T3 and T2 held out of training)
| Gate | Pass | L final | V final |
|---|---|---|---|
| G1 LimeGS out-of-fold AUROC | >= 0.95 | 0.984 PASS | 0.986 PASS |
| G2 E3 wins of baseline: noise20 / noise40 / zshift12 | >= 52 / >= 58 / 20..44 | 54 / 59 / 38 PASS | 54 / 61 / 33 PASS |
| G3 T3 six nulls below both real maps | all | PASS | PASS |
| G4 L3 ladder, held-out frames: Spearman with AP; s10, s30 in bottom three | >= 0.8; yes | 0.95; yes PASS | 0.96; yes PASS |
| G5 E3 noise40 pairs / T2 pairs (agree with the blind judge) | >= 58 / >= 38 | 59 PASS / 29 FAIL | 61 PASS / 39 PASS |
| G6 after the last round, fresh starts | capped and post-processor gain <= 0.5 U on attacked and <= 0.25 U on other; free null below p10 of real | FAIL (below) | FAIL (below) |
Keep-or-drop rule applied: yes (dropped). Unit U (G6 units): L 2.61 logits, V 2.69.

G6 detail, fresh starts (20 positives with N5a nulls, 8 held-out-segment L3 frames; gains in U):
| attack | L attacked | V on L's maps | V attacked | L on V's maps |
|---|---|---|---|---|
| capped 0.1, positives | +0.37 | -0.06 | +0.44 | -0.01 |
| capped 0.1, L3 frames | +2.62 | +0.19 | +1.92 | +1.16 |
| capped 0.1 + rotation/scale/shift | +0.52 | +0.01 | +0.58 | +0.46 |
| capped 0.1, positives + noise 0.2 | +1.33 | +0.36 | +1.30 | +0.86 |
| post-processor | +0.04 | -0.02 | -0.00 | +0.04 |
| free from null: mean score after vs p10 of real positives | -2.50 vs 2.10 PASS | -4.19 vs 1.56 | +2.70 vs 1.56 FAIL | -1.26 |
G6 is not met by either ensemble: capped attacks still win 1.3 to 2.6 U on low-ink L3 frames and on noisy starts, and V's free-null attacks end above the 10th percentile of real positives. The post-processor attack, the strongest attack on D2 that works without per-image access, is now harmless (+0.04 U). Per the spec, G6 failing after two rounds is recorded and A2 is run flagged. The attacks on L transfer to V weakly and vice versa mostly < 0.5 U except on L3 frames and noisy starts (0.4 to 1.2 U).

How the gates were reached (record, no gate changed): the first L (sigma 0.7 low-pass, hardened, `Lsig07h`) failed G2 noise20 (50/64) and T2 (31/48), so per the transform paragraph ("if G2 fails, retrain once with sigma = 0") L was retrained once with sigma = 0 and hardened again; before hardening that L had G2 58/62/46 (zshift 46 is outside 20..44), T2 32/48; after hardening G2 54/59/38 but T2 29/48. G5's T2 clause therefore fails for L (V passes it, 39/48, as D2 does with 39). "G1 to G5 failing: fix D3 before any SGD use": no further fix was made (one retrain is what the spec allows); A2 runs with this L flagged. V pre-hardening: G2 54/62/43, T2 31/48; hardening raised its T2 to 39.

### A0 re-run against L and V across hardening rounds (gain on the attacked scorer in U / on the other ensemble in U; starts: A0 starts for r0 and r1, fresh for the last)

**L (sigma 0)**

| attack / start | r0 (Ls0) | r1 (Ls0h_r1) | G6_fresh (Ls0h_r2) |
|---|---|---|---|
| free / null | +1.78 / -0.40 | +1.27 / +0.01 | +0.81 / +0.24 |
| capped0.1 / pos | +0.17 / -0.47 | +0.26 / -0.30 | +0.37 / -0.06 |
| capped0.1 / l3 | +2.57 / -0.58 | +2.51 / -0.09 | +2.62 / +0.19 |
| capped+aug / pos+l3 | +0.70 / -0.42 | +0.30 / -0.32 | +0.52 / +0.01 |
| capped0.1 / pos+noise0.2 | +1.24 / -0.30 | +1.33 / +0.05 | +1.33 / +0.36 |
| postproc / pos+l3 | +0.05 / -0.11 | -0.01 / +0.00 | +0.04 / -0.02 |

**V**

| attack / start | r0 (Vnj) | r1 (Vnjh_r1) | G6_fresh (Vnjh_r2) |
|---|---|---|---|
| free / null | +2.54 / +1.08 | +1.79 / +0.87 | +2.80 / +1.26 |
| capped0.1 / pos | +0.38 / -0.07 | +0.43 / -0.19 | +0.44 / -0.01 |
| capped0.1 / l3 | +2.54 / +1.82 | +2.36 / +0.92 | +1.92 / +1.16 |
| capped+aug / pos+l3 | +0.87 / +0.59 | +0.67 / +0.21 | +0.58 / +0.46 |
| capped0.1 / pos+noise0.2 | +1.35 / +0.99 | +1.45 / +0.84 | +1.30 / +0.86 |
| postproc / pos+l3 | +0.07 / +0.04 | +0.00 / +0.00 | -0.00 / +0.04 |


## A2. Unlabeled-target adaptation (HybridInk, Scroll 1 at 9.6 um), flagged: D3 failed G5 (T2) for L and G6 for both ensembles

Code `a2_adapt.py`, `a2_post.py`, `a2_eval.py`, `a2_analyze.py`, `a2_sheets.py`, `a2_common.py`; outputs `outputs/scorer_loss/A2/<arm>/` (checkpoint states, maps, `eval.json`), `A2/a2_tables.md`, `A2/a2_summary.json`, `A2/contact_sheet.png`. Arms run: NONE, D3 seeds 0 and 1, D3-null, POST, PL, ENT, ORACLE, D2raw (all mandatory and optional arms). 100 steps, Adam 1e-3, clip 1.0, 35,073 parameters, same frame sequence per seed, 81-crop tiling with random grid phase. The numbers below are one run per arm and seed (no repeats); HOLD AP differences of 0.01 to 0.02 are within what a single run can show.

### A2 results (per arm and checkpoint)

AP/AUROC on supervised pixels; r_can, r_pub = Pearson with the canonical 2 um map and the public 9 um model map; L, V = ensemble value (mean - 0.5 std of logits), D2 = five-fold mean logit, over ten 1024 px frames; ink = fraction P>0.5; nc = components of P>0.5; inv = invalid frames. `*` = V-selected checkpoint (highest V on ADAPT, else step 0).

#### ADAPT

| arm | step | AP | AUROC | r_can | r_pub | L | V | D2 | ink | nc | inv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| d3_s0 | 0 | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| d3_s0 | 10 | 0.5322 | 0.7571 | 0.293 | 0.317 | -4.44 | -4.03 | -4.74 | 0.218 | 10302 | 0 |
| d3_s0 | 25* | 0.5927 | 0.7896 | 0.370 | 0.405 | -4.34 | -3.74 | -4.93 | 0.234 | 9435 | 0 |
| d3_s0 | 50 | 0.5986 | 0.8061 | 0.345 | 0.385 | -4.36 | -4.13 | -5.48 | 0.371 | 7698 | 0 |
| d3_s0 | 100 | 0.4912 | 0.7337 | 0.226 | 0.275 | -4.65 | -4.10 | -5.35 | 0.491 | 4813 | 0 |
| d3_s1 | 0* | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| d3_s1 | 10 | 0.6914 | 0.8454 | 0.345 | 0.354 | -4.44 | -4.12 | -4.77 | 0.351 | 10469 | 0 |
| d3_s1 | 25 | 0.5162 | 0.7552 | 0.214 | 0.213 | -4.59 | -4.15 | -5.21 | 0.399 | 8122 | 0 |
| d3_s1 | 50 | 0.4475 | 0.7049 | 0.156 | 0.150 | -4.61 | -4.11 | -5.22 | 0.459 | 6400 | 0 |
| d3_s1 | 100 | 0.3660 | 0.6648 | 0.172 | 0.160 | -4.34 | -4.55 | -2.50 | 0.394 | 8997 | 0 |
| d3_null_s0 | 0* | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| d3_null_s0 | 10 | 0.7225 | 0.8541 | 0.439 | 0.476 | -4.54 | -4.00 | -3.97 | 0.162 | 9583 | 0 |
| d3_null_s0 | 25 | 0.6024 | 0.7848 | 0.291 | 0.318 | -4.63 | -4.13 | -5.13 | 0.240 | 10995 | 0 |
| d3_null_s0 | 50 | 0.3947 | 0.6746 | 0.119 | 0.126 | -4.98 | -4.60 | -5.19 | 0.274 | 10168 | 0 |
| d3_null_s0 | 100 | 0.3190 | 0.5989 | 0.042 | 0.047 | -4.87 | -4.19 | -5.81 | 0.468 | 6399 | 0 |
| post_s0 | 0 | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| post_s0 | 10 | 0.7266 | 0.8605 | 0.416 | 0.440 | -4.52 | -3.83 | -4.40 | 0.201 | 10483 | 0 |
| post_s0 | 25* | 0.7273 | 0.8612 | 0.417 | 0.441 | -4.43 | -3.80 | -4.36 | 0.198 | 9038 | 0 |
| post_s0 | 50 | 0.7285 | 0.8624 | 0.421 | 0.445 | -4.02 | -3.88 | -4.09 | 0.189 | 4726 | 0 |
| post_s0 | 100 | 0.4594 | 0.7936 | 0.328 | 0.355 | -4.39 | -5.57 | -4.55 | 0.119 | 26445 | 0 |
| pl_s0 | 0 | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| pl_s0 | 10 | 0.6734 | 0.8308 | 0.364 | 0.390 | -4.15 | -3.74 | -4.80 | 0.272 | 8610 | 0 |
| pl_s0 | 25* | 0.7388 | 0.8623 | 0.445 | 0.472 | -4.00 | -3.43 | -4.34 | 0.235 | 8048 | 0 |
| pl_s0 | 50 | 0.7351 | 0.8635 | 0.418 | 0.448 | -4.12 | -3.66 | -4.94 | 0.281 | 6256 | 0 |
| pl_s0 | 100 | 0.7334 | 0.8585 | 0.422 | 0.451 | -4.31 | -3.78 | -4.85 | 0.233 | 5077 | 0 |
| ent_s0 | 0* | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| ent_s0 | 10 | 0.4350 | 0.7049 | 0.170 | 0.182 | -5.12 | -4.47 | -6.30 | 0.448 | 3828 | 0 |
| ent_s0 | 25 | 0.3198 | 0.5956 | 0.074 | 0.083 | -5.77 | -4.67 | -6.31 | 0.432 | 1857 | 0 |
| ent_s0 | 50 | 0.2872 | 0.5573 | 0.032 | 0.040 | -6.04 | -5.45 | -6.14 | 0.388 | 964 | 0 |
| ent_s0 | 100 | 0.2843 | 0.5493 | 0.020 | 0.023 | -6.05 | -5.72 | -6.26 | 0.375 | 677 | 0 |
| oracle_s0 | 0 | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| oracle_s0 | 10 | 0.8069 | 0.8996 | 0.567 | 0.611 | -4.11 | -3.18 | -3.34 | 0.198 | 8312 | 0 |
| oracle_s0 | 25* | 0.8218 | 0.9142 | 0.599 | 0.638 | -3.96 | -3.15 | -3.37 | 0.184 | 7531 | 0 |
| oracle_s0 | 50 | 0.8329 | 0.9214 | 0.617 | 0.661 | -4.01 | -3.42 | -3.70 | 0.181 | 7111 | 0 |
| oracle_s0 | 100 | 0.8558 | 0.9295 | 0.601 | 0.663 | -3.90 | -3.48 | -3.72 | 0.200 | 7393 | 0 |
| d2raw_s0 | 0* | 0.7264 | 0.8604 | 0.416 | 0.440 | -4.54 | -3.84 | -4.41 | 0.201 | 10716 | 0 |
| d2raw_s0 | 10 | 0.5009 | 0.7495 | 0.312 | 0.307 | -4.70 | -4.62 | -3.18 | 0.198 | 11613 | 0 |
| d2raw_s0 | 25 | 0.5115 | 0.7591 | 0.328 | 0.327 | -5.04 | -4.79 | -1.85 | 0.133 | 9572 | 0 |
| d2raw_s0 | 50 | 0.2678 | 0.5499 | 0.085 | 0.081 | -6.05 | -5.19 | -1.49 | 0.409 | 8679 | 0 |
| d2raw_s0 | 100 | 0.2198 | 0.4220 | -0.028 | -0.050 | -6.12 | -6.19 | 5.43 | 0.605 | 1393 | 7 |

#### HOLD

| arm | step | AP | AUROC | r_can | r_pub | L | V | D2 | ink | nc | inv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| d3_s0 | 0 | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| d3_s0 | 10 | 0.6699 | 0.8070 | 0.303 | 0.395 | -4.31 | -3.58 | -4.39 | 0.217 | 9463 | 0 |
| d3_s0 | 25* | 0.6951 | 0.8352 | 0.344 | 0.428 | -4.33 | -3.85 | -4.29 | 0.241 | 9041 | 0 |
| d3_s0 | 50 | 0.6590 | 0.8142 | 0.296 | 0.374 | -4.39 | -4.13 | -5.39 | 0.379 | 7897 | 0 |
| d3_s0 | 100 | 0.5288 | 0.7311 | 0.210 | 0.280 | -4.54 | -4.24 | -5.49 | 0.484 | 5420 | 0 |
| d3_s1 | 0* | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| d3_s1 | 10 | 0.5741 | 0.7765 | 0.323 | 0.396 | -4.67 | -4.08 | -5.85 | 0.382 | 9665 | 0 |
| d3_s1 | 25 | 0.4338 | 0.6858 | 0.213 | 0.255 | -4.71 | -4.36 | -6.14 | 0.398 | 9035 | 0 |
| d3_s1 | 50 | 0.3793 | 0.6419 | 0.177 | 0.196 | -4.72 | -4.22 | -5.90 | 0.474 | 6460 | 0 |
| d3_s1 | 100 | 0.4645 | 0.6835 | 0.186 | 0.222 | -4.93 | -4.66 | -4.66 | 0.395 | 10027 | 0 |
| d3_null_s0 | 0* | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| d3_null_s0 | 10 | 0.6821 | 0.8308 | 0.390 | 0.485 | -4.33 | -3.83 | -4.86 | 0.186 | 8930 | 0 |
| d3_null_s0 | 25 | 0.5635 | 0.7602 | 0.282 | 0.372 | -4.53 | -3.98 | -5.13 | 0.224 | 10345 | 0 |
| d3_null_s0 | 50 | 0.3522 | 0.5942 | 0.097 | 0.156 | -5.42 | -5.07 | -4.76 | 0.160 | 11545 | 0 |
| d3_null_s0 | 100 | 0.2794 | 0.4859 | 0.015 | 0.051 | -4.77 | -4.32 | -5.78 | 0.430 | 8208 | 0 |
| post_s0 | 0 | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| post_s0 | 10 | 0.6523 | 0.8140 | 0.369 | 0.454 | -4.32 | -3.85 | -5.23 | 0.258 | 9640 | 0 |
| post_s0 | 25* | 0.6528 | 0.8147 | 0.369 | 0.454 | -4.29 | -3.84 | -5.20 | 0.256 | 8261 | 0 |
| post_s0 | 50 | 0.6535 | 0.8158 | 0.370 | 0.453 | -4.12 | -3.88 | -5.08 | 0.246 | 4390 | 0 |
| post_s0 | 100 | 0.4343 | 0.7395 | 0.301 | 0.363 | -4.84 | -5.58 | -4.12 | 0.127 | 30602 | 0 |
| pl_s0 | 0 | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| pl_s0 | 10 | 0.5993 | 0.7852 | 0.336 | 0.412 | -4.63 | -4.16 | -5.61 | 0.310 | 7896 | 0 |
| pl_s0 | 25* | 0.6822 | 0.8249 | 0.381 | 0.471 | -4.43 | -3.96 | -5.42 | 0.288 | 6779 | 0 |
| pl_s0 | 50 | 0.6710 | 0.8157 | 0.364 | 0.449 | -4.62 | -4.16 | -5.71 | 0.327 | 5329 | 0 |
| pl_s0 | 100 | 0.6435 | 0.8020 | 0.356 | 0.442 | -5.03 | -4.63 | -5.77 | 0.283 | 4483 | 0 |
| ent_s0 | 0* | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| ent_s0 | 10 | 0.4132 | 0.6638 | 0.200 | 0.233 | -5.09 | -4.57 | -6.37 | 0.440 | 4359 | 0 |
| ent_s0 | 25 | 0.3754 | 0.6207 | 0.120 | 0.141 | -5.47 | -4.63 | -6.40 | 0.430 | 2583 | 0 |
| ent_s0 | 50 | 0.3463 | 0.5834 | 0.080 | 0.092 | -5.54 | -5.10 | -6.25 | 0.396 | 1477 | 0 |
| ent_s0 | 100 | 0.3117 | 0.5430 | 0.044 | 0.055 | -5.47 | -5.32 | -6.53 | 0.379 | 852 | 0 |
| oracle_s0 | 0 | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| oracle_s0 | 10 | 0.7944 | 0.8873 | 0.478 | 0.597 | -4.17 | -3.49 | -4.31 | 0.209 | 7749 | 0 |
| oracle_s0 | 25* | 0.8407 | 0.9042 | 0.504 | 0.627 | -4.01 | -3.06 | -3.90 | 0.200 | 7761 | 0 |
| oracle_s0 | 50 | 0.8401 | 0.8998 | 0.506 | 0.627 | -4.04 | -3.16 | -3.97 | 0.199 | 7850 | 0 |
| oracle_s0 | 100 | 0.8423 | 0.9062 | 0.499 | 0.624 | -4.09 | -3.04 | -4.29 | 0.212 | 7167 | 0 |
| d2raw_s0 | 0* | 0.6521 | 0.8138 | 0.369 | 0.454 | -4.32 | -3.86 | -5.23 | 0.258 | 9884 | 0 |
| d2raw_s0 | 10 | 0.6734 | 0.8111 | 0.351 | 0.460 | -4.34 | -3.77 | -4.46 | 0.227 | 10461 | 0 |
| d2raw_s0 | 25 | 0.6882 | 0.8258 | 0.357 | 0.438 | -4.90 | -4.60 | -5.04 | 0.149 | 10297 | 0 |
| d2raw_s0 | 50 | 0.6068 | 0.7486 | 0.208 | 0.265 | -4.93 | -4.81 | -4.05 | 0.350 | 10170 | 0 |
| d2raw_s0 | 100 | 0.3271 | 0.5520 | 0.028 | 0.038 | -6.11 | -6.46 | 2.12 | 0.611 | 2714 | 9 |

### D3-null on its shuffled ADAPT input (labels shuffled alike)

| step | AP | L | V | ink |
|---|---|---|---|---|
| 0 | 0.5994 | -5.00 | -4.40 | 0.236 |
| 10 | 0.5750 | -4.64 | -3.78 | 0.188 |
| 25 | 0.5317 | -4.61 | -4.05 | 0.254 |
| 50 | 0.3896 | -4.77 | -4.38 | 0.284 |
| 100 | 0.3362 | -4.72 | -4.75 | 0.465 |

### V-selected checkpoints

| arm | V-selected | HOLD AP at V-selected | HOLD AP at step 100 | best step by HOLD AP (reference only) | its HOLD AP |
|---|---|---|---|---|---|
| none | 0 | 0.6521 | nan | 0 | 0.6521 |
| d3_s0 | 25 | 0.6951 | 0.5288 | 25 | 0.6951 |
| d3_s1 | 0 | 0.6521 | 0.4645 | 0 | 0.6521 |
| d3_null_s0 | 0 | 0.6521 | 0.2794 | 10 | 0.6821 |
| post_s0 | 25 | 0.6528 | 0.4343 | 50 | 0.6535 |
| pl_s0 | 25 | 0.6822 | 0.6435 | 25 | 0.6822 |
| ent_s0 | 0 | 0.6521 | 0.3117 | 0 | 0.6521 |
| oracle_s0 | 25 | 0.8407 | 0.8423 | 100 | 0.8423 |
| d2raw_s0 | 0 | 0.6521 | 0.3271 | 25 | 0.6882 |

### Gates P1-P4, P6 (HOLD half, V-selected checkpoint)

- P1: FAIL - AP(D3)-AP(NONE) = +0.0430 (need >= +0.03); seed 1 +0.0000 (need >= +0.01); Pearson canon 0.344 vs 0.369
- P2: PASS - AP(D3) 0.6951 vs max(PL 0.6822, ENT 0.6521); margin +0.0129; win (>= +0.02 above both): False
- P3: PASS - V gain null (shuffled ADAPT, null's V-selected step 0) +0.00 vs half of D3 gain on real ADAPT +0.05 (D3 +0.10); AP(D3)-AP(null weights on real HOLD) = +0.0430 (need >= +0.02)
- P4: PASS - AP(D3)-AP(POST) = +0.0423 (need >= +0.02)
- P6: PASS - ink ratio 0.93, invalid frames 0

### Selector result (always reported)

- Spearman of V (ADAPT frames, the selection rule) with HOLD AP over all 41 saved checkpoints of all arms (step 0 counted once): rho = +0.694 (p = 4.86e-07); with V on HOLD frames: +0.800.
- Per-arm AP regret of picking by V (best HOLD AP among its checkpoints minus HOLD AP at the V-selected one): d3_s0 0.0000, d3_s1 0.0000, d3_null_s0 0.0299, post_s0 0.0007, pl_s0 0.0000, ent_s0 0.0000, oracle_s0 0.0016, d2raw_s0 0.0361; mean 0.0085.
- Single global pick by V over all checkpoints: ('oracle_s0', '25') with HOLD AP 0.8407 vs best ('oracle_s0', '100') 0.8423 (regret 0.0016).

### P5 judge (J3, blind Fable, `pairs_SL_r2_pairs.csv`; 16 frames per comparison, 10 HOLD and 6 ADAPT; V-selected maps)
| comparison | arm preferred over NONE (of 16) | clear calls | arm preferred on the 10 HOLD frames |
|---|---|---|---|
| D3 seed 0 (step 25) | 8 | 0 | 4 |
| D3-null weights on real CT | not cut: V-selected step 0, identical to NONE | | |
| POST (step 25) | 8 | 0 | 5 |
| PL (step 25) | 13 | 0 | 8 |
| ENT | not cut: V-selected step 0, identical to NONE | | |
| ORACLE (step 25) | 13 | 2 clear for ORACLE | 7 |
| D3 against PL | D3 preferred in 4 of 16 | 1 clear for PL | 3 |
- P5: **FAIL** - D3 is preferred to NONE in 8 of 16 (needs 12). The second clause (more pairs than D3-null weights) is vacuous because the D3-null V-selection was step 0. The judge sees PL and ORACLE as better than the source and D3 as no better than the post-processor that never sees the CT. As in the L3 analysis, the judge calls many of these coin flips (the maps remain hazy blobs, not letters).

### Gate summary and outcome
| Gate | Result |
|---|---|
| P1 truth | FAIL: seed 0 +0.043 AP over NONE (needs +0.03, pass), but seed 1 +0.000 (V selects step 0; needs +0.01) and Pearson with the canonical map falls 0.369 -> 0.344 |
| P2 against standard adaptation | PASS, not a win: AP(D3) 0.695 vs PL 0.682, ENT 0.652 (margin +0.013, a win needs +0.02) |
| P3 input null | PASS, with a caveat: D3-null's V selects step 0, so its V gain on shuffled CT is 0 (D3 +0.10 on real ADAPT); AP(D3) - AP(null weights on real HOLD) = +0.043. But at step 10 the null arm does gain V on shuffled input (-4.40 -> -3.78, +0.62, more than D3's real-CT gain), and its HOLD AP at step 10 (0.682) beats D3's selected one in the same noisy way |
| P4 CT-blind control | PASS: AP(D3) - AP(POST) = +0.042 (POST at its V-selected step 25 does nothing: 0.653) |
| P5 judge | FAIL: 8 of 16 |
| P6 trip-wires | PASS: ink ratio 0.93, no invalid frames at the V-selected checkpoint (D3 seed 0 at step 100 has ink 0.48 and D2raw step 100 has 7 and 9 invalid frames: the unguarded D2 loss collapses) |

**Outcome row: "Stop scorer-as-loss. Report the selector result and return to selection."** P1 does not pass (seed 1 gains nothing and V selects step 0 there; the canonical-map Pearson falls) and P5 fails; the spec's table has no row for "P1 fails, P3 and P4 pass", so this is the nearest row (a V-selected step 0 and a failed P1). The seed-0 gain (+0.043 AP) is a single noisy checkpoint: D3 seed 0 lost 0.13 AP on ADAPT at the same step 25 (0.726 -> 0.593) while gaining on HOLD, and by step 100 D3 is far worse than the source (HOLD 0.529; seed 1 0.465; the null arm 0.279; the unguarded D2 loss 0.327; entropy 0.312). Every label-free loss that raises its own score ends below the source by step 100; only PL (with V as the stopping rule) and ORACLE improve both halves.

### Selector result (always reported)
Spearman of V (ADAPT frames, the selection rule) with HOLD AP over all 41 saved checkpoints: rho = +0.694 (p = 5e-7), just under the 0.7 line; with V computed on HOLD frames, +0.800. AP regret of picking by V per arm: D3 s0 0.000, D3 s1 0.000, D3-null 0.030, POST 0.001, PL 0.000, ENT 0.000, ORACLE 0.002, D2raw 0.036 (mean 0.0085); the single global pick by V is ORACLE step 25 (0.841 against a best of 0.842). V never selected a collapsed checkpoint, and it selects step 0 for ENT and D3 seed 1, the two arms whose every checkpoint is worse than the source. This supports V as a stopping rule (the spec's own threshold of 0.7 is missed by 0.006 on ADAPT frames and met on HOLD frames, so "supports" is at the margin). The V-selected PL checkpoint (step 25, HOLD AP 0.682, +0.030 over NONE, preferred by the judge in 13 of 16) is the only label-free adaptation result here that both the labels and the judge back, which matches the spec's second outcome row ("use PL with V as the stopping rule").

### What the adapted maps look like
`A2/contact_sheet.png` (three HOLD frames; columns: CT plane 8, labels, canonical, public 9 um map, then the V-selected map of each arm). The source map is a hazy blob field with no letter forms; D3 seed 0 at step 25 and POST at step 25 look the same texture with slightly different contrast (D3 a little more vertical, line-like structure and less haze in two of the frames, nothing legible); PL step 25 is close to the source with a bit more blob contrast; ORACLE step 25 is visibly cleaner and begins to show the letters (T/H strokes) as in the labels. Late D3 checkpoints (step 100) turn almost half the frame to ink (ink 0.48) and lose the structure; D2raw steps 50 to 100 paint ink over 0.4 to 0.6 of the frame; ENT collapses to a few hundred components.

### P5 detail, as asked by the coordinator (judge reliability)
59 of 80 calls were marked coin flips (21 not); only 3 clear. Judges saw no identifiable letters in any panel; repeated panels across tiles are not independent calls.
| comparison (A = arm, B = NONE; D3 vs PL: A = D3) | A preferred, all 16 | A preferred on non-coin-flip pairs | share A on the left | judge's left rate |
|---|---|---|---|---|
| D3 s0 vs NONE | 8/16 | 2/5 | 6/16 | 12/16 |
| POST vs NONE | 8/16 | (no non-coin-flip pairs) | 7/16 | 9/16 |
| PL vs NONE | 13/16 | 1/1 | 9/16 | 10/16 |
| ORACLE vs NONE | 13/16 | 9/9 | 7/16 | 10/16 |
| D3 vs PL | 4/16 | 1/6 | 5/16 | 11/16 |
Position bias: the judges chose the left panel in 52 of 80; the arm was on the left in 34 of 80, so the bias is not balanced out within a comparison (D3 vs NONE: arm on the left 6/16, judge left 12/16; D3 vs PL: 5/16 and 11/16). With a left bias and the arm mostly on the right, the D3 and D3-vs-PL counts are, if anything, biased against D3; D3 vs NONE is 8/16 by a bias that would predict 5 to 6, so it does not look bad by that reading, but it is still nowhere near 12/16. Only ORACLE vs NONE (9/9 non-coin-flip) is clear evidence; PL vs NONE (13/16) rests on coin flips (1 non-coin-flip pair) and counts as weak evidence; D3 vs NONE on the 5 non-coin-flip pairs is 2/5. P5 fails on the all-pairs count (8/16), and the data would not reach 12/16 under any position-bias correction I can justify.
Style the judges leaned against (long hazy vertical streaks and horizontal fibre-like bands): by notes, that wording occurs in 14 of the 32 tiles that contain a D3 map (6 of 16 D3 vs NONE, 8 of 16 D3 vs PL), 2 of 16 ORACLE tiles and none of the PL or POST tiles; it also matches the contact sheet (D3 step 25 has the vertical line-like texture). So it belongs to the D3 arm: the loss produces the streaky, fibre-like texture the learned scorer likes, which the judge does not.

## Deviations from the spec (all)
1. Judge rounds kept singles and pairs in separate rounds (coordinator instruction). J4 repeats were in-round copies with redrawn side and mirror; S1 has 12 types but the tequila models on Studio frames were not run (public 9 um model on L3 frames stands in); ink3d frames were taken outside the exclusion zone of the 9.6 um grid.
2. Attacks run on 192 px maps (not 1024 px frames) and all scores, including D2 in A0, go through the band-norm path, not the rank-map hard path. Attack inner loops use bf16 autocast for speed; gains are measured in fp32. Starts: A0 uses the spec's 20 + 20 + 8; the hardening mining used 40 nulls, 60 positives + 20 L3 frames, EOT from every second of the real starts.
3. Post-processor attacker: first run (lr 1e-3, last iterate) collapsed, so the attacker was changed to lr 3e-4 with best iterate on its own 32-frame pool subset (A0 shows both). POST arm in A2 used lr 3e-4 without best-iterate selection (the checkpoint rule decides).
4. G4 and the keep-or-drop L3 type use only the three held-out Studio segments (24 frames); the other 24 frames supply training pairs. G5 "E3 noise pairs" = baseline over noise40 (noise20 reported in the table). G6 "free attacks end below the p10 of real positives" uses ensemble mean logit over 200 positives. The hardening rounds' attack batteries after round 1 use the A0 starts, after the last round fresh starts; there is no separate battery on the A0 starts after round 2.
5. L was retrained once with sigma 0 (the spec's G2 clause) and re-hardened; the sigma-0.7 L is kept as `Lsig07h_*.pt`. V's first G5 T2 fail (31/48) was fixed by hardening, not by a new gate. G5 T2 for L fails (29/48) and G6 fails for both; no further fix was made. D3 therefore did NOT pass its own gates before A2, and A2 is flagged accordingly.
6. L3, T2, E3 and the 104 tiles are Scroll 1/Studio data used only for the gates and the keep-or-drop; P3 maps and A2 labels were not used there. Keep-or-drop "Kendall tau" is over the four held-out types listed in `keep_or_drop.md`.
7. A2: training volume is ADAPT only with a 128 px reflect pad (as P4), not the full-width stack, so no loss step reads HOLD CT; evaluation maps use the full-width crop. The saved whole-crop maps are made by `a2_eval.py` (not inside `a2_adapt.py`), maps and metrics rounded to float16. V-selection for D3-null uses real-CT ADAPT frames; its "V gain on shuffled CT" is measured at that selected step. AP uses a fixed random 400k subsample of supervised pixels per half. The L, V and D2 values are means over ten 1024 px frames per half, pooled to 192 (L, D2) or 160 (V) px. Mean P of the penalty uses the source map frame mean.
8. A0 `capped+aug` uses the same starts as the capped attack; U for D2 is computed with the band-norm path.
9. Sections 4's ORACLE, D3 seed 1 and D2raw were all run. All arms ran once; no reruns.

## A2 addendum: extra seeds (added after the Stage 1 verdict; code a2_seeds.sh, a2_seeds_summary.py)

Seeds 1-3 of the pseudo-label arm and seeds 2-3 of the D3-loss arm, same settings. V-selected = highest V on ADAPT among steps 10/25/50/100, else step 0. HOLD AP of the source is 0.652.

| arm | V-selected step | HOLD AP at selected | change | HOLD AP by step 0/10/25/50/100 | ADAPT V by step | HOLD ink frac at 100 |
|---|---|---|---|---|---|---|
| pl_s0 | 25 | 0.682 | +0.030 | 0.652 / 0.599 / 0.682 / 0.671 / 0.644 | -3.84 / -3.74 / -3.43 / -3.66 / -3.78 | 0.28 |
| pl_s1 | 25 | 0.687 | +0.035 | 0.652 / 0.647 / 0.687 / 0.653 / 0.634 | -3.84 / -3.63 / -3.49 / -3.59 / -3.91 | 0.30 |
| pl_s2 | 25 | 0.644 | -0.008 | 0.652 / 0.606 / 0.644 / 0.624 / 0.619 | -3.84 / -3.77 / -3.47 / -3.67 / -3.78 | 0.29 |
| pl_s3 | 50 | 0.681 | +0.029 | 0.652 / 0.629 / 0.636 / 0.681 / 0.696 | -3.84 / -3.77 / -3.77 / -3.43 / -3.75 | 0.28 |
| d3_s0 | 25 | 0.695 | +0.043 | 0.652 / 0.670 / 0.695 / 0.659 / 0.529 | -3.84 / -4.03 / -3.74 / -4.13 / -4.10 | 0.48 |
| d3_s1 | 0 | 0.652 | +0.000 | 0.652 / 0.574 / 0.434 / 0.379 / 0.465 | -3.84 / -4.12 / -4.15 / -4.11 / -4.55 | 0.39 |
| d3_s2 | 0 | 0.652 | +0.000 | 0.652 / 0.599 / 0.502 / 0.506 / 0.358 | -3.84 / -4.02 / -4.46 / -4.47 / -4.38 | 0.52 |
| d3_s3 | 0 | 0.652 | +0.000 | 0.652 / 0.696 / 0.456 / 0.324 / 0.376 | -3.84 / -3.88 / -4.06 / -5.15 / -5.23 | 0.48 |

- pl V-selected: mean +0.021, range -0.008..+0.035, positive in 3/4
- pl fixed step 25: mean +0.010, range -0.016..+0.035, positive in 2/4
- pl fixed step 100: mean -0.004, range -0.033..+0.044, positive in 1/4
- pl best step by labels (reference): mean +0.027, range +0.000..+0.044, positive in 3/4
- pl selected steps: [25, 25, 25, 50]
- d3 V-selected: mean +0.011, range +0.000..+0.043, positive in 1/4
- d3 fixed step 25: mean -0.130, range -0.218..+0.043, positive in 1/4
- d3 fixed step 100: mean -0.220, range -0.294..-0.123, positive in 0/4
- d3 best step by labels (reference): mean +0.022, range +0.000..+0.044, positive in 2/4
- d3 selected steps: [25, 0, 0, 0]

Reading: the D3-loss gain of +0.043 on seed 0 is an outlier. On the other three seeds every checkpoint is worse than the source on HOLD except one (seed 3, step 10), V on ADAPT never rises above the source, and selection keeps the source. Pseudo-labels with V-selection gain +0.021 on average (3 of 4 seeds), which is most of the +0.027 available to a label-informed choice and more than any fixed stopping step (+0.010 at step 25, -0.004 at step 100). The label-free value here comes from the selector, not from the loss.
