# A3: Idea 5 adaptation on three other scrolls (PHerc 0814, 0841, 0009B)

Source model: public 9 um HybridInk. 48 frames; per segment the 4 even-index frames are ADAPT (CT only, no labels), the 4 odd-index are HOLD.
Trainable params, Adam 1e-3, clip 1.0, 100 steps as in A2. Reproduction check: my e6-style full-frame maps are bit-identical to E6/maps/base.npy
(mean label AP over 48 frames 0.5885). HOLD AP at step 0 = 0.606, ADAPT 0.571. All numbers are mean label AP; 24 HOLD frames (8 per scroll).

| run | HOLD AP 0 | 10 | 25 | 50 | 100 | HOLD improved @100 /24 | ADAPT AP 0 | ADAPT AP 100 | dHOLD 0814 | dHOLD 0841 | dHOLD 0009B | ink frac 0 -> 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i5cons_s0 | 0.606 | 0.589 | 0.588 | 0.635 | 0.606 | 11 | 0.571 | 0.581 | -0.019 | +0.025 | -0.007 | 0.118 -> 0.058 |
| i5cons_s1 | 0.606 | 0.628 | 0.595 | 0.578 | 0.614 | 16 | 0.571 | 0.584 | -0.004 | +0.006 | +0.022 | 0.118 -> 0.059 |
| i5cons_s2 | 0.606 | 0.563 | 0.596 | 0.599 | 0.642 | 19 | 0.571 | 0.598 | +0.018 | +0.052 | +0.039 | 0.118 -> 0.054 |
| i5cons_s3 | 0.606 | 0.592 | 0.609 | 0.611 | 0.650 | 18 | 0.571 | 0.615 | +0.025 | +0.047 | +0.061 | 0.118 -> 0.085 |
| i5_s0 | 0.606 | 0.608 | 0.569 | 0.561 | 0.572 | 8 | 0.571 | 0.536 | -0.048 | -0.059 | +0.006 | 0.118 -> 0.149 |
| i5_s1 | 0.606 | 0.605 | 0.534 | 0.483 | 0.481 | 4 | 0.571 | 0.488 | -0.156 | -0.078 | -0.139 | 0.118 -> 0.190 |
| pl_s0 | 0.606 | 0.634 | 0.651 | 0.672 | 0.677 | 19 | 0.571 | 0.655 | +0.047 | +0.081 | +0.086 | 0.118 -> 0.170 |
| pl_s1 | 0.606 | 0.638 | 0.654 | 0.677 | 0.640 | 19 | 0.571 | 0.608 | +0.025 | +0.034 | +0.043 | 0.118 -> 0.130 |
| i5cons_null_s0 | 0.606 | 0.590 | 0.547 | 0.524 | 0.502 | 2 | 0.571 | 0.478 | -0.156 | -0.055 | -0.099 | 0.118 -> 0.004 |

## Reading (honest)

- Idea 5 + coarse agreement (i5cons) is NOT reliably helpful here. Over 4 seeds, HOLD AP at step 100 goes 0.606 -> 0.606 / 0.614 / 0.642 / 0.650
  (mean 0.628, +0.022); improved frames 11 / 16 / 19 / 18 of 24. Trajectories are noisy (e.g. s0 swings 0.589, 0.588, 0.635, 0.606 across checkpoints),
  and seed 0 is a null result. Gain on 0814 is small or negative (-0.019 to +0.025); 0841 and 0009B are more often positive.
  With only 4 seeds and a spread of 0.04, this is weak positive at best, far below the A2 single-region effect (0.652 -> 0.68-0.78).
- Without the consensus term (i5) the model degrades: HOLD 0.572 and 0.481, ink fraction grows 0.118 -> 0.15 / 0.19. The score alone is exploitable on these blob-like maps; cons_term is what keeps i5cons from collapsing.
- The null control (i5cons on block-shuffled CT, evaluated on real frames) falls to HOLD 0.502 (2/24 improved), ink fraction 0.004: adapting on destroyed input
  damages the model, which is the expected sign, so i5cons's small gain is not explained by the generic training procedure alone. But note 5 of 100 steps were
  skipped as invalid frames, and a single seed is not a strong control.
- The pseudo-label arm (pl, no Idea 5 at all) is the best arm here: HOLD 0.606 -> 0.677 / 0.640, improved 19/24 on both seeds, all three scrolls positive,
  ADAPT 0.571 -> 0.655 / 0.608. Simple self-training on quantile pseudo-labels beats the Idea 5 score on these scrolls. (In A2 the comparison on Scroll 1 was different; do not assume it transfers.)
- Conclusion: on blob-like ink maps of other scrolls, gradient ascent on the Idea 5 score gives at most a marginal, seed-dependent gain (even with cons regularizer) and is beaten by plain pseudo-label self-training. Largely negative/inconclusive for A3.

## Notes / deviations
- Training forward uses single-tiling 128 px crops (no Hann blend), as frame_logits in A2; this map has mean AP 0.544-0.550 (phases 0/64) vs 0.5885 for the blended e6 map, so train-time and eval-time maps differ somewhat. Evaluation always uses the e6 blended maps. Training regions are the 1152 px frame+context reflect-padded by 128 px.
- Valid mask: Idea 5 value, affine mask (grid_sample>0.5), penalty mean and cons term all restricted/multiplied by frame_valid; pl pseudo-label quantiles and labels use valid pixels only.
- cons_term uses weight 3; the source map for cons/penalty/pl is the step-0 blended e6 map (A3/map_src.npy).
- Null arm: per-frame fixed 64 px block permutation of the 1152 px region (same for all planes); the penalty/cons use the source map of the real frame.
- Source model is the public 9 um checkpoint (not the L3 main ckpt that a2_common.load_model loads); a3_common.load_public uses the same trainable-parameter rule.
- Per-step frame is a random ADAPT frame; i5/i5cons steps flagged invalid are skipped (counts in metrics.json "skipped": 0 except null s0: 5).
- Seeds give different frame sequences per run; step-0 map is identical for all runs.
- Code: code/scorer_loss/a3_common.py, a3_check.py, a3_adapt.py, a3_runall.sh, a3_report.py.
