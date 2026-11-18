# Fine-tuning D2 on Fable pairwise preferences: does it transfer? (pilot)

Code: code/fable_distill/{prep_pairs,ftlib,run_exp,final,regress,analyze,sanity}.py, score.py (loader/scoring, mirrors e3_d2.py: `load_d2(dir)`, `logits_batch`, `logit_S`, `d2_frame`). Raw results: res/*.json|npz, regress_{orig,ft}.json, tables.md, figure learning_curve.png. Fine-tuned all-sets ensemble: d2_ft/fold{0-4}.pt.

## Headline
- **Fine-tuning on judged pairs does not reliably transfer to a comparison type it was not trained on.** Leave-one-set-out vs the un-fine-tuned baseline (agreement with judge): E3 +0.010 [-0.021,+0.052] (nothing), T2 **-0.083** [-0.167,-0.021] (worse), L3 +0.052 [0.000,+0.104] (small gain, CI touches 0). Agreement with truth: E3 -0.016, T2 -0.083, L3 +0.031 [-0.021,+0.083]. One of three rotations gains, one loses, one is flat; pooled this is not evidence of transfer.
- In-distribution (within-set 4-fold CV by frame) gains are larger and mostly positive (T2 +0.125 judge/truth agreement, L3 +0.05/+0.07, E3 +0.02), so the model can learn the set-specific preference, but it is largely set-specific.
- Learning curve (25/50/100/all training pairs, 3 seeds): no clear rise with pair count for T2 and L3 beyond noise (L3 non-monotone: 0.840, 0.816, 0.844, 0.861), E3 rises 0.851 -> 0.903 then flat at 0.896 (still at or only equal to baseline 0.896). Not "still rising" in any convincing way; seed sd (~0.01-0.02) only reflects subsample/batch noise, not set noise. **Conclusion: buying more judge pairs of these three kinds is not justified by this evidence for improving D2 via fine-tuning**; if more labels are bought, they should add new comparison types (diversity) and be evaluated as new held-out sets, and the judge is better used directly as the scorer.
- Regression checks for the all-sets fine-tuned model are fine (see below): LimeGS OOF AUROC 0.990 -> 0.991, T3 nulls still rejected, T4 0.935 -> 0.923, ink-fraction reliance slightly **more** (-0.47 -> -0.58 on noise40).

## Setup actually run
- Inputs: reconstructed exactly as the scorers saw them: E3 from `work_maps.npz` boxes (uint8 work maps), T2 from `frames.pkl` 190 px frames, L3 from `maps/*.npy` area-resampled with `work()` and the valid mask; then `rank_maps_eq` soft rank map -> 192 px. **Sanity check passed**: recomputed D2 vs stored per-frame scores max |diff| 5e-4 (T2), 7e-5 (L3); E3 mean logit over the 64 native frames 6.807 / 2.798 (stored report 6.81 / 2.80). T4 and T3 recomputation also reproduced earlier numbers (0.935; real/null logits).
- Each pair: A = nominally better candidate (E3 baseline, T2 1.129 um map, L3 member_a); judge target P(A better) from ratings: clear 0.95/0.05, slight 0.70/0.30 (rating 0/1 = left clear/slight, 2/3 = right slight/clear, mapped through the key's side; mirroring is irrelevant to arrays).
- Loss per step: RankNet BCE(sigmoid(s(A)-s(B)), target) on 8 pairs (random side swap with target flipped; one random dihedral transform applied to both sides) + 1.0 x original weighted LimeGS BCE on 16 windows (original rotation/flip/scale aug), one concatenated forward pass. AdamW (wd 0.01), constant LR, each of the 5 fold models fine-tuned from its own `oof_a_fold{k}.pt` using only its own LimeGS training folds (OOF stays honest). Evaluation: 5 models x 8 views, mean logit; pair score = s(A)-s(B).
- Hyperparameters (lr in {1e-4, 3e-5} x steps in {50,100,150,200}) chosen **only** by an inner split of the training pairs (25% of frames held out, split by frame, pooled over the training sets, criterion Kendall tau vs the 4-level judge rating): held-out E3 -> 1e-4/200 steps, held-out T2 -> 1e-4/50, held-out L3 -> 1e-4/50, all-sets model (final) -> 1e-4/50. Inner differences were small (tau +0.03 to +0.05 over baseline) and noisy; inner results in res/inner_*.json. The fact that E3-held-out got 200 steps and the others 50 is a selection artifact, not a design.
- Metrics: agreement = fraction of pairs where sign(s(A)-s(B)) matches the judge's side (resp. truth; exact ties count 0.5); Kendall tau-b of score difference vs the A-signed 4-level judge rating; AUROC of score difference for judge direction (needs both directions, judge picks A in 86%/98%/92% of E3/T2/L3 so this is fragile). Truth: E3 noise pairs -> baseline (zshift12 pairs excluded, 64/96 pairs), T2 -> 1.129 um map (all 48; using per-frame label AP where available, 24 pairs, baseline agreement 0.750), L3 -> per-frame held-out AP (ties excluded).
- Bootstrap CIs resample pairs; frames overlap spatially in E3/T2 and L3 reuses the same 48 frames for several members, so CIs are optimistic. Judge-agreement ceilings are low because the judge picks A most of the time in all sets.

## Baseline (un-fine-tuned D2, blur 0)
| set | n | agree judge | agree truth (n) | tau vs 4-level judge | AUROC judge direction |
|---|---|---|---|---|---|
| E3 | 96 | 0.896 [0.833,0.948] | 0.984 [0.951,1.000] (64) | 0.607 | 0.936 |
| T2 | 48 | 0.812 [0.708,0.917] | 0.792 [0.667,0.896] (48) | 0.510 | 0.979 |
| L3 | 96 | 0.802 [0.719,0.875] | 0.740 [0.646,0.823] (96) | 0.369 | 0.771 |

## Leave-one-set-out (train on the other two; fine-tuned = mean of 3 seeds; delta from the 3-seed ensemble diff, 95% CI)
| held-out | train pairs | lr/steps | judge agree: base -> FT (delta CI) | truth agree: base -> FT (delta CI) | tau: base -> FT |
|---|---|---|---|---|---|
| E3 | 144 | 1e-4/200 | 0.896 -> 0.896 (+0.010 [-0.021,+0.052]) | 0.984 -> 0.969 (-0.016 [-0.050,0.000]) | 0.607 -> 0.591 |
| T2 | 192 | 1e-4/50 | 0.812 -> 0.750 (-0.083 [-0.167,-0.021]) | 0.792 -> 0.729 (-0.083 [-0.167,-0.021]) | 0.510 -> 0.473 |
| L3 | 144 | 1e-4/50 | 0.802 -> 0.861 (+0.052 [0.000,+0.104]) | 0.740 -> 0.778 (+0.031 [-0.021,+0.083]) | 0.369 -> 0.414 |

## Within-set 4-fold CV by frame (in-distribution reference; trained only on the other 3 folds of that set, config of the all-sets inner split)
| set | judge agree: base -> CV (delta CI) | truth agree: base -> CV | tau: base -> CV |
|---|---|---|---|
| E3 | 0.896 -> 0.917 (+0.021 [-0.021,+0.062]) | 0.984 -> 1.000 | 0.607 -> 0.647 |
| T2 | 0.812 -> 0.938 (+0.125 [+0.042,+0.208]) | 0.792 -> 0.917 | 0.510 -> 0.503 |
| L3 | 0.802 -> 0.854 (+0.052 [-0.021,+0.125]) | 0.740 -> 0.812 | 0.369 -> 0.439 |
(T2 CV folds are by frame but adjacent frames overlap by up to 50%, so that +0.125 is optimistic.)

## Learning curve (learning_curve.png; held-out set, trained on subsamples of the other two sets, 3 seeds)
| held-out | n train | agree judge | agree truth |
|---|---|---|---|
| E3 | 25 / 50 / 100 / 144 | 0.851 / 0.878 / 0.903 / 0.896 | 0.927 / 0.943 / 0.979 / 0.969 |
| T2 | 25 / 50 / 100 / 192 | 0.743 / 0.736 / 0.715 / 0.750 | 0.722 / 0.715 / 0.694 / 0.729 |
| L3 | 25 / 50 / 100 / 144 | 0.840 / 0.816 / 0.844 / 0.861 | 0.771 / 0.747 / 0.774 / 0.778 |
Baselines: judge 0.896 / 0.812 / 0.802; truth 0.984 / 0.792 / 0.740. Only E3 shows a (saturating, baseline-level) trend; T2 is below baseline at every size; L3 is above baseline at every size but flat within noise. Extrapolation: no sign of a still-rising curve at the full sets; a power-law fit on this data would not be meaningful.

## Regression checks (all-sets fine-tuned model, 1e-4/50 steps vs original D2)
| check | original | fine-tuned |
|---|---|---|
| LimeGS OOF AUROC (pooled; per fold orig / FT) | 0.9900 (.992 .990 .995 .988 .984) | 0.9910 (.993 .990 .998 .989 .984) |
| T3 nulls: real logit loc0 / loc3 | +5.47 / +13.25 | +6.68 / +14.10 |
| T3 nulls: worst null (block64/depthperm/colshift) loc0 | -4.75 | -4.12 |
| T3 min(real) - max(null) | 10.22 | 10.80 (all 6 real>null comparisons still separated) |
| T4 real+dup vs null AUROC (104 tiles, mean of 3x3 windows, blur 0) | 0.935 | 0.923 |
| T4 Spearman with Fable rating (real tiles) | +0.578 | +0.559 |
| E3 Spearman(D2 diff, ink-fraction diff), noise20 / noise40 (64 frames) | -0.56 / -0.47 | -0.69 / -0.58 |
| same on the 32 frames not in the judged checkerboard | -0.64 / -0.48 | -0.72 / -0.62 |
| E3 zshift12 Spearman / base wins | +0.12 / 45% | +0.05 / 52% |
Note E3, T2 and L3 frames were in the fine-tuning set of this model, so the E3 rows are in-sample for the 32 judged frames (the unjudged 32 are neighbours overlapping them). The model forgets nothing measurable; the leaning on ink amount is not reduced and is slightly larger (it prefers low-ink noise maps more strongly, matching the judge's E3 preferences, which in E3 coincide with lower ink). In-sample agreement of the final model (E3 0.94, T2 0.83, L3 0.89 with judge) shows only small fitting at 50 steps.

## Deviations / caveats
- Compute (GPU shared at ~96% by other jobs, ~0.4-0.6 s/step) forced small batches (8 pairs + 16 LimeGS windows) and max 200 steps; "few hundred steps" was only reached for the E3-held-out config. Steps were chosen by the inner split, which preferred very short fine-tuning (50 steps) for 3 of 4 configs, i.e. the model barely moved; more steps with this recipe were not better on the inner split.
- Within-set CV used the config picked on the pooled all-sets inner split (which includes that set's training frames only through the inner train part, so mild leakage of hyperparameter choice across sets; reference only). LOSO configs never used the held-out set.
- Seeds vary subsample and batch order only; the 3 seeds are not independent evidence. Single inner split (no repeats), small validation sets (35-59 pairs), so selection itself is noisy.
- 5-fold ensemble used throughout; blur 0 only (no blur variants run).
- The judge preferring A in 86-98% of pairs makes "agreement" easy for a score that always picks A (E3 baseline agreement .896 is close to the judge's A rate .865 + ties); tau and truth agreement are more informative than judge agreement for E3 and T2.
