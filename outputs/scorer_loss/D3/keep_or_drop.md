# Keep-or-drop: judge labels in L (spec section 3)

Held-out generator types, Kendall tau of the L value with truth or judge (L trained without judge labels = Lnj; with = Lj). Types: E3 noise ladder (truth: baseline > noise20 > noise40, 192 items); T2 pairs (score difference vs blind judge call, 48); 104 Fable-rated tiles (Scroll 1, scored as 3x3 windows, 'rating' vs mean window value); L3 held-out frames (3 held-out segments, 10 members; truth per-frame AP). P3 maps / A2 region labels deliberately not used.

| type | tau Lnj | tau Lj | change |
|---|---|---|---|
| e3_noise | 0.224 | 0.231 | +0.007 |
| t2_judge | 0.439 | 0.431 | -0.007 |
| s104_fable | 0.632 | 0.641 | +0.009 |
| l3_heldout | 0.633 | 0.561 | -0.072 |

Mean change -0.016 (need >= +0.03); worst type -0.072 (need >= -0.03); Spearman(score diff, ink-fraction diff) on E3 noise40: -0.573 -> -0.676 (change -0.103, must not fall by more than 0.05).

**Decision: DROP judge labels.** L ships without judge labels; the judge stays an evaluator. (Lj gates for reference: G2 n20 51, n40 60, zshift 43; G4 rho 0.96; T2 37/48 which fails G5.)