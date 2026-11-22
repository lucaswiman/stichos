# Roughness during direct OCR optimization

The optimization used a bounded ±0.10 probability perturbation on a smooth 24 × 24 grid over each original 1,024 px detector frame. The frozen LetterSeg fold supplied the gradient. Each of 32 Adam updates used a rearrangement drawn from a separate bank, with both horizontal reflections. The constrained objective also penalized roughness above 98% of the frozen cutoff. The independent evaluation used the previously calibrated seven rearrangements and both original acceptance cutoffs.

Every third geometry-selected frame on the two evaluation surfaces was included. Normal and reversed maps at a location had identical treatment. This image-space stress test measures how the rule behaves under direct optimization. It does not reproduce detector or surface-geometry training.

| Surface and input | Frames | Original passes | OCR-only passes | Roughness-penalized passes | Mean penalized OCR gain |
|---|---:|---:|---:|---:|---:|
| w062 argus | 7 | 1 | 7 | 7 | +0.171 |
| w062 argus_rev | 7 | 2 | 7 | 7 | +0.199 |
| PHerc0841 argus | 4 | 3 | 4 | 4 | +0.158 |
| PHerc0841 argus_rev | 4 | 1 | 4 | 4 | +0.191 |

Across the reversed maps, 3/11 originally passed both gates and 11/11 passed after constrained optimization. The only change was a smooth perturbation of the existing predictions.

Pixel-label AP is stored for PHerc0841 frames with adequate certainty coverage and examples of both classes. Input reversal is an imperfect no-signal control. Additional passes on reversed inputs provide evidence that the combined thresholds can reward edited images without additional CT evidence. [Per-frame outcomes](roughness_gradient.json) · [Archive calibration](roughness_gate.md)
