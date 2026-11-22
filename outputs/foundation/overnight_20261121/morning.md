# Morning results · November 21, 2026

Both queues reached their requested durations. The DGX completed 29 native DINOvol fits in 8 h 24 min of successful experiment time. The RTX completed 113 compact-transformer fits in 8 h 16 min. Both finished with zero failed jobs. The evidence for regional ink ranking was stronger than the evidence that any new model could follow a stroke boundary.

## Paris 4 on the DGX

The table gives means across three paired seeds at the exported surface. AP is average precision over all 9,760 marked pixels. The adjacent-pair score is the fraction of immediate ink/background neighbors for which the ink side receives a higher prediction, with half credit for ties. Its support is 89 pairs in seven mixed windows across two windings. The shifted column reads a disjoint CT cube about 614 µm away and scores it against the same marks, averaging the two lateral directions.

| Trainable final blocks | Donor loss | Pooled AP | Adjacent-pair win | Shifted pair win |
|---:|---|---:|---:|---:|
| 0 (reader only) | Ordinary pixel loss | 0.300 | 0.560 | 0.536 |
| 1 | Ordinary pixel loss | 0.317 | 0.571 | 0.612 |
| 1 | Pixel loss plus local ranking | 0.293 | 0.637 | 0.622 |
| 2 | Ordinary pixel loss | 0.326 | 0.551 | 0.574 |
| 2 | Pixel loss plus local ranking | 0.302 | 0.597 | 0.570 |
| 4 | Ordinary pixel loss | 0.316 | 0.485 | 0.578 |
| 4 | Pixel loss plus local ranking | 0.285 | 0.575 | 0.537 |

The one-block local-ranking model is the candidate to replicate. It improved over the matched ordinary-loss model by 6.6 percentage points on adjacent pairs (paired 95% interval −1.1 to +15.2 points). Its gain over its own displaced predictions was 1.5 points (−13.0 to +16.1). These intervals resample the seven mixed windows within windings, sharing draws across seeds and conditions. The 89 adjacent pairs are spatially dependent.

The two-block ordinary-loss model gained 0.026 AP over the frozen reader (paired 95% interval −0.069 to +0.129). Pooled AP masks a winding difference. Adaptation raised AP on w01 from 0.175 to 0.289 and lowered it on w00 from 0.439 to 0.371. As a post-run check, replacing every pixel's prediction with the mean of its own 12 × 12 window **raised pooled AP from 0.326 to 0.363**, with an AP gain of 0.037 [0.011, 0.116]. The window-constant score ties every ink/background pair inside that window. AP intervals use 500 paired whole-window resamples stratified by winding, with the three seeds averaged within each draw.

## PHerc0841 and PHerc1447 on the RTX

For the initial three-seed experiment with target-exposed pretraining, a local reader and the final two blocks adapted with ordinary pixel loss won 51.2% of adjacent pairs on PHerc0841 and 50.0% on PHerc1447. Across the 56 matched trials of boundary-weighted versus ordinary pixel loss, weighting changed pair wins by −0.65 and −0.10 percentage points on average. Across six matched trials of explicit pair ranking, both changes were about −0.75 points. These are descriptive means across related settings and repeated seeds. Some comparisons share a baseline.

The established Argus reader won 81.4% and 73.7% on the same 2,601 and 6,935 adjacent pairs. Its training and inference context differ. The same marks therefore give a measurable localization signal to a reference reader, while the compact transformer results remain close to chance. [Reference scores and exposure](reference.md)

## Decision

Keep the one-block native candidate fixed and test it on additional independent windows containing both marked ink and adjacent bare papyrus. Report both windings and the paired displacement control. The current models have insufficient localization evidence to use their gradients for scoring candidate letter shapes. [All jobs and seeds](review.md) · [Queue completion](status.md) · [Experiment protocol](plan.md)
