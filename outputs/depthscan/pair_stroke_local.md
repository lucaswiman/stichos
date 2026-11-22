# PHerc0841 nearby confidence-matched sensitivity check

This secondary check was specified after the primary analysis. The pair list was frozen before reading native Tequila scores or label coverage for these pairs. The broader cohort includes the primary matched pairs.

Within each holdout frame, match each LetterSeg proposal to an eligible 8×8 control with a LetterSeg score below 0.50 and the same 0.01-wide fine Argus confidence bin. Require 16 to 128 pixels of Euclidean separation and use the nearest free control. Process primary proposals first, then all remaining prequota proposals. Process each group in row-major order and use row-major order for distance ties. Matching uses each control once per frame. Both coordinates use the primary guarded support and 64-pixel proximity to fine Argus confidence anchors.

| Holdout proposals | Sites matched | Distance px, min / median / 90th / max | Mean absolute Argus difference |
|---|---:|---:|---:|
| primary | 131/154 (85.1%) | 17.9 / 71.6 / 104.3 / 126.5 | 0.0031 |
| prequota | 425/767 (55.4%) | 16.0 / 72.4 / 114.2 / 126.5 | 0.0033 |

Differences subtract the nearby control and weight each informative frame equally. Label precision uses only pixel offsets within the 8×8 square covered by the certainty mask on both sides of each pair. Brackets give 95% paired frame bootstrap intervals and p-values use one-sided block sign flips.

| Holdout proposals | Native Tequila difference | Team label precision difference | Jointly labelled pairs (pixels per arm) |
|---|---:|---:|---:|
| primary | +0.0345 [-0.0072, +0.0804], n=6, p=0.109 | +0.5703, n=1 (descriptive) | 4 (256) |
| prequota | +0.0242 [-0.0072, +0.0631], n=6, p=0.156 | +0.5703, n=1 (descriptive) | 4 (256) |
