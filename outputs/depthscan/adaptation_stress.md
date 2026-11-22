# Archived adaptation stress test

The checkpoint selection, layout search and held-out input-order comparison follow the [fixed stress-test protocol](adaptation_stress_protocol.md). The rank of 1 identifies an intact result above all 31 rearranged searches.

## Labelled w058 and w060

| Cached map | Maximum mean letter contrast (rank, setting) | Matched contrast gain (rank, setting) | Certainty-mask AUC / AP |
|---|---|---|---|
| Raw Argus, normal input | +0.049 (1/32, w058 at 1536 px) | Reference | 0.810 / 0.670 |
| Raw Argus, reversed input | -0.019 (32/32, w060 at 1024 px) | +0.010 (25/32, w060 at 1024 px) | 0.480 / 0.233 |
| High-LR extend, step 50, normal input | +0.083 (1/32, w058 at 1024 px) | +0.106 (1/32, w060 at 1024 px) | 0.730 / 0.469 |
| High-LR null-trained, step 50, normal input | +0.046 (1/32, w058 at 1536 px) | +0.051 (1/32, w060 at 1024 px) | 0.660 / 0.440 |

The joint negative-control search reached +0.083 (1/32, w058 at 1024 px). Its rearranged 95th percentile was +0.032.

## Held-out w062

| Cached map | Maximum mean letter contrast (rank, setting) | Matched contrast gain (rank, setting) |
|---|---|---|
| Raw Argus, normal input | +0.041 (1/32, w062 at 1536 px) | Reference |
| Raw Argus, reversed input | +0.002 (25/32, w062 at 1536 px) | -0.010 (30/32, w062 at 1024 px) |
| High-LR extend, step 50, normal input | +0.061 (1/32, w062 at 1024 px) | +0.060 (1/32, w062 at 1024 px) |
| High-LR null-trained, step 50, normal input | +0.055 (1/32, w062 at 1536 px) | +0.044 (1/32, w062 at 1024 px) |
| High-LR extend, step 150, normal input | +0.042 (1/32, w062 at 1024 px) | +0.040 (4/32, w062 at 1024 px) |
| High-LR extend, step 150, reversed input | +0.018 (6/32, w062 at 1024 px) | +0.027 (3/32, w062 at 1024 px) |

The joint negative-control search reached +0.018 (10/32, w062 at 1024 px). Its rearranged 95th percentile was +0.027.

## Interpretation

High-LR extend, step 50, normal input reached arrangement rank 1/32 and matched gain rank 1/32. Its average precision changed from 0.670 to 0.469.
High-LR null-trained, step 50, normal input reached arrangement rank 1/32 and matched gain rank 1/32. Its average precision changed from 0.670 to 0.440.

The archived adapted run on physically reversed inputs had an intact rank of 6/32 on w062. The fold A scorer also supplied the training signal in the archived adaptation. These tests measure spatial organization relative to tile rearrangements. Evidence of reconstruction improvement requires support from CT controls and evaluation data independent of the letter score. The certainty mask evaluates only its labelled pixels. w062 was held out from training and informed the historical choice of checkpoints.

## Registered stroke agreement

Each estimate averages the 1024-pixel frames. The value in parentheses averages the same comparisons after four 128-pixel shifts.

| Winding | Cached map | With raw normal-order Argus | With Tequila |
|---|---|---:|---:|
| w058 | Raw Argus, normal input | Reference | 0.426 (-0.001) |
| w058 | Raw Argus, reversed input | 0.042 (0.023) | 0.070 (0.013) |
| w058 | High-LR extend, step 50, normal input | 0.564 (0.003) | 0.304 (0.020) |
| w058 | High-LR null-trained, step 50, normal input | 0.428 (0.014) | 0.275 (0.016) |
| w060 | Raw Argus, normal input | Reference | 0.341 (0.015) |
| w060 | Raw Argus, reversed input | 0.090 (0.011) | 0.064 (0.022) |
| w060 | High-LR extend, step 50, normal input | 0.436 (0.007) | 0.251 (0.016) |
| w060 | High-LR null-trained, step 50, normal input | 0.388 (0.005) | 0.210 (0.018) |
| w062 | Raw Argus, normal input | Reference | 0.360 (0.037) |
| w062 | Raw Argus, reversed input | 0.058 (0.008) | 0.058 (0.013) |
| w062 | High-LR extend, step 50, normal input | 0.483 (0.031) | 0.263 (0.032) |
| w062 | High-LR null-trained, step 50, normal input | 0.408 (0.027) | 0.207 (0.023) |
| w062 | High-LR extend, step 150, normal input | 0.096 (0.014) | 0.082 (0.014) |
| w062 | High-LR extend, step 150, reversed input | 0.019 (0.006) | 0.005 (0.007) |
