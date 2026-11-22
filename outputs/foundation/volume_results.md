# Native CT completion and deposit transfer

The native-coordinate pretraining inventory covers 32 training scroll records and 2,921 tissue-rich cubes at nominal 9.6 µm. Each object contributed up to 12 original CT chunks. Two chunks per object were reserved for pretext evaluation. PHerc0841, PHerc1447 and PHerc1451 were excluded from sampling. This is sparse sampling across the training corpus. Each run used 5,000 batches of eight cubes, the same compact 3D encoder, and three random seeds.

## Transfer on registered surface stacks

Each cell is mean certainty-masked average precision over the three seeds. Both donor budgets measure labelled regions from PHerc0814 and PHerc0009B. Each model had 400 supervised updates. All comparisons use the same target pixels. Mean AP describes these labelled regions, whose prevalence is 0.238 and 0.269 respectively.

| Pretraining | 10% labels, 0841 / 1447 | 100% labels, 0841 / 1447 | 10% mean change from scratch |
|---|---:|---:|---:|
| scratch | 0.295 / 0.268 | 0.270 / 0.268 | +0.000 |
| cube | 0.265 / 0.271 | 0.263 / 0.267 | -0.013 |
| displaced | 0.275 / 0.271 | 0.272 / 0.267 | -0.009 |
| multihole | 0.281 / 0.270 | 0.264 / 0.264 | -0.006 |
| shuffle | 0.253 / 0.261 | 0.245 / 0.269 | -0.024 |
| same_scan_shuffle | 0.269 / 0.266 | 0.256 / 0.267 | -0.014 |
| deposit | 0.281 / 0.269 | 0.269 / 0.262 | -0.006 |
| deposit_shift | 0.259 / 0.260 | 0.246 / 0.271 | -0.022 |

## What the pretext learned

The centre task removes a 16³ cube from 48³ measured voxels. The displaced task moves the hole. The multihole variant removes eight 8³ holes with the same total target volume. Models predict measured voxel intensities and deviations from their local 4³ token means. Every prediction used for ink scoring receives the complete measured input.

For the fixed centre, held-out loss averaged **0.266** for real context, **0.488** for unrelated context from the same acquisition, and **0.488** for unrelated context across the training mixture. All three losses evaluate intact validation context with the same hole. The analytic local tangent interpolation gave **0.326** on the same cubes.

The deposit arm regresses soft 3D occupancy from a published Paris 4 model on 240 geometrically nonoverlapping cubes. The negative control exchanges targets between examples in a batch. Its teacher used ink labels from PHerc0841, so that object's result permits indirect exposure. Selection enriched tissue with some predicted ink. The selected cubes provide no independent 3D ink truth. [Published teacher](https://huggingface.co/scrollprize/ink_3d_dino_guided)

## Features in original 3D space

A separate frozen probe applies each encoder directly to 96³ world-coordinate CT cubes and trilinearly reads its features at the registered mesh. This matches the native-coordinate DINOvol probe and uses the same sampled donor pixels, fixed logistic regression and valid target mask. These rows use a linear mesh readout. The table above instead fine-tunes using the observed surface stack.

| Encoder | 10% labels, 0841 / 1447 | 100% labels, 0841 / 1447 |
|---|---:|---:|
| scratch | 0.248 / 0.297 | 0.241 / 0.260 |
| cube | 0.238 / 0.271 | 0.233 / 0.269 |
| displaced | 0.240 / 0.272 | 0.237 / 0.270 |
| multihole | 0.243 / 0.263 | 0.238 / 0.265 |
| same_scan_shuffle | 0.234 / 0.276 | 0.230 / 0.273 |
| deposit | 0.235 / 0.272 | 0.245 / 0.266 |
| deposit_shift | 0.238 / 0.266 | 0.231 / 0.276 |

## Decision

No volumetric arm met the predeclared low-label gain and full-label retention criteria. This pilot does not support increasing the training budget on its evidence.

The machine-readable summary includes frozen surface readouts, each seed's change, and paired 95% spatial block intervals using 500 paired resamples of 1,024-pixel regions within each scroll. Only two evaluation objects were available. [All metrics](volume_summary.json) · [Training inventory](cube_inventory.json) · [Analytic controls](cube_interpolation.json)

## Reproduce

```bash
for task in corpus deposits; do .venv/bin/python -I code/foundation/ct_cubes.py "$task"; done
.venv/bin/python -I code/foundation/train_cubes.py
.venv/bin/python -I code/foundation/world_cubes.py
.venv/bin/python -I code/foundation/cube_interpolation.py
.venv/bin/python -I code/foundation/deposit_check.py
.venv/bin/python -I code/foundation/report_cubes.py
```

The shared surface dataset and the DINO world coordinates must be prepared first. [Surface experiment](surface_results.md) · [DINOvol experiment](dino_results.md)
