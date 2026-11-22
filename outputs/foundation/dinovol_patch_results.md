# Released DINOvol PS6 and PS8 on physically matched native CT

Both backbones processed identical unrotated 120³ native CT cubes and identical mesh points. Each model got its own signed ink prototype from the same labelled Paris 4 pixels at the exported surface. A prototype is the normalized difference between the unit ink and background class-mean embeddings. Trilinear interpolation samples normalized patch features at each UV pixel. No target labels fit the directions.

Paris 4 contributes 1,584 donor labels, including 875 marked ink pixels. Paris 4 held-out cubes are at least 600 µm from all donor cube centers. The two PHerc. 0841 groups are the earlier w00 diagnostic subset and the separate buffered 20260221022814 mesh subset. Their evaluation pixels are exactly paired across checkpoints. The axial offsets follow the previously fixed −57.6 µm setting and its 0/+57.6 µm controls. All input cubes use the same percentile-clipped robust normalization.

The archived official shifted-window backend at commit 494c6b6 strictly loads both released checkpoints. PS6 has 5³-token windows with alternating shifts and a 240³ global crop in training. PS8 has dense attention and a 128³ global crop. Training inventories, steps, and attention differ. Paris 4 is exposed in both self-supervised pretraining inventories. PHerc. 0841 is absent from both documented inventories. [Released PS6](https://huggingface.co/scrollprize/dinovol_v2_ps6_step032350) · [Released PS8](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500) · [Official archived backend](https://github.com/ScrollPrize/dinovol/tree/494c6b666318b91d0474021ddbee6562059e3a86)

| Held-out set | Offset (µm) | Certainty pixels | Blocks | AP prevalence | PS6 AP / AUC | PS8 AP / AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 0841_buffered_mesh | -57.6 | 1,544 | 6 | 0.187 | 0.256 / 0.635 | 0.257 / 0.623 |
| 0841_buffered_mesh | +0.0 | 1,544 | 6 | 0.187 | 0.121 / 0.265 | 0.275 / 0.472 |
| 0841_buffered_mesh | +57.6 | 1,544 | 6 | 0.187 | 0.179 / 0.337 | 0.339 / 0.483 |
| 0841_w00_previous | -57.6 | 5,738 | 16 | 0.293 | 0.270 / 0.474 | 0.278 / 0.428 |
| 0841_w00_previous | +0.0 | 5,738 | 16 | 0.293 | 0.401 / 0.617 | 0.332 / 0.598 |
| 0841_w00_previous | +57.6 | 5,738 | 16 | 0.293 | 0.221 / 0.345 | 0.209 / 0.297 |
| paris_heldout | -57.6 | 2,134 | 15 | 0.378 | 0.552 / 0.582 | 0.611 / 0.732 |
| paris_heldout | +0.0 | 2,134 | 15 | 0.378 | 0.282 / 0.333 | 0.277 / 0.307 |
| paris_heldout | +57.6 | 2,134 | 15 | 0.378 | 0.336 / 0.463 | 0.274 / 0.308 |

[Geometry and split](dinovol_patch_plan.json) · [Full data and provenance](dinovol_patch_results.json)


## Paired AP differences

The interval uses 2,000 draws of paired 384-pixel spatial blocks within each held-out set. Only draws containing marked ink contribute to the interval.

| Held-out set | Offset (µm) | PS6 − PS8 AP | 95% interval |
| --- | --- | --- | --- |
| 0841_buffered_mesh | -57.6 | -0.001 | [-0.383, +0.067] |
| 0841_buffered_mesh | +0.0 | -0.154 | [-0.227, -0.088] |
| 0841_buffered_mesh | +57.6 | -0.160 | [-0.375, -0.001] |
| 0841_w00_previous | -57.6 | -0.008 | [-0.169, +0.079] |
| 0841_w00_previous | +0.0 | +0.069 | [-0.109, +0.296] |
| 0841_w00_previous | +57.6 | +0.013 | [-0.074, +0.061] |
| paris_heldout | -57.6 | -0.059 | [-0.219, +0.092] |
| paris_heldout | +0.0 | +0.005 | [-0.103, +0.111] |
| paris_heldout | +57.6 | +0.062 | [-0.009, +0.206] |

[Paired draws and estimates](dinovol_patch_paired.json)
