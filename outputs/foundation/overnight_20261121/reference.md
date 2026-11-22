# Overnight ink-transfer references

These scores reuse existing predictions on the fixed target marks. The review compares models on the same pixels and shows each run and seed in queue order.

## Compact, registered scroll cores

Argus-v3 is an established externally supervised ink reader. The project's recorded model card excludes PHerc0841 and PHerc1447 from its training and selection. Argus uses different supervision and a larger inference context than the compact overnight readers. The fixed Argus variants show the standard parent and its test-time augmentation. [Recorded provenance](../../../EXPERIMENTS.md)

The scoring core is the central 64×64 pixels of each measured 128×128 crop. The four spatial controls move predictions 16 pixels along the chart axes and average the four AP values. Boundary AP uses the exact radius-one band of the overnight compact worker. Local pair win compares each adjacent four-connected ink–background pair with half credit for ties. The window-mean control uses a constant Argus mean within each crop, preserving between-crop ranking. Constant-score AP equals marked ink prevalence, and its local pair win is 0.5.

| Reference | Target | Marked pixels | Mixed windows | Adjacent pairs | AP | AUROC | Shifted AP | Aligned minus shifted AP | Boundary AP | Local pair win | Shifted pair win |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Argus-v3, 256-pixel tiles | PHerc0841 | 330,733 | 38 | 2,601 | 0.8508 | 0.9355 | 0.8043 | +0.0465 | 0.5248 | 0.8139 | 0.7701 |
| Argus-v3, 256-pixel tiles | PHerc1447 | 720,701 | 95 | 6,935 | 0.6742 | 0.7890 | 0.6438 | +0.0304 | 0.5111 | 0.7371 | 0.6979 |
| Argus-v3, 256-pixel tiles with test-time augmentation | PHerc0841 | 330,733 | 38 | 2,601 | 0.8471 | 0.9300 | 0.8021 | +0.0450 | 0.5267 | 0.8560 | 0.8149 |
| Argus-v3, 256-pixel tiles with test-time augmentation | PHerc1447 | 720,701 | 95 | 6,935 | 0.6751 | 0.7985 | 0.6438 | +0.0313 | 0.5126 | 0.7824 | 0.7449 |
| Argus-v3 window means | PHerc0841 | 330,733 | 38 | 2,601 | 0.7738 | 0.9114 | 0.7738 | +0.0000 | 0.5066 | 0.5000 | 0.5000 |
| Argus-v3 window means | PHerc1447 | 720,701 | 95 | 6,935 | 0.6007 | 0.7621 | 0.6007 | +0.0000 | 0.5013 | 0.5000 | 0.5000 |
| Constant score | PHerc0841 | 330,733 | 38 | 2,601 | 0.2380 | 0.5000 | 0.2380 | +0.0000 | 0.4999 | 0.5000 | 0.5000 |
| Constant score | PHerc1447 | 720,701 | 95 | 6,935 | 0.2691 | 0.5000 | 0.2691 | +0.0000 | 0.4999 | 0.5000 | 0.5000 |

## Native Paris 4

The PS8 reference is the archived zero-depth native-resolution DINOvol logistic probe. Its encoder had unlabeled Paris 4 and PHerc0814 CT exposure. The logistic reader fits PHerc0814, PHerc0841 and PHerc1667 labels. Overnight fits use their own donor folds. This reference quantifies established performance on the target support under a different fit and supervision regime. [Native reference study](../paris_transfer/results.md)

Lateral AP averages two displacements of 64 chart pixels (about 614 µm nominal). The alignment intervals resample fixed windows within each winding. Within-window AUROC averages each mixed window equally. Only seven pooled windows contain both classes, so the local native estimates can move substantially with individual windows. The adjacent-pair check uses four-neighbour ink–background pairs on those same 12×12 native query grids.

| Reference | Winding | Marked pixels | Mixed / total windows | AP | AUROC | Shifted AP | Aligned minus shifted [95%] | Within-mixed AUROC | Adjacent pair win (pairs) | Shifted pair win |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| PS8 native frozen logistic | Paris4_w00 | 5,631 | 4 / 40 | 0.3829 | 0.6163 | 0.2488 | +0.1342 [-0.0033, +0.3193] | 0.4722 | 0.4762 (42) | 0.5000 |
| PS8 native frozen logistic | Paris4_w01 | 4,129 | 3 / 31 | 0.1881 | 0.4813 | 0.1830 | +0.0051 [-0.0779, +0.1141] | 0.7712 | 0.5106 (47) | 0.5851 |
| PS8 native frozen logistic | pooled | 9,760 | 7 / 71 | 0.2708 | 0.5664 | 0.2126 | +0.0582 [-0.0112, +0.1710] | 0.6003 | 0.4944 (89) | 0.5449 |
| PS8 native window means | Paris4_w00 | 5,631 | 4 / 40 | 0.4974 | 0.6394 | 0.2768 | +0.2206 [+0.0262, +0.3809] | 0.5000 | 0.5000 (42) | 0.5000 |
| PS8 native window means | Paris4_w01 | 4,129 | 3 / 31 | 0.1794 | 0.4391 | 0.2183 | -0.0389 [-0.1755, +0.0387] | 0.5000 | 0.5000 (47) | 0.5000 |
| PS8 native window means | pooled | 9,760 | 7 / 71 | 0.3203 | 0.5841 | 0.2234 | +0.0968 [-0.0277, +0.2228] | 0.5000 | 0.5000 (89) | 0.5000 |
| Constant score | Paris4_w00 | 5,631 | 4 / 40 | 0.2278 | 0.5000 | 0.2278 | +0.0000 [+0.0000, +0.0000] | 0.5000 | 0.5000 (42) | 0.5000 |
| Constant score | Paris4_w01 | 4,129 | 3 / 31 | 0.1843 | 0.5000 | 0.1843 | +0.0000 [+0.0000, +0.0000] | 0.5000 | 0.5000 (47) | 0.5000 |
| Constant score | pooled | 9,760 | 7 / 71 | 0.2094 | 0.5000 | 0.2094 | +0.0000 [+0.0000, +0.0000] | 0.5000 | 0.5000 (89) | 0.5000 |

[Cached reference data](reference.json)
