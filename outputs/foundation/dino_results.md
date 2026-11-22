# Frozen DINOvol ink transfer

This is a donor-only shallow-probe comparison. The labelled objects used for fitting were PHerc. 0814 and PHerc. 0009B. The held-out labels came from PHerc. 0841 w00 and PHerc. 1447 w058/w060. Certainty mask pixels with readable annotations were scored on the shared central 64 × 64 points of each evaluation crop. The checkpoint was pretrained on fine acquisitions from both donor objects. The published inventory excludes the two evaluation objects. [Released teacher and scan inventory](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500)

The 10% budget is one selected region per donor object and the 100% budget is ten. Each probe uses up to 512 marked pixels per selected crop, identical pixels within each comparison, and logistic regression on standardized features with the same fixed L2 coefficient. Random backbone rows show mean metrics across seeds 417, 812 and 1997. The raw path uses the 16 ordered attenuation samples at each pixel. The additive raw ablation lets the frozen representation access those profiles per pixel.

## Shared surface contexts

The released 215.9M-parameter 8³-token model saw the complete measured 16 × 128 × 128 slab. Its final two token-depth planes were averaged and sampled bilinearly at ink-pixel centers. Donor renders use native 9.362 µm on PHerc. 0814 and 8.640 µm on PHerc. 0009B. Evaluation uses 9.6 µm. Slabs were clipped at 200 and then normalized per crop with percentiles 1 and 99, median and MAD. The official context was cubic and its source scans were 2.215–2.401 µm.

| Context | Donor regions % | Features | PHerc. 0841 AP / AUC | PHerc. 1447 AP / AUC |
| --- | --- | --- | --- | --- |
| surface | 10 | Raw CT profiles | 0.240 / 0.508 | 0.277 / 0.518 |
| surface | 10 | Random backbone | 0.248 / 0.516 | 0.287 / 0.536 |
| surface | 10 | DINOvol | 0.262 / 0.564 | 0.312 / 0.579 |
| surface | 10 | Random backbone + raw | 0.249 / 0.519 | 0.287 / 0.537 |
| surface | 10 | DINOvol + raw | 0.263 / 0.566 | 0.311 / 0.579 |
| surface | 100 | Raw CT profiles | 0.226 / 0.488 | 0.257 / 0.471 |
| surface | 100 | Random backbone | 0.268 / 0.546 | 0.285 / 0.509 |
| surface | 100 | DINOvol | 0.245 / 0.533 | 0.312 / 0.551 |
| surface | 100 | Random backbone + raw | 0.267 / 0.547 | 0.289 / 0.511 |
| surface | 100 | DINOvol + raw | 0.244 / 0.533 | 0.314 / 0.553 |

## Registered CT cubes

World-axis cubes were each 96³ at 9.6 µm per axis, sampled from the original scan. DINOvol features were interpolated trilinearly at the mesh position of each labelled UV pixel. We refit each surface and raw baseline on precisely the same central donor pixels as the world-feature probes. The cube condition uses independently normalized original CT. The surface condition uses the clipped surface render.

1,051,430 of 1,051,434 registered evaluation pixels had valid cube projection. Original-scan CT sampled at four UV locations per segment agreed with the central rendered attenuation layer.

| Context | Donor regions % | Features | PHerc. 0841 AP / AUC | PHerc. 1447 AP / AUC |
| --- | --- | --- | --- | --- |
| shared | 10 | Raw CT profiles | 0.224 / 0.491 | 0.259 / 0.490 |
| shared | 100 | Raw CT profiles | 0.238 / 0.509 | 0.266 / 0.486 |
| surface | 10 | Random backbone | 0.239 / 0.495 | 0.266 / 0.500 |
| surface | 10 | DINOvol | 0.243 / 0.537 | 0.280 / 0.496 |
| surface | 10 | Random backbone + raw | 0.238 / 0.498 | 0.266 / 0.501 |
| surface | 10 | DINOvol + raw | 0.244 / 0.537 | 0.280 / 0.497 |
| surface | 100 | Random backbone | 0.273 / 0.549 | 0.280 / 0.507 |
| surface | 100 | DINOvol | 0.239 / 0.521 | 0.308 / 0.546 |
| surface | 100 | Random backbone + raw | 0.273 / 0.549 | 0.282 / 0.509 |
| surface | 100 | DINOvol + raw | 0.240 / 0.522 | 0.309 / 0.547 |
| world | 10 | Random backbone | 0.219 / 0.465 | 0.284 / 0.521 |
| world | 10 | DINOvol | 0.258 / 0.546 | 0.279 / 0.531 |
| world | 10 | Random backbone + raw | 0.219 / 0.468 | 0.279 / 0.517 |
| world | 10 | DINOvol + raw | 0.259 / 0.547 | 0.279 / 0.530 |
| world | 100 | Random backbone | 0.287 / 0.588 | 0.265 / 0.483 |
| world | 100 | DINOvol | 0.301 / 0.635 | 0.311 / 0.541 |
| world | 100 | Random backbone + raw | 0.288 / 0.588 | 0.265 / 0.479 |
| world | 100 | DINOvol + raw | 0.302 / 0.637 | 0.309 / 0.536 |

## Paired AP differences

Each interval uses 2,000 paired resamples of 512-pixel spatial blocks within each scroll. PHerc. 1447 block identifiers include segment identity. Exact AP supplies the point estimate. For the bootstrap, each model uses 4,096 rank bins. The small number of independent physical objects limits generalization from these intervals.

| Input data | Held-out scroll | Blocks | Donor regions % | Context | Baseline | ΔAP | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| surface | PHerc0841 | 15 | 10 | surface | raw CT profiles | +0.021 | [-0.022, +0.114] |
| surface | PHerc0841 | 15 | 10 | surface | same random backbone, mean across seeds | +0.014 | [-0.029, +0.095] |
| surface | PHerc0841 | 15 | 10 | surface | DINOvol alone | +0.001 | [-0.005, +0.004] |
| surface | PHerc0841 | 15 | 100 | surface | raw CT profiles | +0.019 | [-0.022, +0.095] |
| surface | PHerc0841 | 15 | 100 | surface | same random backbone, mean across seeds | -0.024 | [-0.073, +0.046] |
| surface | PHerc0841 | 15 | 100 | surface | DINOvol alone | -0.001 | [-0.005, +0.003] |
| surface | PHerc1447 | 39 | 10 | surface | raw CT profiles | +0.035 | [-0.006, +0.082] |
| surface | PHerc1447 | 39 | 10 | surface | same random backbone, mean across seeds | +0.025 | [-0.019, +0.073] |
| surface | PHerc1447 | 39 | 10 | surface | DINOvol alone | -0.001 | [-0.003, +0.001] |
| surface | PHerc1447 | 39 | 100 | surface | raw CT profiles | +0.055 | [+0.014, +0.100] |
| surface | PHerc1447 | 39 | 100 | surface | same random backbone, mean across seeds | +0.027 | [-0.026, +0.079] |
| surface | PHerc1447 | 39 | 100 | surface | DINOvol alone | +0.002 | [-0.001, +0.005] |
| world | PHerc0841 | 15 | 10 | world | raw CT profiles | +0.033 | [-0.001, +0.078] |
| world | PHerc0841 | 15 | 10 | world | same random backbone, mean across seeds | +0.038 | [-0.002, +0.091] |
| world | PHerc0841 | 15 | 10 | world | DINOvol alone | +0.001 | [-0.003, +0.006] |
| world | PHerc0841 | 15 | 10 | world | matched surface DINOvol | +0.014 | [-0.054, +0.073] |
| world | PHerc0841 | 15 | 10 | surface | raw CT profiles | +0.019 | [-0.017, +0.074] |
| world | PHerc0841 | 15 | 10 | surface | same random backbone, mean across seeds | +0.004 | [-0.031, +0.055] |
| world | PHerc0841 | 15 | 10 | surface | DINOvol alone | +0.000 | [-0.003, +0.004] |
| world | PHerc0841 | 15 | 100 | world | raw CT profiles | +0.063 | [+0.031, +0.115] |
| world | PHerc0841 | 15 | 100 | world | same random backbone, mean across seeds | +0.014 | [-0.020, +0.073] |
| world | PHerc0841 | 15 | 100 | world | DINOvol alone | +0.001 | [-0.001, +0.005] |
| world | PHerc0841 | 15 | 100 | world | matched surface DINOvol | +0.062 | [+0.032, +0.105] |
| world | PHerc0841 | 15 | 100 | surface | raw CT profiles | +0.002 | [-0.031, +0.044] |
| world | PHerc0841 | 15 | 100 | surface | same random backbone, mean across seeds | -0.034 | [-0.080, +0.007] |
| world | PHerc0841 | 15 | 100 | surface | DINOvol alone | +0.001 | [-0.001, +0.004] |
| world | PHerc1447 | 39 | 10 | world | raw CT profiles | +0.021 | [-0.016, +0.071] |
| world | PHerc1447 | 39 | 10 | world | same random backbone, mean across seeds | -0.005 | [-0.041, +0.045] |
| world | PHerc1447 | 39 | 10 | world | DINOvol alone | -0.001 | [-0.003, +0.002] |
| world | PHerc1447 | 39 | 10 | world | matched surface DINOvol | -0.001 | [-0.051, +0.055] |
| world | PHerc1447 | 39 | 10 | surface | raw CT profiles | +0.022 | [-0.016, +0.073] |
| world | PHerc1447 | 39 | 10 | surface | same random backbone, mean across seeds | +0.014 | [-0.030, +0.068] |
| world | PHerc1447 | 39 | 10 | surface | DINOvol alone | -0.000 | [-0.002, +0.002] |
| world | PHerc1447 | 39 | 100 | world | raw CT profiles | +0.045 | [+0.005, +0.093] |
| world | PHerc1447 | 39 | 100 | world | same random backbone, mean across seeds | +0.046 | [+0.005, +0.095] |
| world | PHerc1447 | 39 | 100 | world | DINOvol alone | -0.002 | [-0.005, +0.000] |
| world | PHerc1447 | 39 | 100 | world | matched surface DINOvol | +0.003 | [-0.039, +0.048] |
| world | PHerc1447 | 39 | 100 | surface | raw CT profiles | +0.042 | [-0.002, +0.095] |
| world | PHerc1447 | 39 | 100 | surface | same random backbone, mean across seeds | +0.028 | [-0.027, +0.084] |
| world | PHerc1447 | 39 | 100 | surface | DINOvol alone | +0.001 | [-0.000, +0.003] |

The row with DINOvol alone as baseline measures the change from adding the raw skip.
Raw block results and sample sizes are in [the interval data](dino_intervals.json).

[Per-seed surface results](dino_surface_results.json) · [Per-seed cube results](dino_world_results.json) · [UV registration audit](dino_world_registration.json)

## Reproduction

The teacher-only file is `models/dinovol_foundation/teacher.pt`, SHA-256 `e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59`. The implementation uses the local official Villa checkout at `8be8ae6124b7b91ab801414e50417541085db9dd`.

Run the scripts below from the repository root after creating the shared `manifest.json` and CT/label cache.

```sh
.venv/bin/python -I code/foundation/dino_surface.py all
.venv/bin/python -I code/foundation/dino_world.py audit
.venv/bin/python -I code/foundation/dino_world.py cubes
.venv/bin/python -I code/foundation/dino_world_probe.py
.venv/bin/python -I code/foundation/dino_report.py
```

[Separate finest-scan prototype check](dino_prototype0841.md) · [Buffered fine-mesh confirmation](dino_confirm0841.md)

