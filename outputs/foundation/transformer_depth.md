# How the transformer reads through the sheet

The 4 × 8 × 8 tokenizer preserves four positions through the 16-voxel sheet stack. We tested a uniform average of four per-depth ink logits, learned softmax weights for those logits at each output pixel, and a residual function of the sixteen original CT samples at that pixel. The raw-only row fits that same per-pixel function. All settings use donor-only supervision, three paired seeds and 400 ink updates.

| Model | Low-label AP, PHerc0841 / PHerc1447 | Full-label AP, PHerc0841 / PHerc1447 |
|---|---:|---:|
| raw | 0.241 / 0.266 | 0.239 / 0.264 |
| scratch uniform | 0.258 / 0.256 | 0.241 / 0.263 |
| outpaint uniform | 0.299 / 0.291 | 0.236 / 0.262 |
| scratch attention | 0.261 / 0.263 | 0.241 / 0.264 |
| outpaint attention | 0.281 / 0.271 | 0.237 / 0.262 |
| scratch skip | 0.289 / 0.262 | 0.241 / 0.265 |
| outpaint skip | 0.297 / 0.309 | 0.241 / 0.264 |

## Paired AP changes

| Comparison | Budget | PHerc0841, change [95%] | PHerc1447, change [95%] |
|---|---|---:|---:|
| outpaint skip minus scratch skip | low | +0.008 [-0.020, +0.054] | +0.047 [+0.023, +0.073] |
| outpaint skip minus scratch skip | full | -0.000 [-0.002, +0.001] | -0.001 [-0.003, +0.001] |
| outpaint skip minus raw | low | +0.056 [+0.014, +0.111] | +0.043 [+0.011, +0.080] |
| outpaint skip minus raw | full | +0.002 [-0.017, +0.025] | +0.000 [-0.019, +0.019] |
| outpaint skip minus outpaint attention | low | +0.015 [-0.009, +0.044] | +0.038 [+0.015, +0.064] |
| outpaint skip minus outpaint attention | full | +0.004 [-0.021, +0.039] | +0.001 [-0.015, +0.015] |
| outpaint attention minus outpaint uniform | low | -0.017 [-0.043, +0.002] | -0.021 [-0.044, -0.003] |
| outpaint attention minus outpaint uniform | full | +0.000 [-0.001, +0.001] | +0.000 [-0.001, +0.001] |
| outpaint attention minus scratch attention | low | +0.020 [-0.019, +0.061] | +0.007 [-0.039, +0.045] |
| outpaint attention minus scratch attention | full | -0.004 [-0.008, +0.002] | -0.002 [-0.005, +0.003] |
| outpaint uniform minus scratch uniform | low | +0.041 [-0.012, +0.109] | +0.035 [-0.014, +0.074] |
| outpaint uniform minus scratch uniform | full | -0.005 [-0.009, +0.000] | -0.001 [-0.005, +0.004] |
| scratch skip minus raw | low | +0.048 [+0.018, +0.081] | -0.004 [-0.035, +0.031] |
| scratch skip minus raw | full | +0.002 [-0.016, +0.024] | +0.001 [-0.017, +0.019] |

The primary outpaint-plus-raw comparison gained +0.027 mean AP at the low label budget, with gains on both scrolls in 1/3 seeds. The worst full-budget change was -0.001. Intervals use 500 paired spatial resamples within each scroll. [Per-seed results and scale-up criteria](transformer_depth_run/summary.json)
