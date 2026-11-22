# Does the score localize ink inside each crop?

Every model was evaluated on the same central 32 × 32 labelled area inside each held-out 64 × 64 score map. We displaced the predictions by 16 pixels in each of four cardinal directions and averaged the four AP values. This preserves position within each 8 × 8 output tile. All displaced pixels come from the same real crop, without padding or wraparound. Neighbouring positions may contain the same stroke. Intervals use 500 paired spatial block resamples, averaging over the three fixed training seeds where applicable. Argus supplies a positive control with different training exposure.

| Model | Target | Aligned AP | Shifted AP | Difference [95% interval] |
|---|---|---:|---:|---:|
| Argus | PHerc0841 | 0.854 | 0.812 | +0.042 [+0.024, +0.064] |
| Argus | PHerc1447 | 0.667 | 0.642 | +0.024 [+0.014, +0.031] |
| scratch low | PHerc0841 | 0.248 | 0.246 | +0.002 [-0.011, +0.009] |
| scratch low | PHerc1447 | 0.284 | 0.283 | +0.002 [-0.006, +0.011] |
| outpaint low | PHerc0841 | 0.296 | 0.296 | +0.000 [-0.012, +0.014] |
| outpaint low | PHerc1447 | 0.305 | 0.303 | +0.001 [-0.005, +0.011] |
| scratch full | PHerc0841 | 0.262 | 0.261 | +0.001 [-0.016, +0.029] |
| scratch full | PHerc1447 | 0.280 | 0.278 | +0.003 [-0.009, +0.013] |
| outpaint full | PHerc0841 | 0.266 | 0.264 | +0.002 [-0.015, +0.031] |
| outpaint full | PHerc1447 | 0.279 | 0.276 | +0.002 [-0.009, +0.013] |
| expanded outpaint low | PHerc0841 | 0.304 | 0.298 | +0.005 [-0.009, +0.019] |
| expanded outpaint low | PHerc1447 | 0.288 | 0.283 | +0.005 [-0.000, +0.012] |
| expanded outpaint full | PHerc0841 | 0.275 | 0.272 | +0.003 [-0.012, +0.036] |
| expanded outpaint full | PHerc1447 | 0.278 | 0.274 | +0.004 [-0.006, +0.015] |
| long outpaint low | PHerc0841 | 0.288 | 0.281 | +0.007 [-0.011, +0.028] |
| long outpaint low | PHerc1447 | 0.280 | 0.281 | -0.001 [-0.007, +0.005] |
| long outpaint full | PHerc0841 | 0.273 | 0.275 | -0.002 [-0.013, +0.014] |
| long outpaint full | PHerc1447 | 0.288 | 0.287 | +0.001 [-0.010, +0.010] |
| expanded long outpaint low | PHerc0841 | 0.286 | 0.295 | -0.009 [-0.020, +0.003] |
| expanded long outpaint low | PHerc1447 | 0.320 | 0.311 | +0.009 [+0.001, +0.016] |
| expanded long outpaint full | PHerc0841 | 0.285 | 0.282 | +0.004 [-0.011, +0.026] |
| expanded long outpaint full | PHerc1447 | 0.275 | 0.273 | +0.002 [-0.009, +0.013] |
| scratch at 3,856 full-label updates | PHerc0841 | 0.348 | 0.352 | -0.005 [-0.013, +0.001] |
| scratch at 3,856 full-label updates | PHerc1447 | 0.278 | 0.276 | +0.002 [-0.005, +0.007] |
| outpaint at 3,856 full-label updates | PHerc0841 | 0.371 | 0.370 | +0.001 [-0.002, +0.003] |
| outpaint at 3,856 full-label updates | PHerc1447 | 0.292 | 0.292 | -0.000 [-0.005, +0.003] |

[Exact per-seed and per-shift data](transformer_alignment.json)
