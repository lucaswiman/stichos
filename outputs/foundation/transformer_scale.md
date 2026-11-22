# Cubic transformer outpainting scale-up

The cubic outpainting recipe was selected using the original PHerc0841 and PHerc1447 transfer results. This factorial comparison reuses those held-out targets and is exploratory. Each cell uses the same 8×8×8-token ViT, three seeds and 400 downstream updates on the same labelled pixels.

The registered source contains 1,152 measured surface stacks from 6 sources. The mixed condition adds 1,516 axis-selected native CT slabs from 32 scroll records, while assigning half of draws to each source class. Each class samples its objects uniformly. Slabs are observed and can cross sheets. The duration condition increases pretraining from 1,600 to 6,400 updates and rescales the cosine schedule over the longer run.

| Training source and updates | Registered stacks | Native slabs | Registered holdout | Native holdout | SSL wall time by seed (s) |
|---|---:|---:|---:|---:|---:|
| Registered, 1,600 | 1,152 | 0 | 57 | 0 | 10.2, 10.4, 10.6 |
| Mixed, 1,600 | 1,152 | 1,516 | 57 | 291 | 10.8, 9.8, 10.5 |
| Registered, 6,400 | 1,152 | 0 | 57 | 291 | 41.9, 40.8, 43.2 |
| Mixed, 6,400 | 1,152 | 1,516 | 57 | 291 | 42.8, 63.0, 46.4 |

The native holdout uses source CT chunks reserved from the corresponding catalogue volumes. The three scale cells score 290 of the 291 reserved slabs. The remaining slab has no second held-out slab from its object for the wrong-context comparison.

## Held-out ink transfer

The donor budgets contain 64 and 617 labelled crops. AP averages three fixed seeds. The 95% intervals use 500 shared draws of 1,024-pixel spatial blocks inside each evaluation object and quantile-binned AP. The paired changes use identical spatial draws and seeds. PHerc0841 contributes 7 blocks and PHerc1447 contributes 17. The data include per-seed APs, AUROCs, protocols and reconstruction controls.

| Budget | Object | Registered, 1,600 | Mixed, 1,600 | Registered, 6,400 | Mixed, 6,400 | Scratch | Timed Scratch |
|---|---|---:|---:|---:|---:|---:|---:|
| low | PHerc0841 | 0.2774 [0.2019, 0.3424] | 0.2786 [0.2105, 0.3521] | 0.2666 [0.1777, 0.3393] | 0.2804 [0.2083, 0.3381] | 0.2317 [0.1699, 0.3044] | 0.2348 [0.1763, 0.3044] |
| low | PHerc1447 | 0.2892 [0.2401, 0.3490] | 0.2666 [0.2228, 0.3195] | 0.2720 [0.2175, 0.3420] | 0.2897 [0.2349, 0.3522] | 0.2669 [0.2086, 0.3503] | 0.2586 [0.2083, 0.3261] |
| full | PHerc0841 | 0.2411 [0.1931, 0.2730] | 0.2493 [0.1979, 0.2828] | 0.2552 [0.1972, 0.3011] | 0.2576 [0.2005, 0.2945] | 0.2377 [0.1904, 0.2695] | 0.2293 [0.1968, 0.2550] |
| full | PHerc1447 | 0.2662 [0.2117, 0.3262] | 0.2620 [0.2077, 0.3209] | 0.2732 [0.2220, 0.3409] | 0.2621 [0.2080, 0.3243] | 0.2670 [0.2129, 0.3283] | 0.2593 [0.2156, 0.3223] |

## Direct and factorial changes

| Contrast | Budget | Δ AP on PHerc0841 [95%] | Δ AP on PHerc1447 [95%] |
|---|---|---:|---:|
| (Mixed, 1,600) minus (Registered, 1,600) | low | +0.0012 [-0.0309, +0.0335] | -0.0226 [-0.0551, +0.0034] |
| (Mixed, 1,600) minus (Registered, 1,600) | full | +0.0083 [+0.0013, +0.0148] | -0.0042 [-0.0077, -0.0009] |
| (Registered, 6,400) minus (Registered, 1,600) | low | -0.0108 [-0.0461, +0.0313] | -0.0172 [-0.0571, +0.0171] |
| (Registered, 6,400) minus (Registered, 1,600) | full | +0.0142 [-0.0068, +0.0367] | +0.0069 [-0.0040, +0.0219] |
| (Mixed, 6,400) minus (Registered, 1,600) | low | +0.0031 [-0.0306, +0.0506] | +0.0005 [-0.0358, +0.0274] |
| (Mixed, 6,400) minus (Registered, 1,600) | full | +0.0165 [-0.0071, +0.0370] | -0.0042 [-0.0125, +0.0052] |
| (Registered, 6,400) minus (Mixed, 1,600) | low | -0.0120 [-0.0512, +0.0212] | +0.0054 [-0.0233, +0.0416] |
| (Registered, 6,400) minus (Mixed, 1,600) | full | +0.0059 [-0.0099, +0.0254] | +0.0111 [-0.0001, +0.0263] |
| (Mixed, 6,400) minus (Mixed, 1,600) | low | +0.0018 [-0.0403, +0.0537] | +0.0231 [-0.0001, +0.0458] |
| (Mixed, 6,400) minus (Mixed, 1,600) | full | +0.0083 [-0.0102, +0.0232] | +0.0001 [-0.0085, +0.0097] |
| (Mixed, 6,400) minus (Registered, 6,400) | low | +0.0138 [-0.0115, +0.0404] | +0.0177 [-0.0118, +0.0451] |
| (Mixed, 6,400) minus (Registered, 6,400) | full | +0.0024 [-0.0240, +0.0183] | -0.0111 [-0.0288, +0.0047] |
| Mixed minus registered, averaged over update counts | low | +0.0075 [-0.0062, +0.0289] | -0.0024 [-0.0290, +0.0170] |
| Mixed minus registered, averaged over update counts | full | +0.0053 [-0.0086, +0.0141] | -0.0076 [-0.0163, +0.0003] |
| 6,400 minus 1,600 updates, averaged over sources | low | -0.0045 [-0.0371, +0.0356] | +0.0029 [-0.0234, +0.0245] |
| 6,400 minus 1,600 updates, averaged over sources | full | +0.0112 [-0.0048, +0.0268] | +0.0035 [-0.0021, +0.0113] |
| Extra source effect at 6,400 minus at 1,600 | low | +0.0126 [-0.0299, +0.0608] | +0.0403 [+0.0038, +0.0810] |
| Extra source effect at 6,400 minus at 1,600 | full | -0.0059 [-0.0327, +0.0132] | -0.0069 [-0.0259, +0.0098] |

## Scratch comparisons

The timed scratch arm gives the original random initialization additional supervised updates for the elapsed pretraining time of the mixed 6,400-update arm.

| Contrast | Budget | Δ AP on PHerc0841 [95%] | Δ AP on PHerc1447 [95%] |
|---|---|---:|---:|
| (Registered, 1,600) minus 400-step scratch | low | +0.0457 [+0.0169, +0.0594] | +0.0223 [-0.0195, +0.0575] |
| (Registered, 1,600) minus 400-step scratch | full | +0.0034 [+0.0013, +0.0048] | -0.0007 [-0.0040, +0.0026] |
| (Mixed, 1,600) minus 400-step scratch | low | +0.0469 [+0.0192, +0.0573] | -0.0003 [-0.0463, +0.0264] |
| (Mixed, 1,600) minus 400-step scratch | full | +0.0116 [+0.0031, +0.0194] | -0.0049 [-0.0097, -0.0005] |
| (Registered, 6,400) minus 400-step scratch | low | +0.0349 [-0.0065, +0.0654] | +0.0051 [-0.0487, +0.0361] |
| (Registered, 6,400) minus 400-step scratch | full | +0.0175 [-0.0049, +0.0409] | +0.0062 [-0.0036, +0.0192] |
| (Mixed, 6,400) minus 400-step scratch | low | +0.0487 [+0.0054, +0.0863] | +0.0228 [-0.0200, +0.0489] |
| (Mixed, 6,400) minus 400-step scratch | full | +0.0199 [-0.0054, +0.0418] | -0.0049 [-0.0152, +0.0070] |
| (Mixed, 6,400) minus Timed scratch | low | +0.0456 [+0.0103, +0.0678] | +0.0311 [+0.0107, +0.0489] |
| (Mixed, 6,400) minus Timed scratch | full | +0.0283 [-0.0082, +0.0517] | +0.0028 [-0.0362, +0.0369] |

Timed scratch used 4130, 8379, 6212 updates in the low-budget fits and 4966, 7831, 6241 in the full-budget fits.

## Independent optical fragment, low donor budget

The locked PHerc. Paris 2 Fr 47 input uses 49 patch pairs, 19 spatial blocks and 193,455 jointly material-masked pixels. Ink prevalence is 0.197. As a registration check, infrared darkness scored AP 0.792 aligned and 0.294 displaced. All four checkpoint sets use the prelocked public plane order and unchanged 1.24 mm lateral displacement. The comparison reuses this exposed fragment and includes no optical fitting or checkpoint selection. Frozen inference ran on NVIDIA GeForce RTX 4060 Ti with batch 2; quantile-binned intervals use 500 paired spatial draws.

| Source and updates | Aligned AP [95%] | Shifted AP | Aligned minus shifted [95%] | Δ Aligned AP vs registered 1,600 [95%] |
|---|---:|---:|---:|---:|
| Registered, 1,600 | 0.2619 [0.1231, 0.3907] | 0.1897 | +0.0722 [+0.0068, +0.1523] | — |
| Mixed, 1,600 | 0.2616 [0.1122, 0.4194] | 0.2136 | +0.0480 [-0.0277, +0.1608] | -0.0003 [-0.0798, +0.0789] |
| Registered, 6,400 | 0.2041 [0.0970, 0.3314] | 0.1923 | +0.0118 [-0.0072, +0.0426] | -0.0578 [-0.1263, -0.0066] |
| Mixed, 6,400 | 0.2290 [0.1023, 0.3482] | 0.2062 | +0.0229 [-0.0106, +0.0550] | -0.0329 [-0.1173, +0.0308] |

[Machine-readable results](transformer_scale.json) · [Original ViT experiment](transformer_results.md) · [Locked optical protocol](fragment_protocol.md)
