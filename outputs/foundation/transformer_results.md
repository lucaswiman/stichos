# Transformer CT pretraining and ink transfer

The existing scale-up gate passed for 8×8×8 outpaint.

The patch shapes below are given as depth × row × column. The 4×8×8 model samples a 16-plane observed surface stack at four depth tokens. The 8×8×8 model uses two depth tokens. Their direct comparison matches downstream update count and label budget. The 4×8×8 model processes twice as many tokens per stack and uses more attention compute.

The low and full donor budgets used 64 and 617 labelled crops. Comparisons pair random seeds and score the same certainty-masked pixels.

| Target scroll | Evaluation crops | Spatial blocks | Certainty-masked pixels | Labelled area (cm²) | Ink prevalence |
|---|---:|---:|---:|---:|---:|
| PHerc0841 | 96 | 7 | 330,733 | 0.305 | 0.238 |
| PHerc1447 | 192 | 17 | 720,701 | 0.664 | 0.269 |

## Held-out average precision

Mean AP averages seeds 0, 1, 2. Brackets give 95% intervals from 500 paired spatial-block resamples within each target scroll. The bootstrap uses 1,024-pixel physical blocks and quantile-binned AP, with the same block draws for each arm and fixed seed. The intervals reflect spatial sampling within two objects.

| Patch shape | Budget | Arm | Target | Seed 0 | Seed 1 | Seed 2 | Mean AP | Δ vs own scratch [95%] | Δ vs own compute-matched scratch [95%] |
|---|---|---|---|---:|---:|---:|---:|---|---|
| 8×8×8 | low | scratch | PHerc0841 | 0.2263 | 0.2236 | 0.2451 | 0.2317 | — | — |
| 8×8×8 | low | scratch | PHerc1447 | 0.2541 | 0.2740 | 0.2725 | 0.2669 | — | — |
| 8×8×8 | low | cube | PHerc0841 | 0.2330 | 0.2453 | 0.2317 | 0.2367 | +0.0050 [-0.0108, +0.0176] | +0.0136 [-0.0011, +0.0408] |
| 8×8×8 | low | cube | PHerc1447 | 0.2840 | 0.2581 | 0.2717 | 0.2713 | +0.0044 [-0.0102, +0.0172] | +0.0190 [-0.0120, +0.0680] |
| 8×8×8 | low | outpaint | PHerc0841 | 0.2853 | 0.2736 | 0.2732 | 0.2774 | +0.0457 [+0.0169, +0.0594] | +0.0542 [+0.0320, +0.0705] |
| 8×8×8 | low | outpaint | PHerc1447 | 0.2822 | 0.2839 | 0.3016 | 0.2892 | +0.0223 [-0.0195, +0.0575] | +0.0370 [+0.0069, +0.0746] |
| 8×8×8 | low | matched | PHerc0841 | 0.2273 | 0.2179 | 0.2242 | 0.2231 | -0.0086 [-0.0362, +0.0064] | — |
| 8×8×8 | low | matched | PHerc1447 | 0.2385 | 0.2669 | 0.2515 | 0.2523 | -0.0146 [-0.0639, +0.0143] | — |
| 8×8×8 | full | scratch | PHerc0841 | 0.2313 | 0.2424 | 0.2393 | 0.2377 | — | — |
| 8×8×8 | full | scratch | PHerc1447 | 0.2616 | 0.2726 | 0.2668 | 0.2670 | — | — |
| 8×8×8 | full | cube | PHerc0841 | 0.2303 | 0.2530 | 0.2421 | 0.2418 | +0.0041 [-0.0001, +0.0068] | -0.0218 [-0.0468, +0.0081] |
| 8×8×8 | full | cube | PHerc1447 | 0.2557 | 0.2631 | 0.2633 | 0.2607 | -0.0063 [-0.0129, +0.0025] | -0.0026 [-0.0196, +0.0085] |
| 8×8×8 | full | outpaint | PHerc0841 | 0.2297 | 0.2523 | 0.2411 | 0.2411 | +0.0034 [+0.0013, +0.0048] | -0.0225 [-0.0474, +0.0099] |
| 8×8×8 | full | outpaint | PHerc1447 | 0.2625 | 0.2696 | 0.2666 | 0.2662 | -0.0007 [-0.0040, +0.0026] | +0.0029 [-0.0214, +0.0202] |
| 8×8×8 | full | matched | PHerc0841 | 0.2506 | 0.2620 | 0.2781 | 0.2636 | +0.0259 [-0.0077, +0.0513] | — |
| 8×8×8 | full | matched | PHerc1447 | 0.2644 | 0.2624 | 0.2631 | 0.2633 | -0.0036 [-0.0203, +0.0198] | — |
| 4×8×8 | low | scratch | PHerc0841 | 0.2592 | 0.3021 | 0.2498 | 0.2704 | — | — |
| 4×8×8 | low | scratch | PHerc1447 | 0.2846 | 0.2635 | 0.2688 | 0.2723 | — | — |
| 4×8×8 | low | outpaint | PHerc0841 | 0.3338 | 0.2707 | 0.2464 | 0.2836 | +0.0133 [-0.0225, +0.0394] | +0.0230 [-0.0277, +0.0616] |
| 4×8×8 | low | outpaint | PHerc1447 | 0.3022 | 0.3384 | 0.2944 | 0.3117 | +0.0394 [+0.0071, +0.0705] | +0.0436 [+0.0061, +0.0825] |
| 4×8×8 | low | matched | PHerc0841 | 0.2716 | 0.2744 | 0.2360 | 0.2607 | -0.0097 [-0.0450, +0.0319] | — |
| 4×8×8 | low | matched | PHerc1447 | 0.2573 | 0.2704 | 0.2766 | 0.2681 | -0.0042 [-0.0238, +0.0184] | — |
| 4×8×8 | full | scratch | PHerc0841 | 0.2298 | 0.2384 | 0.2350 | 0.2344 | — | — |
| 4×8×8 | full | scratch | PHerc1447 | 0.2597 | 0.2688 | 0.2590 | 0.2625 | — | — |
| 4×8×8 | full | outpaint | PHerc0841 | 0.2309 | 0.2361 | 0.2347 | 0.2339 | -0.0005 [-0.0033, +0.0019] | -0.0057 [-0.0165, +0.0012] |
| 4×8×8 | full | outpaint | PHerc1447 | 0.2597 | 0.2695 | 0.2605 | 0.2632 | +0.0007 [-0.0007, +0.0021] | -0.0015 [-0.0149, +0.0082] |
| 4×8×8 | full | matched | PHerc0841 | 0.2384 | 0.2381 | 0.2423 | 0.2396 | +0.0052 [-0.0002, +0.0155] | — |
| 4×8×8 | full | matched | PHerc1447 | 0.2638 | 0.2658 | 0.2647 | 0.2647 | +0.0022 [-0.0067, +0.0145] | — |

## Thinner depth tokens at equal update count

The outpaint column compares the two fine-tuned outpaint models directly. The last column subtracts the corresponding thin-minus-cubic difference in same-schedule scratch, so it measures the difference in outpainting gains over each architecture’s own scratch result.

| Budget | Target | Thin − cubic outpaint [95%] | Thin − cubic scratch [95%] | Thin − cubic outpainting gain [95%] |
|---|---|---|---|---|
| low | PHerc0841 | +0.0063 [-0.0631, +0.0609] | +0.0387 [-0.0188, +0.0655] | -0.0324 [-0.0652, +0.0006] |
| low | PHerc1447 | +0.0224 [-0.0286, +0.0632] | +0.0054 [-0.0438, +0.0319] | +0.0170 [-0.0277, +0.0603] |
| full | PHerc0841 | -0.0072 [-0.0103, -0.0029] | -0.0033 [-0.0067, +0.0010] | -0.0039 [-0.0073, -0.0004] |
| full | PHerc1447 | -0.0030 [-0.0092, +0.0038] | -0.0045 [-0.0087, +0.0001] | +0.0014 [-0.0013, +0.0042] |

## Existing scale-up gate

Compare with supervised scratch at the same fine-tuning schedule. Require at least +0.020 mean low-budget macro AP, positive low-budget mean gains on both targets, low-budget wins on both targets in at least two seeds, and a full-budget loss no larger than 0.010 on either target. The compute-matched scratch comparison appears in the transfer table.

| Patch shape | Pretraining | Low-budget macro Δ | Positive on both | Joint seed wins | Worst full-budget Δ | Gate |
|---|---|---:|---:|---:|---:|---|
| 8×8×8 | cube | +0.0047 | yes | 1/3 | -0.0063 | fail |
| 8×8×8 | outpaint | +0.0340 | yes | 3/3 | -0.0007 | pass |
| 4×8×8 | outpaint | +0.0263 | yes | 1/3 | -0.0005 | fail |

## Architecture and training compute

| Patch shape | Width | Blocks | Heads | Encoder parameters | SSL updates | Scratch or SSL transfer updates |
|---|---:|---:|---:|---:|---:|---:|
| 8×8×8 | 192 | 6 | 6 | 2,768,064 | 1,600 | 400 |
| 4×8×8 | 192 | 6 | 6 | 2,718,912 | 1,600 | 400 |

The timed scratch arm receives additional supervised updates for the longest SSL wall time among objectives within its patch shape and seed. The table gives the measured durations.

| Patch shape | Donor budget | Supervised updates by seed | Requested extra time, mean (s) | Actual extra time, mean (s) |
|---|---|---|---:|---:|
| 8×8×8 | low | 1,770, 1,743, 1,747 | 10.8 | 10.8 |
| 8×8×8 | full | 1,732, 1,793, 1,748 | 10.8 | 10.8 |
| 4×8×8 | low | 2,083, 1,267, 1,175 | 18.8 | 18.8 |
| 4×8×8 | full | 1,914, 1,806, 1,175 | 18.8 | 18.8 |

## Pretraining losses

Final batch and held-out losses are averaged across seeds within each objective. Native inpainting uses a central cube as its target. Surface outpainting predicts the hidden 4×4 lateral means at each depth in the exterior of a registered surface stack. Wrong-context validation swaps in a different held-out context from the same object. The zero prediction uses the observed-context normalization. Losses describe each objective on its own targets.

| Patch shape | Objective | Final training loss | Held-out loss | Wrong-context loss | Zero loss |
|---|---|---:|---:|---:|---:|
| 8×8×8 | cube | 0.5017 | 0.4813 | 0.4902 | 0.4887 |
| 8×8×8 | outpaint | 0.3651 | 0.3785 | 0.4270 | 0.4198 |
| 4×8×8 | outpaint | 0.3815 | 0.3869 | 0.4175 | 0.4198 |

The summary includes per-seed AUROC, paired differences, training metadata and both protocols. [Machine-readable summary](transformer_run/summary.json) · [8×8×8 protocol](transformer_run/protocol.json) · [4×8×8 protocol](transformer_thin_run/protocol.json)
