# Paris 4 paired-acquisition CT distillation

Registered pairs supported recovery of aligned teacher features on held-out cubes. Ink AP showed no consistent gain over same-acquisition downsampling or random initialization.

All 72 audited pairs passed the held-slab registration check (median structural correlation 0.951, range 0.871–0.983). The largest difference between the two slab shifts was 1 coarse voxel. Training used 54 cubes, with 15 high-z cubes held out and 3 omitted for a buffer.

Each SSL arm used 1,000 updates, and each downstream fit used 400 updates with batch 8. Results average seeds 0, 1, 2. The source cubes contain only Paris 4. The frozen DINOvol teacher's recorded SSL corpus includes Paris 4 and PHerc1451. Neither PHerc0841 nor PHerc1447 appears in its recorded training or validation lists.

## Teacher-feature recovery on held-out pairs

Spatial cosine removes each cube’s mean per feature. Displaced values average shifts of ±2 tokens along each axis. R² uses zero, the train-centered PCA mean, as the reference.

| Student SSL input | Native cosine | Native displaced | Native R² | Synthetic cosine | Synthetic displaced | Synthetic R² |
|---|---:|---:|---:|---:|---:|---:|
| cross | 0.392 | 0.111 | 0.164 | 0.407 | 0.108 | 0.171 |
| synthetic | 0.391 | 0.113 | 0.163 | 0.414 | 0.112 | 0.178 |
| wrong | 0.071 | 0.072 | 0.019 | 0.073 | 0.074 | 0.019 |
| cross_private | 0.384 | 0.108 | 0.152 | 0.399 | 0.106 | 0.159 |

On the native scan, cross-acquisition minus synthetic was +0.000 [-0.004, +0.005], while cross-acquisition minus wrong pair was +0.321 [+0.281, +0.360]. Intervals resample the 15 held-out cubes after averaging the contrasts over seeds.

## Held-out ink AP

AP uses the shared registered certainty-masked evaluation cores. The low budget used 64 donor crops and the full budget used 617. The result table includes individual seed AP and AUROC.

| Donor fit | Scroll | Scratch | Cross-acquisition | Synthetic | Wrong pair | Cross + residual |
|---|---|---:|---:|---:|---:|---:|
| low_probe | PHerc0841 | 0.2481 | 0.2454 | 0.2447 | 0.2461 | 0.2489 |
| low_probe | PHerc1447 | 0.2688 | 0.2681 | 0.2722 | 0.2633 | 0.2704 |
| low_tune | PHerc0841 | 0.2948 | 0.2875 | 0.2827 | 0.3005 | 0.2955 |
| low_tune | PHerc1447 | 0.2682 | 0.2676 | 0.2809 | 0.2666 | 0.2713 |
| full_probe | PHerc0841 | 0.2392 | 0.2451 | 0.2414 | 0.2429 | 0.2426 |
| full_probe | PHerc1447 | 0.2753 | 0.2669 | 0.2660 | 0.2657 | 0.2643 |
| full_tune | PHerc0841 | 0.2695 | 0.2685 | 0.2691 | 0.2568 | 0.2652 |
| full_tune | PHerc1447 | 0.2680 | 0.2664 | 0.2648 | 0.2641 | 0.2702 |

The bracketed 95% intervals use 500 paired spatial-block bootstrap draws and average across the fixed seeds. The intervals use a quantile-binned AP approximation and reflect spatial sampling on these two scrolls.

| Donor fit | Scroll | Cross minus scratch | Cross minus synthetic | Cross minus wrong pair |
|---|---|---:|---:|---:|
| low_probe | PHerc0841 | -0.0028 [-0.0077, +0.0061] | +0.0007 [-0.0029, +0.0067] | -0.0007 [-0.0184, +0.0233] |
| low_probe | PHerc1447 | -0.0007 [-0.0089, +0.0061] | -0.0040 [-0.0076, +0.0001] | +0.0048 [-0.0067, +0.0144] |
| low_tune | PHerc0841 | -0.0073 [-0.0159, +0.0063] | +0.0049 [-0.0143, +0.0233] | -0.0129 [-0.0297, +0.0004] |
| low_tune | PHerc1447 | -0.0006 [-0.0097, +0.0098] | -0.0133 [-0.0212, -0.0032] | +0.0010 [-0.0102, +0.0133] |
| full_probe | PHerc0841 | +0.0059 [-0.0013, +0.0179] | +0.0037 [-0.0005, +0.0094] | +0.0022 [-0.0132, +0.0216] |
| full_probe | PHerc1447 | -0.0084 [-0.0216, +0.0051] | +0.0009 [-0.0067, +0.0091] | +0.0012 [-0.0161, +0.0205] |
| full_tune | PHerc0841 | -0.0009 [-0.0047, +0.0033] | -0.0006 [-0.0057, +0.0033] | +0.0118 [+0.0035, +0.0261] |
| full_tune | PHerc1447 | -0.0016 [-0.0084, +0.0053] | +0.0016 [-0.0027, +0.0054] | +0.0023 [-0.0037, +0.0085] |

## Residual retained by the frozen encoder

A linear ridge readout fit on training cubes decodes the 64 within-token normalized scan-difference samples. Held-out R² is relative to the training residual mean.

| Student | Residual R² |
|---|---:|
| scratch | 0.0228 |
| cross | 0.0086 |
| synthetic | 0.0098 |
| wrong | 0.0367 |
| cross_private | 0.0160 |

The study uses 72 paired cubes from one object and a short distillation schedule. The acquisition change jointly varies energy, resolution and reconstruction. The residual objective uses within-token intensity differences between the aligned scans.
