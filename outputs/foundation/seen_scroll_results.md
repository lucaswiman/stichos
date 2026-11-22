# Held-out ink predictions after seeing the target scroll's unlabeled CT

The 6-block volumetric transformer (width 192, 8³ tokens) received 1,600 surface-outpainting updates. Four runs exchanged two matched pretraining slots between reference CT and unlabelled target CT, alongside six common source groups. Donor supervision used 496 adaptation crops and 121 separate calibration crops. Head mode trains the dense head with all encoder weights frozen. Last mode additionally updates the last encoder block and final layer normalization. Both use 1,600 donor updates per seed.

The target-inclusive model pretrained on eight scrolls, including 192 unlabelled crops each from PHerc0841 and PHerc1447. Geometric sampling kept each crop at least 256 pixels from the evaluation crops on its chart. Padded boxes in CT coordinates were disjoint across charts as well, conditional on the mesh registration. All adaptation and probability calibration marks came from PHerc0814 and PHerc0009B. The head-only model kept all 2,768,064 encoder weights fixed. The final-block model kept 83.9% fixed. Frozen weights were verified byte for byte. [Crop and donor split audit](seen_scroll_data/data.json)

Within each comparison, the two checkpoints use the same donor-labelled adaptation mode and seed. The primary comparison adds the evaluated scroll to pretraining while keeping the other target scroll present. The 0841 control is only1447, and the 1447 control is only0841. AP and AUROC use saved donor-calibrated probabilities. Lower Brier score, log-loss and calibration error are better.

| Adaptation | Target | ΔAP [95% interval] | Seeds with higher AP | ΔBrier [95% interval] | Seeds with lower Brier |
|---|---|---:|---:|---:|---:|
| head | PHerc0841 | +0.0004 [-0.0033, +0.0047] | 2/3 | -0.0000 [-0.0002, +0.0000] | 2/3 |
| head | PHerc1447 | +0.0007 [-0.0077, +0.0091] | 2/3 | -0.0000 [-0.0002, +0.0002] | 1/3 |
| last | PHerc0841 | -0.0038 [-0.0083, +0.0016] | 1/3 | +0.0001 [-0.0004, +0.0006] | 1/3 |
| last | PHerc1447 | +0.0008 [-0.0079, +0.0082] | 2/3 | -0.0001 [-0.0004, +0.0003] | 2/3 |

Across the four prespecified target-by-adaptation comparisons, 0/4 AP intervals lie wholly above zero and 0/4 Brier intervals lie wholly below zero after adding target CT. The estimate includes exchanging the matched reference slot for examples from the target object. The spatial intervals are descriptive across these related comparisons.

### Discrimination and calibration

| Adaptation | SSL exposure | Target | AP | AUROC | Raw Brier | Calibrated Brier | Calibrated log-loss | Calibrated ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| head | both | PHerc0841 | 0.2367 | 0.5078 | 0.1924 | 0.1990 | 0.5891 | 0.1326 |
| head | both | PHerc1447 | 0.2549 | 0.4747 | 0.2046 | 0.2071 | 0.6058 | 0.1011 |
| head | only1447 | PHerc0841 | 0.2363 | 0.5032 | 0.1921 | 0.1990 | 0.5892 | 0.1326 |
| head | only1447 | PHerc1447 | 0.2550 | 0.4761 | 0.2047 | 0.2071 | 0.6057 | 0.1009 |
| head | only0841 | PHerc0841 | 0.2373 | 0.5062 | 0.1925 | 0.1988 | 0.5888 | 0.1323 |
| head | only0841 | PHerc1447 | 0.2543 | 0.4764 | 0.2049 | 0.2071 | 0.6058 | 0.1007 |
| head | neither | PHerc0841 | 0.2335 | 0.4998 | 0.1925 | 0.1989 | 0.5889 | 0.1322 |
| head | neither | PHerc1447 | 0.2564 | 0.4785 | 0.2042 | 0.2070 | 0.6056 | 0.1005 |
| head | random | PHerc0841 | 0.2319 | 0.4978 | 0.1916 | 0.1990 | 0.5892 | 0.1328 |
| head | random | PHerc1447 | 0.2546 | 0.4801 | 0.2043 | 0.2070 | 0.6056 | 0.1013 |
| last | both | PHerc0841 | 0.2409 | 0.5128 | 0.1920 | 0.1988 | 0.5886 | 0.1320 |
| last | both | PHerc1447 | 0.2569 | 0.4781 | 0.2042 | 0.2069 | 0.6054 | 0.0995 |
| last | only1447 | PHerc0841 | 0.2447 | 0.5141 | 0.1913 | 0.1987 | 0.5884 | 0.1322 |
| last | only1447 | PHerc1447 | 0.2578 | 0.4807 | 0.2044 | 0.2069 | 0.6053 | 0.0984 |
| last | only0841 | PHerc0841 | 0.2424 | 0.5115 | 0.1920 | 0.1986 | 0.5883 | 0.1318 |
| last | only0841 | PHerc1447 | 0.2560 | 0.4802 | 0.2045 | 0.2070 | 0.6055 | 0.0994 |
| last | neither | PHerc0841 | 0.2392 | 0.5077 | 0.1918 | 0.1987 | 0.5884 | 0.1317 |
| last | neither | PHerc1447 | 0.2589 | 0.4830 | 0.2038 | 0.2068 | 0.6051 | 0.0990 |
| last | random | PHerc0841 | 0.2346 | 0.4992 | 0.1917 | 0.1988 | 0.5887 | 0.1320 |
| last | random | PHerc1447 | 0.2552 | 0.4837 | 0.2046 | 0.2068 | 0.6051 | 0.0996 |

The constant comparator assigns every pixel the marked donor calibration prevalence of 0.3712. The descriptive oracle uses the true target prevalence p, giving constant Brier p(1−p). Only evaluation has access to this value. ECE uses ten fixed equal-width probability bins.

| Target | Marked pixels | Ink prevalence | Donor constant Brier | Target oracle Brier | Donor constant log-loss | Donor constant ECE |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0841 | 330,733 | 0.2380 | 0.1991 | 0.1814 | 0.5894 | 0.1332 |
| PHerc1447 | 720,701 | 0.2691 | 0.2071 | 0.1967 | 0.6058 | 0.1021 |

### Factorial exposure controls

The first contrast adds the target when the other target is absent. The interaction subtracts that contrast from the primary effect. Both minus random measures the added value of all pretraining under the same donor adaptation.

| Adaptation | Target | Contrast | ΔAP [95% interval] | ΔBrier [95% interval] |
|---|---|---|---:|---:|
| head | PHerc0841 | Own exposure, other absent | +0.0038 [+0.0012, +0.0055] | -0.0001 [-0.0001, -0.0000] |
| head | PHerc0841 | Interaction | -0.0034 [-0.0062, +0.0009] | +0.0000 [-0.0001, +0.0001] |
| head | PHerc0841 | Both − random | +0.0048 [-0.0012, +0.0166] | -0.0000 [-0.0003, +0.0002] |
| head | PHerc1447 | Own exposure, other absent | -0.0015 [-0.0045, +0.0026] | +0.0001 [-0.0001, +0.0002] |
| head | PHerc1447 | Interaction | +0.0021 [-0.0060, +0.0087] | -0.0001 [-0.0003, +0.0001] |
| head | PHerc1447 | Both − random | +0.0003 [-0.0184, +0.0167] | +0.0001 [-0.0001, +0.0003] |
| last | PHerc0841 | Own exposure, other absent | +0.0032 [-0.0008, +0.0057] | -0.0001 [-0.0001, +0.0000] |
| last | PHerc0841 | Interaction | -0.0070 [-0.0104, -0.0008] | +0.0001 [-0.0004, +0.0007] |
| last | PHerc0841 | Both − random | +0.0063 [-0.0008, +0.0174] | -0.0001 [-0.0004, +0.0003] |
| last | PHerc1447 | Own exposure, other absent | -0.0011 [-0.0041, +0.0037] | +0.0001 [-0.0004, +0.0006] |
| last | PHerc1447 | Interaction | +0.0019 [-0.0072, +0.0085] | -0.0002 [-0.0009, +0.0005] |
| last | PHerc1447 | Both − random | +0.0017 [-0.0166, +0.0156] | +0.0001 [-0.0002, +0.0005] |

### Within-crop ink alignment

For the both-target checkpoints, compare the central 32 × 32 pixels of each saved score map with the same label locations after shifting predictions 16 pixels in each cardinal direction. These shifts preserve phase within the 8 × 8 output grid and avoid synthetic padding. The four shifted AP values get equal weight.

| Adaptation | Target | Aligned AP | Shifted AP | Difference [95% interval] |
|---|---|---:|---:|---:|
| head | PHerc0841 | 0.2513 | 0.2543 | -0.0030 [-0.0128, +0.0070] |
| head | PHerc1447 | 0.2772 | 0.2706 | +0.0066 [-0.0046, +0.0179] |
| last | PHerc0841 | 0.2557 | 0.2587 | -0.0031 [-0.0141, +0.0086] |
| last | PHerc1447 | 0.2789 | 0.2726 | +0.0063 [-0.0050, +0.0174] |

For the donor-adapted both-target checkpoints, 0/4 alignment intervals favor the true pixel over nearby pixels, 0/4 AP intervals favor the pretrained encoder over supervised adaptation from random weights, and 3/4 mean Brier scores beat the donor-only constant. These comparisons test localization, the contribution of pretraining to donor transfer, and probabilistic accuracy separately.

Every full-core endpoint uses the same 288 crops, their 64 × 64 centres and the released certainty masks. Point estimates average the three fixed training seeds. Paired intervals use 500 spatial-block resamples with identical block weights across models and seeds. AP resampling uses 1,024 score-quantile bins; Brier uses exact block sums. Seven blocks contribute to PHerc0841 and seventeen to PHerc1447. These intervals quantify within-scroll spatial uncertainty. Donor-fitted calibration was applied unchanged and validated against the saved logits. The random encoder receives donor ink supervision under the same adaptation rules. [Calibration figure](seen_scroll_calibration.png) · [Per-seed metrics, calibration coefficients and all paired contrasts](seen_scroll_results.json)

## Probability maps and saved reader

The two example regions were selected by the number of marks in the less frequent class, before inspecting predictions. They show the three-seed mean probability beside the registered ink and background annotations. [Example maps](seen_scroll_examples.png) · [Frozen-encoder checkpoint](seen_scroll_run/both/head_0.pt) · [Final-block checkpoint](seen_scroll_run/both/last_0.pt)

From the repository root, the command reads a measured 128 × 128 × 16 CT stack or a batch in height, width, signed-depth order. It defaults to the seed-0 frozen encoder and applies its saved donor calibration. The study metrics use each crop's central 64 × 64 pixels.

```bash
.venv/bin/python -I code/foundation/predict_transformer.py measured_ct.npy ink_probability.npy --probabilities
```

[Stage the unlabelled regions](../../code/foundation/seen_scroll_data.py) · [Run pretraining and adaptation](../../code/foundation/seen_scroll.py) · [Ink fitting and calibration](../../code/foundation/seen_scroll_ink.py)
