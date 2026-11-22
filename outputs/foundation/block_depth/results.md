# Do extra transformer blocks help locate ink?

The released DINOvol PS8 encoder has 24 transformer blocks, each with 16 parallel attention heads. It uses 8³-voxel tokens, width 864 and 215.9M encoder parameters. Our original outpainting encoder uses the same token shape, six blocks, six heads per block, width 192 and 2.77M encoder parameters. Its two-block reconstruction decoder is used during self-supervised training. [DINOvol model card](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500) · [Compact model](../../../code/foundation/transformer_model.py)

Repeating DINOvol’s middle stack gave nearly the same pooled ink AP on Paris 4 and opposite changes on its two windings. The three twelve-application compact designs all scored below the six-block baseline on both test scrolls. Doubling the six-block model’s training updates improved CT reconstruction considerably and left ink transfer close to baseline. These results favor keeping the existing depths for the next stroke-localization experiment. The DINOvol comparison tests a single placement of an inference-time loop.

## DINOvol with extra passes at inference

On the RTX 4060 Ti we ran the middle eight blocks (9–16, one-based) one or two additional times before the final eight blocks. The encoder stayed frozen. The primary comparison refits the logistic ink reader separately for each depth with identical regularization and weighting on 11,113 marks from PHerc0814, PHerc0841 and PHerc1667. We also applied the unchanged original reader. Paris 4 was in the encoder’s unlabeled pretraining inventory. Ink labels from Paris 4 were used only for evaluation. The same windings have featured in previous analyses.

| Block applications | Logistic reader | Paris 4 w00 AP | Paris 4 w01 AP | Pooled AP | Pooled AP gain vs 24 [95%] | Gain in aligned-minus-shifted AP vs 24 [95%] |
|---:|---|---:|---:|---:|---|---|
| 24 | Original | 0.3829 | 0.1881 | 0.2708 | Reference | Reference |
| 32 | Refitted | 0.3615 | 0.1973 | 0.2711 | +0.0003 [-0.0295, +0.0362] | -0.0009 [-0.0264, +0.0341] |
| 40 | Refitted | 0.3576 | 0.1999 | 0.2743 | +0.0035 [-0.0453, +0.0721] | +0.0042 [-0.0357, +0.0642] |
| 32 | Original | 0.3625 | 0.1962 | 0.2644 | -0.0064 [-0.0325, +0.0147] | -0.0103 [-0.0313, +0.0075] |
| 40 | Original | 0.3521 | 0.2029 | 0.2613 | -0.0095 [-0.0543, +0.0258] | -0.0125 [-0.0468, +0.0161] |

Pooled evaluation covers 9,760 marked sites in 71 regions at the nominal registered surface. Intervals use 500 paired spatial block resamples stratified by winding. The lateral controls use CT about 614 µm away. Only seven regions contain both marked ink and marked background. Within those seven regions, average AUROC was 0.600, 0.601, 0.583 at 24, 32 and 40 applications, respectively. An unmodified forward with the extra-pass hook disabled reproduced the native features exactly on the verification batch. [Full results](paris_results.json)

## Compact models with depth trained from the start

All configurations were pretrained on eight scrolls, including unlabeled CT from PHerc0841 and PHerc1447. Only PHerc0814 and PHerc0009B supplied ink labels for fitting and calibrating the dense reader. We reran the baseline and all depth variants on the DGX for three paired seeds. The main runs shared 1,600 outpainting updates and 1,600 frozen-encoder ink-head updates per seed. The shared and untied twelve-application models had identical outputs at initialization. The fresh-upper-layer comparison was added after the primary experiment. The 3,200-update six-block model matches the deeper models’ total number of encoder block applications in pretraining, with more decoder and optimizer updates.

| Encoder | Parameters | Outpainting validation loss ↓ | PHerc0841 AP | AP gain vs six [95%] | PHerc1447 AP | AP gain vs six [95%] |
|---|---:|---:|---:|---|---:|---|
| 6 blocks | 2.77M | 0.3738 | 0.2366 | Reference | 0.2547 | Reference |
| 6 shared blocks × 2 | 2.77M | 0.3892 | 0.2243 | -0.0123 [-0.0205, -0.0033] | 0.2506 | -0.0041 [-0.0113, +0.0042] |
| 12 distinct, copied start | 5.44M | 0.3890 | 0.2263 | -0.0103 [-0.0195, -0.0010] | 0.2531 | -0.0016 [-0.0073, +0.0058] |
| 12 distinct, fresh upper layers | 5.44M | 0.3885 | 0.2288 | -0.0078 [-0.0161, +0.0014] | 0.2530 | -0.0017 [-0.0070, +0.0052] |
| 6 blocks, double updates | 2.77M | 0.3289 | 0.2360 | -0.0006 [-0.0053, +0.0038] | 0.2561 | +0.0014 [-0.0049, +0.0083] |

The spatial control displaced the predictions by 16 pixels in each of four cardinal directions and scored the original central 64 × 64 labeled pixels. Each displacement preserved position within the output token. We averaged the four APs. Intervals use 500 paired resamples of seven spatial blocks on PHerc0841 and 17 on PHerc1447, averaging over the three fixed seeds in every draw.

| Encoder | PHerc0841 aligned − displaced AP | PHerc1447 aligned − displaced AP |
|---|---:|---:|
| 6 blocks | -0.0039 [-0.0062, -0.0011] | +0.0014 [-0.0023, +0.0052] |
| 6 shared blocks × 2 | -0.0047 [-0.0073, -0.0022] | +0.0011 [-0.0020, +0.0046] |
| 12 distinct, copied start | -0.0046 [-0.0085, -0.0023] | +0.0016 [-0.0013, +0.0057] |
| 6 blocks, double updates | -0.0044 [-0.0079, -0.0015] | +0.0019 [-0.0021, +0.0061] |
| 12 distinct, fresh upper layers | -0.0050 [-0.0081, -0.0026] | +0.0020 [-0.0011, +0.0055] |

[Per-seed APs, AUROCs and paired contrasts](compact_results.json) · [Experiment protocol](protocol.md)

## Reproduce

From the repository root, the following commands use the staged CT and the original frozen Paris 4 readout.

```sh
.venv/bin/python -IB code/foundation/block_depth.py
.venv/bin/python -IB code/foundation/dino_block_depth.py
.venv/bin/python -IB code/foundation/report_block_depth.py compact
.venv/bin/python -IB code/foundation/report_block_depth.py paris
.venv/bin/python -IB code/foundation/report_block_depth.py write
```

The remote DINOvol runner accepts explicit paths for the data, official model source, weights and dependencies. Each compact run saves its encoder, ink reader and calibration under its architecture directory. Use `encoder_for(arm, seed)` from the training script to restore the correct block sharing.
