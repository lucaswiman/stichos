# Paris 4 paired-acquisition detector comparison

Published surface ink and supervision marks were used to stratify candidate sampling. Their provenance includes iterative pseudo-labeling.
The evaluation includes 39 eligible matched pairs across 7 regions. r20992_14848 (5), r20992_19968 (6), r20992_20992 (6), r23040_19968 (6), r24064_19968 (4), r29184_17920 (6), r29184_20992 (6).
Coverage and registration checks excluded 3 reference pairs.

Each reference pair matches an ink site to a nearby grooved-bare site in the same region. Each local detector trains on one acquisition of all other regions, then ranks the held region's pair in the other acquisition. Same-acquisition tests use the same held regions. The frozen readouts use no Paris labels. Scores count ties as half a win and weight each region equally. Intervals resample whole regions, preserving acquisition, method and seed pairing. With few regions they describe these regions and can be unstable.

| Detector | Acquisition 20260411134726 → 20260608103018 | Acquisition 20260608103018 → 20260411134726 | Same scan 20260411134726 | Same scan 20260608103018 | Two-acquisition mean |
|---|---:|---:|---:|---:|---:|
| Local supervised, native | 0.629 [0.462, 0.810] | 0.676 [0.495, 0.843] | 0.705 [0.610, 0.786] | 0.676 [0.552, 0.786] | 0.652 [0.552, 0.750] |
| Local supervised, binned | 0.676 [0.552, 0.786] | 0.740 [0.674, 0.800] | 0.705 [0.610, 0.786] | 0.724 [0.576, 0.857] | 0.708 [0.619, 0.786] |
| Local texture, native | 0.569 [0.448, 0.700] | 0.569 [0.486, 0.655] | 0.593 [0.505, 0.679] | 0.569 [0.424, 0.712] | 0.569 [0.471, 0.667] |
| Local texture, binned | 0.588 [0.431, 0.714] | 0.617 [0.514, 0.724] | 0.588 [0.443, 0.690] | 0.588 [0.431, 0.726] | 0.602 [0.474, 0.714] |
| Frozen donor, native point-sampled | 0.443 [0.357, 0.519] | 0.562 [0.431, 0.681] | — | — | 0.502 [0.401, 0.586] |
| Frozen donor, binned | 0.579 [0.417, 0.738] | 0.574 [0.429, 0.714] | — | — | 0.576 [0.429, 0.713] |
| Pretrained encoder + local readout, native point-sampled | 0.688 [0.543, 0.843] | 0.688 [0.564, 0.798] | 0.652 [0.543, 0.750] | 0.682 [0.537, 0.837] | 0.688 [0.557, 0.815] |
| Pretrained encoder + local readout, binned | 0.676 [0.543, 0.821] | 0.700 [0.576, 0.810] | 0.664 [0.552, 0.762] | 0.670 [0.546, 0.792] | 0.688 [0.562, 0.810] |
| Random encoder + local readout, native point-sampled | 0.550 [0.364, 0.738] | 0.533 [0.440, 0.619] | 0.570 [0.425, 0.702] | 0.452 [0.274, 0.607] | 0.542 [0.423, 0.649] |
| Random encoder + local readout, binned | 0.574 [0.388, 0.750] | 0.546 [0.396, 0.667] | 0.576 [0.419, 0.738] | 0.476 [0.286, 0.619] | 0.560 [0.398, 0.693] |

The supervised model is a fixed RBF SVM on multiscale intensity and spatial texture features. The texture baseline uses logistic regression on pooled local intensities, gradients and band-pass summaries. These two arms use the same 192 µm lateral support, at 2.4 or 1.129 µm native-scale sampling and 8 µm area-averaged sampling, with planes at −19.2, 0 and +19.2 µm. The frozen fixed3 and random encoders require 24×24 inputs. Their native point-sampled arm takes unbinned interpolated intensities on the same 8 µm lattice as the binned input. Frozen entries in the transfer columns are predictions on the destination scan from the archived rolled readout. Fixed3 and random encoder results average seed 31 and 79 pair wins.

| Paired difference in two-acquisition mean | Win-rate difference and 95% region bootstrap interval |
|---|---:|
| Local supervised, native minus Local supervised, binned | -0.056 [-0.124, 0.018] |
| Local texture, native minus Local texture, binned | -0.033 [-0.167, 0.055] |
| Frozen donor, native point-sampled minus Frozen donor, binned | -0.074 [-0.137, -0.014] |
| Random encoder + local readout, native point-sampled minus Random encoder + local readout, binned | -0.018 [-0.057, 0.031] |
| Local supervised, native minus Local texture, native | 0.083 [0.012, 0.179] |
| Local supervised, binned minus Local texture, binned | 0.106 [-0.006, 0.212] |
| Local supervised, binned minus Frozen donor, binned | 0.132 [-0.043, 0.292] |
| Local supervised, native minus Frozen donor, native point-sampled | 0.150 [-0.002, 0.298] |
| Pretrained encoder + local readout, binned minus Random encoder + local readout, binned | 0.128 [0.009, 0.274] |
| Pretrained encoder + local readout, native point-sampled minus Random encoder + local readout, native point-sampled | 0.146 [0.031, 0.287] |
| Pretrained encoder + local readout, native point-sampled minus Pretrained encoder + local readout, binned | -0.000 [-0.018, 0.018] |

## Fine-acquisition localization control

The same fits scored the finer acquisition after translating the test site along the chart column tangent. The aligned and shifted scores in this table share identical eligible pairs.

| Shift (µm) | Detector | Pairs | Regions | Aligned | Shifted | Aligned minus shifted (95% region bootstrap interval) |
|---:|---|---:|---:|---:|---:|---:|
| -32 | Local texture, binned | 39 | 7 | 0.588 | 0.540 | 0.048 [-0.048, 0.119] |
| -32 | Local supervised, binned | 39 | 7 | 0.676 | 0.729 | -0.052 [-0.133, 0.048] |
| -32 | Pretrained encoder + local readout, binned | 39 | 7 | 0.676 | 0.636 | 0.040 [-0.043, 0.124] |
| -32 | Random encoder + local readout, binned | 39 | 7 | 0.574 | 0.564 | 0.010 [-0.086, 0.107] |
| -32 | Frozen donor, binned | 39 | 7 | 0.579 | 0.570 | 0.008 [-0.125, 0.105] |
| 32 | Local texture, binned | 39 | 7 | 0.588 | 0.564 | 0.024 [-0.071, 0.143] |
| 32 | Local supervised, binned | 39 | 7 | 0.676 | 0.629 | 0.048 [0.000, 0.119] |
| 32 | Pretrained encoder + local readout, binned | 39 | 7 | 0.676 | 0.605 | 0.071 [-0.095, 0.250] |
| 32 | Random encoder + local readout, binned | 39 | 7 | 0.574 | 0.502 | 0.071 [-0.048, 0.226] |
| 32 | Frozen donor, binned | 39 | 7 | 0.579 | 0.496 | 0.082 [-0.018, 0.195] |
