# Physical depth in raw CT pretraining

The question is whether calibrating the input depths between pretraining and ink scoring helps, and whether a transformer can use more of the papyrus thickness when both depth and the lateral coordinates survive tokenization.

Use the same 35 original Cartesian acquisitions as the curvature/relief experiment. Draw tissue locations by source chunk, with separate training and validation chunks and equal sampling weight per scroll. Use local CT gradients to orient the patch, choose a random tangent direction, and randomly flip the sign of the normal. The 24 × 24 measurement grid has 8 µm lateral spacing in all four arms. Eleven planes span −48 to +48 µm at 9.6 µm intervals. The three-plane subset consists of −19.2, 0 and +19.2 µm.

| Arm | Raw pretraining input depth | Tokenization | Ink readout input depth |
|---|---|---|---|
| native3 | −2, 0, +2 native voxels | Three channels, 2D spatial attention | Three physical offsets |
| fixed3 | Three physical offsets | Same channel encoder | Three physical offsets |
| token3 | Three physical offsets | Separate tokens at each depth | Three physical offsets |
| token11 | Eleven physical offsets | Same depth-aware encoder | Eleven physical offsets |

Both tokenized arms use the same number of parameters. A shared lateral stem acts on each plane. Attention first operates within each plane, then along the normal at each lateral position, then across the central plane. A learned 6 × 6 patch-position table and sinusoidal functions of signed depth in microns encode position. The readout uses the same centered local convolutional skip and 144 pooled features in both tokenized arms.

For every pretraining input, the targets are the same eight curvature and eight relief fields derived from the three clean **fixed-depth** planes. Use the smooth L1 loss and training-only zero-prediction normalization of the earlier joint run. Standardize the eleven-plane stack with the three fixed thin planes' mean and standard deviation, including during ink scoring. Standardize the native-spacing input using its own three planes. Within each seed draw the same raw sites, view frames, targets and central corruptions across all four arms. Use 15% lateral-location masking across depths and Gaussian noise with standard deviation 0.15. Two seeds (31, 79), batch 24, AdamW with learning rate 0.0004 and weight decay 0.01, gradient norm limit 2. Evaluate at 9,600 and 19,200 updates. Budgets match in examples and updates. The eleven-plane arm requires more arithmetic per example.

Freeze each encoder and train the existing donor-only readouts using registered CT layers. Reuse ink/bare pairs, weight tiles equally within segment and segments equally within specimen. Primary metric is the equal-specimen mean of comparisons between sites matched on four CT measurements for PHerc0139, PHerc0009B and PHerc0500P2. Secondary metrics are histogram-matched pair ranking, annotated-site AP and the Paris 4 hard pairs. Use a common eligibility mask across arms. Primary contrast for extra depth is token11 minus token3. Use fixed3 minus native3 for spacing and token3 minus fixed3 for tokenization. Compare with corresponding untrained architectures, and refit the 19,200-update eleven-plane encoder's readout after removing its eight additional input planes. Use paired spatial bootstrap intervals conditional on these reused specimens and seeds.

At the extended checkpoint also keep all eleven depth positions active but replace the six planes beyond ±19.2 µm with the nearest observed plane at ±19.2 µm. Keep the central five measurements and refit the donor readout. This perturbation asks whether the trained network benefits from the measured *outer* planes while retaining the dense near-surface grid.

### Exploratory follow-up

After inspecting the first seed's 9,600-update results, rerun token3 and token11 on seed 79 with the middle CT plane completely hidden on a random half of training examples. For those examples compute input normalization from the two measured flanks at ±19.2 µm and replace the center signal with noise. Keep the targets, architecture, learning rate, sites, two update budgets and unmasked downstream ink evaluation the same. This tests whether an explicit incentive to use neighboring planes changes ink transfer. Treat this single-seed follow-up as exploratory.
