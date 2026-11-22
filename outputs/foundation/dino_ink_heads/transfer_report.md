# Head interventions in the frozen native Paris4 reader

The selected head ranked 4 of 16 by nominal AP loss. The loss interval was +0.0004 [-0.0006, +0.0016]. The excess loss over the equal-weight peer mean was +0.0003 [-0.0006, +0.0016]. Both intervals include zero. This intervention establishes a logit perturbation, with little evidence that the frozen native reader depends specifically on the selected head for ink discrimination.

The donor-selected DINOvol PS8 head is block 22, head 8 (zero-based). Each intervention zeros one head's 54 weighted-value channels at every patch and prefix token immediately before the attention output projection. All encoder weights, projection biases, feature normalization and trilinear interpolation, and the independent donor-trained native logistic coefficients are fixed. The primary outcome pools all 71 registered Paris4 sites at the exported surface. Intervals are paired 95% bootstrap intervals from resampling sites within each winding. Signed ranks are descriptive.

Replaying the unchanged final two blocks exactly reproduced the full DGX forward on all 71 sites. The first-batch selected ablation also exactly matched a full independently hooked forward. The intact DGX and RTX logistic scores correlate at 0.999999, with RMS difference 0.00101 and maximum absolute difference 0.00586.

## Selected head versus peer interventions

| Cohort | Depth (µm) | Intact AP | Selected AP drop [95%] | Mean peer drop | Excess selected drop [95%] | Rank of 16 |
|---|---:|---:|---|---:|---|---:|
| pooled | -57.6 | 0.2180 | -0.0003 [-0.0017, +0.0004] | +0.0001 | -0.0004 [-0.0018, +0.0003] | 14 |
| pooled | +0.0 | 0.2708 | +0.0004 [-0.0006, +0.0016] | +0.0001 | +0.0003 [-0.0006, +0.0016] | 4 |
| pooled | +57.6 | 0.1858 | +0.0000 [-0.0009, +0.0009] | -0.0000 | +0.0000 [-0.0009, +0.0008] | 7 |
| Paris4_w00 | -57.6 | 0.2808 | +0.0001 [-0.0018, +0.0019] | +0.0002 | -0.0001 [-0.0023, +0.0015] | 8 |
| Paris4_w00 | +0.0 | 0.3830 | +0.0015 [-0.0002, +0.0050] | +0.0004 | +0.0011 [-0.0006, +0.0044] | 4 |
| Paris4_w00 | +57.6 | 0.2147 | +0.0014 [+0.0001, +0.0049] | +0.0000 | +0.0013 [+0.0002, +0.0046] | 1 |
| Paris4_w01 | -57.6 | 0.1509 | -0.0006 [-0.0020, +0.0000] | -0.0001 | -0.0005 [-0.0018, +0.0000] | 16 |
| Paris4_w01 | +0.0 | 0.1881 | -0.0006 [-0.0019, +0.0004] | -0.0001 | -0.0005 [-0.0015, +0.0004] | 15 |
| Paris4_w01 | +57.6 | 0.1577 | -0.0013 [-0.0039, -0.0001] | -0.0000 | -0.0012 [-0.0039, -0.0001] | 16 |

A positive AP drop means the intervention reduced discrimination. Excess drop compares the selected head with the equal-weight mean of the 15 separate peer interventions.

Winding-specific and off-surface comparisons are secondary. Per-head intervals are descriptive and unadjusted.

## All nominal-depth interventions

| Head | AP | AUROC | AP drop [95%] | RMS logit change |
|---:|---:|---:|---|---:|
| 0 | 0.2699 | 0.5655 | +0.0009 [+0.0002, +0.0020] | 0.0056 |
| 1 | 0.2711 | 0.5664 | -0.0002 [-0.0008, +0.0002] | 0.0048 |
| 2 | 0.2710 | 0.5663 | -0.0002 [-0.0014, +0.0006] | 0.0056 |
| 3 | 0.2710 | 0.5665 | -0.0001 [-0.0008, +0.0007] | 0.0029 |
| 4 | 0.2708 | 0.5661 | +0.0001 [-0.0010, +0.0015] | 0.0116 |
| 5 | 0.2707 | 0.5663 | +0.0001 [-0.0003, +0.0004] | 0.0025 |
| 6 | 0.2709 | 0.5664 | -0.0000 [-0.0007, +0.0006] | 0.0063 |
| 7 | 0.2711 | 0.5668 | -0.0003 [-0.0008, +0.0001] | 0.0026 |
| 8 | 0.2705 | 0.5660 | +0.0004 [-0.0006, +0.0016] | 0.0075 |
| 9 | 0.2710 | 0.5663 | -0.0001 [-0.0007, +0.0004] | 0.0045 |
| 10 | 0.2710 | 0.5664 | -0.0001 [-0.0005, +0.0002] | 0.0019 |
| 11 | 0.2711 | 0.5663 | -0.0002 [-0.0007, +0.0002] | 0.0027 |
| 12 | 0.2702 | 0.5660 | +0.0006 [-0.0007, +0.0017] | 0.0082 |
| 13 | 0.2702 | 0.5661 | +0.0006 [-0.0006, +0.0017] | 0.0065 |
| 14 | 0.2705 | 0.5664 | +0.0003 [-0.0002, +0.0007] | 0.0045 |
| 15 | 0.2712 | 0.5670 | -0.0004 [-0.0019, +0.0009] | 0.0055 |

## Reproduce

```sh
.venv/bin/python -I code/foundation/dino_ink_head_transfer.py
```

Use `--phase report` to reuse the saved features. The command expects the locked native reader and the prepared Paris4 truth file. Paris4 CT was included in the released encoder's self-supervised training.

[Frozen analysis plan](transfer_protocol.md) · [Full numeric results](transfer_results.json) · [Feature replay audit](transfer_feature_audit.json) · [Frozen reader audit](transfer_reader_audit.json)
