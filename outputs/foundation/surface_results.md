# Surface pretraining and ink transfer

Three paired seeds compared pretraining on measured papyrus CT with training from scratch. A 5,000-update pretraining run saw 80,000 crop presentations sampled from 1,152 distinct crops. The table reports mean average precision (AP) across seeds on previously unseen scrolls. Each cell gives PHerc0841 / PHerc1447, in that order.

| Initialization | Fine-tune, 10% labels | Fine-tune, 100% | Frozen probe, 10% | Frozen probe, 100% |
|---|---:|---:|---:|---:|
| Scratch | 0.265 / 0.245 | 0.238 / 0.264 | 0.256 / 0.264 | 0.243 / 0.261 |
| Four means | 0.251 / 0.256 | 0.231 / 0.260 | 0.255 / 0.261 | 0.251 / 0.263 |
| Depth-resolved centre | 0.252 / 0.250 | 0.241 / 0.251 | 0.253 / 0.254 | 0.243 / 0.254 |
| Rectangular outpainting | 0.242 / 0.253 | 0.237 / 0.257 | 0.236 / 0.258 | 0.229 / 0.258 |
| Longer scratch | 0.267 / 0.252 | 0.226 / 0.288 | 0.251 / 0.259 | 0.231 / 0.258 |

Argus on the same scored pixels reached AP 0.851 / 0.674 and AUROC 0.936 / 0.789. The ink-positive fractions were 0.238 / 0.269 across 330,733 / 720,701 covered pixels. Argus serves as an operational reference, with separate training provenance.

### Scale-up gate

The proposed gate requires a mean 10%-label gain of at least 0.02 AP, positive gain on both objects, gains on at least two paired seeds, and at most 0.01 AP loss per object at full labels. Values below compare fine-tuning with ordinary scratch. Brackets show approximate paired 95% spatial-block intervals of the seed-averaged AP change. PHerc0841 contributed seven 1,024-pixel blocks and PHerc1447 contributed seventeen, so the intervals describe uncertainty over these labelled locations.

| Pretraining | ΔAP 0841 at 10% | ΔAP 1447 at 10% | Δ macro-AP at 10% | Seeds with gains on both | ΔAP at 100%, 0841 / 1447 | Gate |
|---|---:|---:|---:|---:|---:|---|
| Four means | -0.013 [-0.036, +0.012] | +0.011 [-0.005, +0.023] | -0.001 | 1/3 | -0.007 / -0.004 | Fail |
| Depth-resolved centre | -0.012 [-0.040, +0.012] | +0.005 [-0.009, +0.013] | -0.004 | 1/3 | +0.003 / -0.013 | Fail |
| Rectangular outpainting | -0.022 [-0.075, +0.008] | +0.008 [-0.002, +0.017] | -0.007 | 0/3 | -0.001 / -0.007 | Fail |

### What the representations learned

On 57 unseen, non-adjacent crops from five pretraining objects, a fresh linear head on the seed-0 frozen centre encoder predicted hidden depth profiles with mean absolute error 0.618 in normalized intensity units. The visible-region mean depth profile scored 0.728 and nearest visible boundary copying scored 0.731. Outpainting scored 0.700 against 0.771 and 0.760 for its controls. The coarse-target encoder scored 0.731. Each object had equal weight. PHercMANBp had no valid fresh crop after buffering. This is a reconstruction diagnostic with a newly fitted head trained for 600 updates on the original unlabeled patches. [Patch coordinates and errors](surface_5000_400/context_check.json)

A secondary check on four additional segment IDs per donor measured source-domain transfer. Physical overlap between alternate donor meshes remains unverified. The reversed-order column tests every full-data checkpoint after physically reversing its 16 input planes. A reversal need not remove all information.

| Fine-tuned model | Additional donor segments, AUROC 9B / 814 | Reversed-order target AP, 0841 / 1447 |
|---|---:|---:|
| Scratch | 0.646 / 0.532 | 0.248 / 0.289 |
| Four means | 0.660 / 0.529 | 0.248 / 0.285 |
| Depth-resolved centre | 0.652 / 0.519 | 0.246 / 0.280 |
| Rectangular outpainting | 0.654 / 0.527 | 0.249 / 0.286 |
| Longer scratch | 0.750 / 0.507 | 0.243 / 0.257 |

### Methods and limits

- The unlabeled stream comprised 192 measured, disjoint 128 × 128 × 16 patches from each of PHerc0139, 0172, 0211, 0343, MAN5 and MANBp. The compact 2D encoder received the 16 physical depth planes as input channels. A shared 4 × 4 stride-4 stem and four dilated residual blocks preserved a 32 × 32 feature grid. This tests a surface-stack representation at roughly 38 µm feature spacing.
- For centre prediction, the model saw pixels outside a 72 × 72 square and predicted a 64 × 64 centre. For rectangular outpainting, it saw 48 × 48 central pixels and predicted 4,096 samples from the exterior ring beyond a four-pixel guard. The tasks matched scored area and differed in visible area. Each crop used normalization statistics from visible pixels. The dense loss included raw and locally detrended 4 × 4 pooled targets. The coarse arm predicted four pooled depth means.
- Donor ink training used 617 eligible crops across 10 PHerc0814 and 10 PHerc0009B segments. Low budget kept one segment per donor, yielding 64 crops. Every method used the same split, supervised patch streams and head initialization for each seed. Unmarked pixels carried zero loss. Training for 400 ink updates either optimized the shallow head alone or all weights. The longer scratch controls added the observed wall time of the slowest pretraining arm per seed, with synchronization every 50 updates. Other concurrent GPU work makes these approximate compute matches.
- Each target segment contributed 96 randomly selected, nonoverlapping eligible patches from a regular grid without using ink class to choose them. Evaluation used only the central 64 × 64 pixels with both valid CT and a certainty label. The two PHerc1447 windings were pooled by pixel. No target scroll contributed CT, labels or checkpoint choices to training. The model used cached surface stacks, with no learned geometric registration.
- Limited crop diversity, two test objects, coarse features and the small donor training budget constrain generalization of this result. The published Argus positive control establishes readable information on these test locations. All target and donor measurements use released labels with their original provenance.

A warmed 200-step centre-pretraining calibration at batch size 16 on the NVIDIA GB10 took 2.06 s (1553 crop presentations/s). Peak framework allocation was 597 MiB including GPU-resident patch arrays. The 288 MiB unlabeled uint8 cache was reused throughout. These timings exclude collecting the source renders. [Measured calibration](surface_5000_400/calibration.json)

### Reproduction

Run these commands at the repository root on a CUDA host with the project data and environment. The full run saves checkpoint weights, per-seed AP and AUROC, input-order checks and core logits. [Shared patch manifest](manifest.json) · [All paired intervals and seed metrics](surface_5000_400/summary.json) · [Training log](surface_full.log)

```bash
.venv/bin/python -I code/foundation/prepare_surface.py
.venv/bin/python -I code/foundation/train_surface.py
.venv/bin/python -I code/foundation/context_checks.py
.venv/bin/python -I code/foundation/report_surface.py
.venv/bin/python -I code/foundation/order_surface.py
.venv/bin/python -I code/foundation/donor_surface_check.py
.venv/bin/python -I code/foundation/calibrate_surface.py
.venv/bin/python -I code/foundation/write_surface_report.py
```
