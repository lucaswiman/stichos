# Did more training, capacity, or rotated examples help?

The earlier writing-face run ended while it still had a little room to learn. Longer training improved its fixed validation loss, with a small change on Paris 4. The direct crackle detector had more room on the annotated training-series validation images. Rotations produced the biggest validation improvement, but the original scroll’s matched ink and groove sites remained about equally difficult.

## What the losses showed

The original jobs stopped at specified update counts and drew examples with replacement. The gaps between their logged training minibatches were too large to establish a loss slope. In the last 600-update writing-face stage, the logged minibatch loss went from 0.913 to 1.090 for seed 38 and from 1.080 to 1.227 for seed 81 between updates 300 and 600. I repeated that schedule with the same data and seeds, scoring the same held-out examples throughout. Mean writing-face validation loss fell from **0.7486 at update 500** to **0.7479 at 550** and **0.7459 at 600**. The actual archived checkpoints scored 0.7460. Starting directly from those checkpoints, another 1,800 updates brought the two-seed mean to **0.7401**. The replay weights differed slightly from the archived weights, so the intermediate observations describe a repeat run. [Replay, seed 38](replay_adapt_recto_38.json) · [Replay, seed 81](replay_adapt_recto_81.json) · [Original writing-face training](../raw_sheet/report.md)

For the **direct crackle detector**, the archived validation AP rose from 0.262 to 0.269 and from 0.265 to 0.289 in the two seeds between updates 1,400 and 1,800. Both selected the final checkpoint. Their last logged training minibatch losses moved in different directions. In independent replays, the mean fixed validation loss at updates 1,700, 1,750 and 1,800 was 1.182, 1.223 and 1.183. The original schedules left room for better ranking without showing a steady decline in loss at the end. The crackle replays also produced different weights, with larger run-to-run differences than the writing-face replays. All comparisons below start from the actual saved weights. [Original seed 0](../original_crackle/training_0.json) · [Original seed 1](../original_crackle/training_1.json) · [Crackle replay 0](replay_crackle_0.json) · [Crackle replay 1](replay_crackle_1.json)

![Validation loss and average precision at 300-update intervals for the two detectors.](learning_curves.png)

The curves give the mean across the two seeds at the same update. The table below averages each seed’s independently selected validation AP, then uses the selected models together to score the target. [Selection steps and checkpoint hashes](selection.json)

## Direct detection of ink texture

| Training | Parameters | Crackle validation AP | Seven reserved images, AP | Paris 4 ink outranks groove | Original π / σ AUROC |
|---|---:|---:|---:|---:|---:|
| Previous checkpoint | 307,409 | 0.279 | 0.476 | 70.3% | 0.721 / 0.690 |
| Train longer | 307,409 | 0.331 | 0.493 | 71.2% | 0.741 / 0.712 |
| Larger transformer | 572,497 | 0.330 | 0.492 | 71.3% | 0.739 / 0.712 |
| Arbitrary rotations | 307,409 | **0.417** | **0.495** | 70.3% | 0.725 / 0.677 |

All continuations improved average precision on the seven reserved community images. Rotations gained 0.0185 AP over the original there (paired 95% image interval +0.0108 to +0.0263). Their advantage over simply training longer was 0.0020 (−0.0140 to +0.0184). On Paris 4, 409 comparisons pair marked ink with grooved papyrus. The eight regions receive equal weight. The changes relative to the original were **+0.84 percentage points** [−0.44, +2.38] for longer training, **+0.95** [−0.38, +2.41] for the larger transformer and **−0.02** [−2.25, +2.08] for rotations. The sparse evaluation reproduced the archived original decision for every pair. The two historical outlines are interpretations of the scan. [Regional and image-level results](texture_results.json) · [Historical registration and source](../original_crackle/report.md)

![Historical π and σ on the same CT image with original scores and the validation-selected rotation scores.](historical_comparison.jpg)

## 3D writing face and inter-sheet gaps

| Training | Parameters | Writing-face validation AP | Paris 4 writing-face AP | Paris 4 gap AUROC | Original crackle weighted by writing-face score, ink outranks groove |
|---|---:|---:|---:|---:|---:|
| Previous checkpoint | 160,768 | 0.265 | 0.2497 | 0.99991 | 62.5% |
| Train longer | 160,768 | 0.275 | 0.2522 | 0.99990 | 63.3% |
| Larger transformer | 425,856 | 0.275 | 0.2486 | 0.99989 | 62.8% |
| Arbitrary rotations | 160,768 | 0.277 | 0.2527 | 0.99991 | 60.4% |

Average writing-face prevalence was 0.179 on the same 20 test cubes. Rotations gained 0.0030 AP over the original [0.0007, 0.0053] and 0.0005 over longer training [−0.0011, +0.0021]. The original direct crackle score alone achieved 70.3% on the same pairs. All three revised writing-face scores still reduced texture discrimination when multiplied into the direct detector. [Cube-level results and paired intervals](face_results.json)

## Training and evaluation details

- I trained three continuations for each of two seeds per task, with the DGX and RTX running different seeds. Each branch started at the same archived checkpoint for its seed, reset AdamW, used the same learning-rate schedule peaking at 0.0002, drew the same crops in the same order, and ran 1,800 updates. All weights were trainable. The larger models used four attention blocks and 512-unit feed-forward layers, versus two blocks and 128-unit layers originally. The added capacity was initialized to preserve the starting model function. The convolutional front end and field of view stayed fixed. This tests expanding a trained model.
- The original 2D augmentation already included all eight square symmetries. The 3D training used axis permutations and flips, covering all 48 cube symmetries. The rotation arms independently transformed half the presentations with continuous angles and retained the original discrete augmentations. Across the complete two-seed runs, this yielded 43,306 rotated texture patches and 18,037 rotated volumes drawn from the same source scans. CT used linear interpolation, labels used nearest neighbor, and the loss ignored out-of-bounds targets. This intervention changes orientation and introduces resampling together.
- I logged mean training loss over each 300-update interval. Fixed writing-face validation used 16 crops from each of ten donor cubes. Fixed crackle validation used both images from the original 5956 validation series. The writing-face validation loss measures the binary face objective. Its training loss also includes the material objective. Each seed’s checkpoint was selected by its validation AP, including the original as a candidate. The rotation arms led on mean validation AP for both tasks before I evaluated the target. The target benchmarks had been used in earlier experiments. The intervals describe variability within these measured regions or images. [Protocol](protocol.md) · [Training](../../../code/foundation/simple_scale.py) · [Evaluation](../../../code/foundation/simple_scale_score.py)

## Run the checkpoints

From the repository root, this scores a grayscale surface CT plane with the existing detector continued at its original size. The other tested options are `original`, `larger` and `rotated`. The existing default remains `original`. [Inference script](../../../code/foundation/detect_original_crackle.py) · [Longer-trained seed 0](crackle_longer_0.pt) · [Longer-trained seed 1](crackle_longer_1.pt) · [Rotated seed 0](crackle_rotated_0.pt) · [Rotated seed 1](crackle_rotated_1.pt)

```sh
.venv/bin/python code/foundation/detect_original_crackle.py surface.tif scores.tif --pitch-um 8 --variant longer
```

With the existing raw-sheet and crackle caches, reproduce the comparisons from the project root. On the RTX, set `RAW_SHEET_DATA` and `CRACKLE_CASES` to its cached input directories and copy the selected checkpoints and histories back before scoring.

```sh
for seed in 38 81
do
  .venv/bin/python code/foundation/simple_scale.py face "$seed"
  .venv/bin/python code/foundation/simple_scale_replay.py "$seed"
done
for seed in 0 1
do
  .venv/bin/python code/foundation/simple_scale.py crackle "$seed"
  .venv/bin/python code/foundation/simple_scale_replay.py "$seed" --crackle
done
.venv/bin/python code/foundation/simple_scale_score.py
.venv/bin/python code/foundation/simple_scale_figures.py
```

