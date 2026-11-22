# Does the crackle detector’s learning rate explain its uneven loss curve?

Lowering the peak learning rate smoothed the fixed-validation loss curve in both seeds. At a matched 12,000-update budget, the original peak of 0.0001 gave the strongest validation ranking. The scroll comparisons show little evidence that a lower peak improves ink detection.

| Peak learning rate | Typical loss jump per 100 updates | Typical loss jump per 400 updates | Selected validation AP | Best validation AP allowing all 12,000 updates | Mean validation AP over final 1,600 updates | Mean validation loss over final 1,600 updates |
|---|---:|---:|---:|---:|---:|---:|
| 1e-4 | 0.088 | 0.096 | 0.388 | 0.388 | 0.375 | 0.999 |
| 3e-5 | 0.046 | 0.052 | 0.334 | 0.349 | 0.342 | 1.057 |
| 1e-5 | 0.030 | 0.033 | 0.331 | 0.331 | 0.312 | 1.114 |

Cutting the peak to 0.00003 reduced the typical loss jump by 47.7%. Cutting it to 0.00001 reduced it by 65.8%. Loss variation across successive randomized minibatches stayed similar. The mean within-interval standard deviations were 0.081, 0.079, 0.078 in descending rate order. On fixed training crops, the typical loss jumps were 0.010, 0.006, 0.003. [Per-seed results](validation.json)

![Full matched trajectories for both seeds, with validation loss, validation average precision and fixed-training-crop loss.](learning_curves.png)

The standard stopping rule chose updates 9,200 and 6,000 for the original rate, the same steps chosen in the earlier experiment. At 0.00003 it chose the starting checkpoint for seed 0 and update 2,400 for seed 1. At 0.00001 it kept both starting checkpoints. The 12,000-update validation columns above measure what happened after the rule would have stopped a slower run. The equal-budget tail still favored 0.0001. The lowest-rate scroll results therefore measure the incoming weights selected by validation. [Frozen selection](selection.json)

## Ink texture transfer

| Peak learning rate | Fresh buffered tiles, 335 pairs | Fresh adjacent tiles, 357 pairs | Earlier tiles, 861 pairs | Seven reserved community images, mean AP |
|---|---:|---:|---:|---:|
| 1e-4 | 65.5% | 59.4% | 56.9% | 0.504 |
| 3e-5 | 66.2% | 57.3% | 53.3% | 0.495 |
| 1e-5 | 65.7% | 58.5% | 54.3% | 0.493 |

The threefold-lower rate improved the observed buffered-tile score by 0.7 percentage points, with a paired 95% interval of −3.4 to +4.9 points. On adjacent tiles its change was −2.2 points [−6.3, +1.5], and on the previously tested tiles it was −3.6 points [−9.9, +1.0]. Regions and checkpoints were fixed before reading model scores on the additional tiles. The archived extended detector reproduced its previous 861-pair aggregate.


## Comparison

Each of the six runs started from the previous longer-trained checkpoint for its seed. The DGX ran seed 0 and the RTX ran seed 1. For a given seed every rate drew the same 24-example minibatches and used the same augmentations, optimizer reset, gradient clipping and architecture. The cosine schedule retained its shape and ended at one tenth of its starting rate. All runs completed 12,000 updates.

I recorded loss and ranking on the same two complete validation images every 100 updates. I measured the typical loss jump by squaring each successive difference, averaging, and taking the square root, first within each seed and then averaging the two results. This measures how far loss moves between checks, including movement from learning. A second measure used six fixed training minibatches (144 crops) and a third used the variation between the randomized training minibatches. The 100-update readings were diagnostic. Checkpoints were eligible only every 400 updates, as before, and the same 3,200-update patience rule selected among them. A fixed-budget comparison also uses every run’s last 1,600 updates, including any after that rule would have stopped it. The rate choice used the mean selected validation average precision (AP) before scoring the scroll. [Protocol](protocol.md) · [Training implementation](../../../code/foundation/crackle_learning_rate.py) · [Validation summaries and checkpoint hashes](validation.json)

The transfer endpoint is the proportion of matched pairs where a marked ink site scores above a nearby strongly grooved site on supervised bare papyrus. All rates evaluated identical pairs. Tiles get equal weight in each segment and segments get equal weight in the endpoint. Paired intervals resample segments and then tiles. The strictly buffered cohort contains 335 pairs across 22 fresh tiles, with 20 tiles on one segment and two on another. A third segment had no qualifying tiles after the spatial buffer. The separate adjacent cohort contains 357 pairs across 28 fresh tiles from all three segments. Those tiles share no pixels with the earlier 861-pair cohort, but touch its tiles along a side or corner. A feature-match screen flagged no duplicate training or validation images. These cohorts all come from the same Paris 4 scan. [Buffered sites](sites.json) · [Adjacent sites](adjacent/sites.json) · [Transfer results](scroll.json) · [Reserved community images](reserved_images.json)

## Reproduce

Use the project environment and the saved checkpoints from the preceding longer-training experiment. The RTX project used `CRACKLE_CASES=/tmp/scrollprize-data/crackle_scale`. Copy its seed 1 histories and weights back before scoring. The model chosen by donor validation uses the same peak rate and checkpoint steps as the existing `extended` inference variant. [Existing inference instructions](../extended_texture/report.md) · [Scoring implementation](../../../code/foundation/crackle_learning_rate_score.py)

```sh
p=.venv/bin/python
src=code/foundation
$p $src/crackle_learning_rate.py 0
$p $src/crackle_learning_rate.py 1
$p $src/crackle_learning_rate_score.py prepare
$p $src/crackle_learning_rate_score.py prepare-adjacent
$p $src/crackle_learning_rate_score.py score
$p $src/crackle_learning_rate_score.py summarize
$p $src/crackle_learning_rate_figure.py
```

