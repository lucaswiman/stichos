Bold = the scroll that was held out of training (zero-shot); per-seed values in brackets. Scroll 1 labels are the standard model's map.
| training data | runs | PHerc 0814 (label AP) | PHerc 0841 | PHerc 0009B | Scroll 1 region 1 (agreement) | Scroll 1 region 2 |
|---|---|---|---|---|---|---|
| three other scrolls (the weak model) | 2 | 0.495 | 0.555 | 0.674 | 0.429 | 0.342 |
| three other scrolls + Scroll 1 (7 regions) | 2 | 0.482 | 0.590 | 0.672 | 0.658 | 0.590 |
| Scroll 1 only (7 regions) | 1 | 0.374 | 0.480 | 0.372 | 0.809 | 0.770 |
| two other scrolls, PHerc 0814 held out | 1 | **0.463** | 0.551 | 0.702 | 0.388 | 0.289 |
|   + Scroll 1, 9 regions | 1 | **0.489** | 0.643 | 0.681 | (trained on) | (trained on) |
| two other scrolls, PHerc 0841 held out | 1 | 0.493 | **0.528** | 0.667 | 0.350 | 0.264 |
|   + Scroll 1, 9 regions | 1 | 0.513 | **0.599** | 0.694 | (trained on) | (trained on) |
| two other scrolls, PHerc 0009B held out | 1 | 0.480 | 0.508 | **0.534** | 0.333 | 0.261 |
|   + Scroll 1, 9 regions | 1 | 0.491 | 0.644 | **0.549** | (trained on) | (trained on) |

Gain on the held-out scroll from adding Scroll 1 text (same seed, with minus without):

| held-out scroll | + 2 regions, per seed | mean | + 9 regions, per seed | mean |
|---|---|---|---|---|
| PHerc 0814 |  |  | +0.026 | +0.026 |
| PHerc 0841 |  |  | +0.070 | +0.070 |
| PHerc 0009B |  |  | +0.015 | +0.015 |
