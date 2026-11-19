Bold = the scroll that was held out of training (zero-shot); per-seed values in brackets. Scroll 1 labels are the standard model's map.
| training data | runs | PHerc 0814 (label AP) | PHerc 0841 | PHerc 0009B | Scroll 1 region 1 (agreement) | Scroll 1 region 2 |
|---|---|---|---|---|---|---|
| three other scrolls (the weak model) | 2 | 0.495 | 0.555 | 0.674 | 0.429 | 0.342 |
| three other scrolls + Scroll 1 (7 regions) | 2 | 0.482 | 0.590 | 0.672 | 0.658 | 0.590 |
| Scroll 1 only (7 regions) | 1 | 0.374 | 0.480 | 0.372 | 0.809 | 0.770 |
| two other scrolls, PHerc 0814 held out | 3 | **0.460 (0.463, 0.465, 0.452)** | 0.550 | 0.696 | 0.386 | 0.303 |
|   + Scroll 1, 2 regions | 3 | **0.474 (0.477, 0.476, 0.468)** | 0.610 | 0.691 | (trained on) | (trained on) |
|   + Scroll 1, 9 regions | 3 | **0.477 (0.489, 0.485, 0.458)** | 0.627 | 0.696 | (trained on) | (trained on) |
| two other scrolls, PHerc 0841 held out | 3 | 0.485 | **0.521 (0.528, 0.506, 0.530)** | 0.674 | 0.321 | 0.235 |
|   + Scroll 1, 2 regions | 3 | 0.514 | **0.565 (0.589, 0.552, 0.555)** | 0.678 | (trained on) | (trained on) |
|   + Scroll 1, 9 regions | 3 | 0.506 | **0.600 (0.599, 0.599, 0.603)** | 0.687 | (trained on) | (trained on) |
| two other scrolls, PHerc 0009B held out | 3 | 0.478 | 0.514 | **0.530 (0.534, 0.533, 0.524)** | 0.346 | 0.286 |
|   + Scroll 1, 2 regions | 3 | 0.512 | 0.618 | **0.581 (0.570, 0.579, 0.595)** | (trained on) | (trained on) |
|   + Scroll 1, 9 regions | 3 | 0.504 | 0.648 | **0.572 (0.549, 0.588, 0.580)** | (trained on) | (trained on) |

Gain on the held-out scroll from adding Scroll 1 text (same seed, with minus without):

| held-out scroll | + 2 regions, per seed | mean | + 9 regions, per seed | mean |
|---|---|---|---|---|
| PHerc 0814 | +0.014, +0.012, +0.017 | +0.014 | +0.026, +0.020, +0.007 | +0.018 |
| PHerc 0841 | +0.060, +0.046, +0.025 | +0.044 | +0.070, +0.093, +0.074 | +0.079 |
| PHerc 0009B | +0.036, +0.046, +0.071 | +0.051 | +0.015, +0.055, +0.056 | +0.042 |
