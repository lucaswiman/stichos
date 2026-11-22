# Joint masked pretraining of volumetric transformers

Both tokenizers used the same six global attention blocks (width 192, six heads) and 8³ parent lattice. The plain tokenizer linearly projects 512 measured voxel values. The nested tokenizer embeds eight 4³ children inside each visible parent, applies one local four-head transformer block at width 48, then merges the ordered children. The shared decoder uses distance-biased attention to the nearest 16 observed parent features. Each seed alternated 1,600 cube-centre and 1,600 sheet-outpainting updates. Each downstream model was fully fine-tuned on PHerc0814 and PHerc0009B donor labels.

| Tokenizer | Initialization | Low AP 0841 / 1447 | Full AP 0841 / 1447 | Low AUROC 0841 / 1447 | Full AUROC 0841 / 1447 |
|---|---|---:|---:|---:|---:|
| plain | joint | 0.249 / 0.269 | 0.256 / 0.263 | 0.512 / 0.502 | 0.526 / 0.488 |
| plain | scratch | 0.229 / 0.260 | 0.238 / 0.267 | 0.474 / 0.497 | 0.508 / 0.489 |
| plain | matched | 0.228 / 0.242 | 0.253 / 0.275 | 0.480 / 0.467 | 0.534 / 0.531 |
| nested | joint | 0.251 / 0.265 | 0.239 / 0.261 | 0.501 / 0.506 | 0.510 / 0.485 |
| nested | scratch | 0.300 / 0.265 | 0.237 / 0.267 | 0.588 / 0.511 | 0.507 / 0.491 |
| nested | matched | 0.252 / 0.272 | 0.249 / 0.291 | 0.531 / 0.512 | 0.514 / 0.520 |

Entries are equal-seed means. Ordinary scratch used the same 400 ink updates. Matched scratch extended each fresh encoder's supervised training by its architecture- and seed-specific pretraining wall time on the RTX 4060. The limited-label fit used one segment from each donor. Full supervision used ten segments per donor.

| Paired AP contrast | Labels | Δ 0841 [95% interval] | Δ 1447 [95% interval] | Mean Δ |
|---|---|---:|---:|---:|
| plain joint − scratch | low | +0.020 [-0.007, +0.040] | +0.009 [-0.013, +0.027] | +0.014 |
| plain joint − scratch | full | +0.018 [-0.000, +0.036] | -0.003 [-0.011, +0.008] | +0.007 |
| plain joint − matched | low | +0.022 [+0.003, +0.031] | +0.027 [+0.009, +0.052] | +0.025 |
| plain joint − matched | full | +0.003 [-0.040, +0.041] | -0.011 [-0.046, +0.024] | -0.004 |
| nested joint − scratch | low | -0.049 [-0.127, +0.008] | -0.001 [-0.033, +0.036] | -0.025 |
| nested joint − scratch | full | +0.003 [-0.005, +0.013] | -0.005 [-0.009, -0.002] | -0.001 |
| nested joint − matched | low | -0.002 [-0.059, +0.064] | -0.008 [-0.039, +0.031] | -0.005 |
| nested joint − matched | full | -0.009 [-0.028, +0.003] | -0.029 [-0.070, -0.002] | -0.019 |
| Nested − plain, joint | low | +0.001 [-0.014, +0.014] | -0.004 [-0.027, +0.027] | -0.002 |
| Difference in joint gains over scratch | low | -0.069 [-0.145, -0.009] | -0.010 [-0.047, +0.040] | -0.039 |
| Nested − plain, joint | full | -0.016 [-0.035, +0.002] | -0.002 [-0.018, +0.010] | -0.009 |
| Difference in joint gains over scratch | full | -0.016 [-0.027, -0.000] | -0.002 [-0.012, +0.005] | -0.009 |

The last contrast subtracts the two initialization-specific scratch baselines before comparing tokenizers. Every spatial replicate uses identical resampled blocks across the terms and seeds of a contrast. Exact point estimates pool certainty-marked pixels within each object. Approximate intervals use 500 block resamples and 1,024 score-quantile bins. The seven PHerc0841 and seventeen PHerc1447 blocks describe uncertainty within these labelled locations.

| Tokenizer | Low macro gain | Both objects improve | Seeds improving both | Worst full change | Scale-up gate |
|---|---:|---|---:|---:|---|
| plain | +0.014 | yes | 2/3 | -0.003 | Fail |
| nested | -0.025 | no | 0/3 | -0.005 | Fail |

The gate requires at least +0.02 low-label macro AP over scratch, positive change on both objects, gains on both in at least two seeds, and at most 0.01 full-label AP loss on either object.

| Tokenizer | Source holdout task | Reconstruction loss | Wrong context | Zero prediction | Nearest parent |
|---|---|---:|---:|---:|---:|
| plain | cube | 0.430 | 0.540 | 0.489 | 0.748 |
| plain | outpaint | 0.328 | 0.466 | 0.420 | 0.430 |
| nested | cube | 0.425 | 0.542 | 0.489 | 0.748 |
| nested | outpaint | 0.327 | 0.470 | 0.420 | 0.430 |

Lower reconstruction loss is better. These losses use held-out source CT. The endpoint and contrast values, source validations and protocols are in the accompanying JSON. [Measurements](joint_transformer.json)
