# Joint transformer optical transfer

The locked PHerc. Paris 2 Fr 47 benchmark covers 49 pairs in 19 spatial blocks and 193,455 jointly material-masked pixels. Ink prevalence is 0.197. Infrared darkness reached AP 0.792 aligned and 0.294 after the fixed 1.24 mm lateral shift. The labels were drawn from that photograph.

The joint checkpoints alternate masked 3D cube completion and surface outpainting before donor ink fitting. Both families use 8³ parent tokens. The nested encoder mixes eight 4³ subtokens within each parent. Each model is compared with its own architecture-matched scratch at 400 supervised steps. Seeds 0–2 and both donor budgets were fixed before fragment scoring. Inference ran in float32 on the Intel CPU at mcr.local.

The optical benchmark kept the 16 measured CT planes in public file order, with reversal as a sensitivity check. The CT-to-ink depth sign relative to the donor scrolls is unverified. This is one exposed papyrus specimen.

## 10% donor region budget

| Family | Fit | Seed APs | Aligned AP | AUROC | Shifted AP | Reversed AP | Aligned − shifted [95%] | Joint − own scratch [95%] |
|---|---|---|---:|---:|---:|---:|---|---|
| plain | scratch | 0.2113 / 0.2479 / 0.2286 | 0.2293 | 0.5531 | 0.1695 | 0.2279 | +0.0598 [+0.0128, +0.1261] | — |
| plain | joint | 0.2108 / 0.2860 / 0.2271 | 0.2413 | 0.5857 | 0.2033 | 0.2234 | +0.0380 [-0.0080, +0.0807] | +0.0120 [-0.0454, +0.0582] |
| nested | scratch | 0.1882 / 0.2540 / 0.2652 | 0.2358 | 0.5698 | 0.2270 | 0.2487 | +0.0088 [-0.0491, +0.0869] | — |
| nested | joint | 0.2275 / 0.2820 / 0.2287 | 0.2461 | 0.5834 | 0.2007 | 0.2193 | +0.0454 [+0.0030, +0.0985] | +0.0103 [-0.0498, +0.0619] |

Nested-minus-plain joint AP was +0.0048 [-0.0318, +0.0497]. The difference in gains over each family's scratch was -0.0018 [-0.0900, +0.0874].

## 100% donor region budget

| Family | Fit | Seed APs | Aligned AP | AUROC | Shifted AP | Reversed AP | Aligned − shifted [95%] | Joint − own scratch [95%] |
|---|---|---|---:|---:|---:|---:|---|---|
| plain | scratch | 0.1992 / 0.1948 / 0.1858 | 0.1933 | 0.4885 | 0.1925 | 0.2305 | +0.0008 [-0.0280, +0.0227] | — |
| plain | joint | 0.2111 / 0.1991 / 0.2063 | 0.2055 | 0.5070 | 0.1976 | 0.2471 | +0.0079 [-0.0232, +0.0325] | +0.0122 [+0.0001, +0.0253] |
| nested | scratch | 0.1948 / 0.2003 / 0.2008 | 0.1986 | 0.4980 | 0.1944 | 0.2187 | +0.0042 [-0.0195, +0.0257] | — |
| nested | joint | 0.2160 / 0.2058 / 0.2124 | 0.2114 | 0.5142 | 0.1975 | 0.2303 | +0.0139 [-0.0274, +0.0476] | +0.0127 [-0.0039, +0.0297] |

Nested-minus-plain joint AP was +0.0059 [-0.0105, +0.0251]. The difference in gains over each family's scratch was +0.0005 [-0.0100, +0.0136].

Intervals reuse the benchmark's 500 paired spatial-block resamples and average fixed seeds within draws. All alignments and controls use the same locked label and material mask.

[Locked fragment protocol](fragment_protocol.md) · [Per-seed measurements and paired draws](joint_optical.json)
