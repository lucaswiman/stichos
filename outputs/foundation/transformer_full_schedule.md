# Full-budget cubic transformer continuation

Six original DGX checkpoints continued on the RTX 4060 Ti from their exact donor-fitted encoder and head weights. The two arms used identical fresh donor crop sequences within each of three seeds. AdamW state was reset once. Learning rate warmed to 3 × 10⁻⁵ across 25 updates and decayed by cosine to zero over the 3,456 additional updates. The +400 evaluation was an intermediate checkpoint.

At a batch size of 8, 3,856 total updates over 617 donor crops yield 49.997 expected crop exposures. The original 400 updates over 64 low-budget crops yield 50.000. The held-out regions and masked certainty labels match the original evaluation.

- dgx (NVIDIA GB10) reproduced step-400 scores with maximum AP drift 0.00000 and maximum per-checkpoint 99th-percentile absolute logit difference 0.00000.
- mcr (NVIDIA GeForce RTX 4060 Ti) reproduced step-400 scores with maximum AP drift 0.00002 and maximum per-checkpoint 99th-percentile absolute logit difference 0.00781.

Each arm's start refers to the original weights evaluated on mcr.local, the same host as the two continuation checkpoints.

## PHerc0841

Ink prevalence 0.2380 on 330,733 pixels in 7 spatial blocks.

| Additional updates | Scratch AP | Scratch vs start [95%] | Outpaint AP | Outpaint vs start [95%] | Outpaint vs scratch [95%] |
|---:|---:|---|---:|---|---|
| 0 | 0.2377 | — | 0.2411 | — | +0.0034 [+0.0013, +0.0048] |
| 400 | 0.2664 | +0.0287 [-0.0022, +0.0658] | 0.2734 | +0.0323 [+0.0049, +0.0671] | +0.0069 [+0.0017, +0.0134] |
| 3,456 | 0.3118 | +0.0741 [-0.0125, +0.1460] | 0.3258 | +0.0848 [+0.0140, +0.1635] | +0.0141 [-0.0071, +0.0623] |

## PHerc1447

Ink prevalence 0.2691 on 720,701 pixels in 17 spatial blocks.

| Additional updates | Scratch AP | Scratch vs start [95%] | Outpaint AP | Outpaint vs start [95%] | Outpaint vs scratch [95%] |
|---:|---:|---|---:|---|---|
| 0 | 0.2670 | — | 0.2662 | — | -0.0007 [-0.0040, +0.0026] |
| 400 | 0.2562 | -0.0108 [-0.0246, +0.0083] | 0.2568 | -0.0094 [-0.0227, +0.0058] | +0.0007 [-0.0061, +0.0057] |
| 3,456 | 0.2624 | -0.0046 [-0.0255, +0.0293] | 0.2807 | +0.0145 [-0.0091, +0.0511] | +0.0183 [-0.0069, +0.0445] |

AP is the mean of three fixed seeds. Intervals use 500 paired bootstrap resamples of 1,024-pixel spatial blocks, with the same resamples across arms, checkpoints and seeds.

[Seed metrics and bootstrap samples](transformer_full_schedule.json)
