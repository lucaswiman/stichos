# Do outpainting attention heads contain spatially registered ink information?

The donor-ranked pretrained heads showed modest pooled ink discrimination on PHerc. 0841. Their paired advantage over donor-ranked random heads was uncertain, and a 16 px shift barely changed performance. On PHerc. 1447, the pretrained heads did not beat the random heads. This screen identified candidates for downstream causal testing, with little evidence that any is a transferable stroke detector.

## Frozen features and head selection

For each of three seeds, the screen read the attention projection's input, the concatenated `softmax(QKᵀ/√d)V` vectors before the output projection. Each isolated head contributes 32 features at each signed depth token, or 64 features per planar patch. A donor-only ridge readout predicts the 64 raster phases of the patch separately. Fit uses 18,480 fully marked 8×8 tokens from the 64×64 cores of the 496 adaptation crops. Requiring a complete token lets the fit share one feature covariance across phases. Partially marked tokens may contribute known pixels at evaluation.

The outpainting encoder saw unlabelled CT from both target objects. The random encoder came from the matching fixed-reader run. All six encoder digests match the recorded initial frozen encoders. The projection hook was also checked against explicit attention arithmetic. Every head and control used the same CT normalization and ridge strength. The layer control concatenates all six heads at the selected block. The all-layer control concatenates all 36. The raw CT control presents the corresponding 16×8×8 voxel block to an otherwise identical readout. These controls have different feature dimensions and share the same regularization setting.

We ranked heads by the mean of APs on the two held-out donor objects, giving each donor equal weight. The donor test uses 62 PHerc. 0009B and 59 PHerc. 0814 crops from regions disjoint from adaptation. Each random encoder gets the same 36-head search. The ranking was written before loading any target labels. The primary target comparison uses rank 1 in each seed. The other ranks are descriptive. Zero-based head IDs are local to each seed, including where a numerical ID recurs.

| Seed | Pretrained top three | Pretrained rank-1 donor AP, 0009B / 0814 | Random rank 1 | Random rank-1 donor AP, 0009B / 0814 |
|---|---|---:|---|---:|
| 0 | L1H0, L5H2, L1H4 | .569 / .374 | L3H4 | .581 / .432 |
| 1 | L3H5, L2H3, L5H0 | .553 / .357 | L4H1 | .495 / .436 |
| 2 | L3H5, L4H1, L4H3 | .529 / .434 | L5H1 | .597 / .387 |

## Held-out target comparisons

AP is pooled over marked pixels of registered 64×64 cores and then averaged over seeds. The label prevalence is .238 on PHerc. 0841 and .269 on PHerc. 1447. For the shifted control, compare the same labels against the prediction 16 px away in each cardinal direction, without wraparound, and average the four APs. The shift preserves 8×8 subtoken phase. Intervals are paired 97.5% spatial bootstrap intervals, applying a two-target correction to the primary comparison. Bootstrap sampling uses seven 1,024 px blocks on PHerc. 0841 and 17 on PHerc. 1447. The seeds are averaged within each resample. The intervals describe spatial variability on these targets and do not measure variability over new pretraining runs or new scrolls.

| Object | Pretrained rank 1 | Random rank 1 | Pretrained minus random | Pretrained minus shifted | Pretrained same layer, all heads | Random same layer, all heads | Pretrained all layers | Random all layers | Raw CT |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| PHerc. 0841 | .291 | .252 | +.039 [−.004, +.088] | +.0006 [−.0018, +.0039] | .286 | .254 | .262 | .229 | .230 |
| PHerc. 1447 | .298 | .304 | −.006 [−.052, +.031] | +.0026 [−.0004, +.0055] | .300 | .339 | .298 | .326 | .265 |

For PHerc. 0841, the AP gain over the local raw-CT ridge was +.061 [+.025, +.098]. Its alignment-sensitive component was much smaller. When computing AP independently in each mixed-label crop and subtracting that crop's prevalence, mean trained-head enrichment was +.0157 aligned and +.0190 shifted on PHerc. 0841 (38 mixed-label crops). On PHerc. 1447 the same measure was +.0335 aligned and +.0272 shifted (95 crops). Within-crop ranking leaves room for broad local variation and provides a secondary localization check. The top head is decodable and can carry coarse map information. Whether the fixed downstream reader uses it requires the separate intervention.

## Neighboring block readout

Compare the frozen residual streams after blocks 0, 2 and 5, with the encoder's final normalization for the last block. Fit the same dense, signed-depth, phase-specific ridge to either the current token or a 3×3 neighborhood. The neighborhood expands each input from 384 to 3,456 features. No label or checkpoint changes were made.

| Object | Block | Pretrained current / 3×3 AP | Random current / 3×3 AP | Pretrained 3×3 aligned minus shifted |
|---|---:|---:|---:|---:|
| PHerc. 0841 | 0 | .256 / .285 | .236 / .241 | +.0066 |
| PHerc. 0841 | 2 | .271 / .289 | .238 / .244 | +.0091 |
| PHerc. 0841 | 5 | .282 / .281 | .244 / .253 | +.0065 |
| PHerc. 1447 | 0 | .280 / .289 | .262 / .289 | +.0022 |
| PHerc. 1447 | 2 | .283 / .290 | .270 / .302 | +.0022 |
| PHerc. 1447 | 5 | .286 / .298 | .272 / .300 | +.0026 |

Neighboring tokens improve several pooled readouts but preserve the weak alignment signal. The PHerc. 0841 advantage survives the change in readout. PHerc. 1447 comparisons remain about even or favor the random features.

## Reproduce

```sh
.venv/bin/python -I code/foundation/ink_head_probe.py
.venv/bin/python -I code/foundation/ink_head_probe_report.py
.venv/bin/python -I code/foundation/ink_head_probe_neighbors.py
```

[Donor-only rankings](ranked_ids.json) · [Per-donor and target metrics](probe_results.json) · [Paired intervals and within-crop AP](target_intervals.json) · [Neighbor readout](neighbor_results.json).
