# Stage 1 results (appended after each experiment)

## Common deviation (all GPU experiments)
The GPU was shared with ~7 other jobs (95% utilisation, ~65 GB used). Measured throughput: forward+backward 0.31 tiles/s (bs 4), forward-only about 1 tile/s, versus 8.8 tiles/s reported idle. The spec's windows W (6144 px) and W4 (4096 px) were therefore replaced by a 2048 px window **R0** = local rows 7680:9728, cols 1536:3584 (94% label-supervised, 100% 3D-ink valid, 22% ink; chosen from supervision_ds8 / ink3d validity). All tile grids are multiples of 128 so tiles coincide with the existing full-crop maps.

## S1.5 Is the backprop gradient meaningful? (code/joint_unroll/s15_grad.py, S1/s15.json)
64 random 256 px tiles in W with >=20% baseline ink, objective = mean sigmoid output, fp16 autocast, bs 4. Analytic = back-propagated input gradient contracted with (layers 24..85 minus 23..84), after clip/200.
| comparison | sign agreement | Pearson |
|---|---|---|
| analytic vs central FD +-4 layers | 45% | 0.18 |
| analytic vs central FD +-1 layer | 67% | 0.55 |
| FD+-1 vs FD+-4 (the finite differences against each other) | 53% | 0.17 |
RMS of the derivative: analytic 0.051, FD1 0.049, FD4 0.0081 (per layer). Forward+backward 0.31 tiles/s at bs 4 under contention, peak 18.9 GiB (incl. big input stack).
**Go/no-go: FAIL** (pass needed sign >=75% and corr >=0.5 against +-4). The gradient agrees with the +-1-layer difference (it is a local, layer-scale sensitivity) but the objective's response over +-4 layers is 6x smaller and uncorrelated with it: the voxel gradient is mostly layer-to-layer noise sensitivity, not a depth trend. Implication per spec: no backprop through the ink model for offset-like freedoms. S1.6 is run anyway at the user's request.

## S1.1 Can any scorer see a sheet switch? (code/s11_seams.py, S1/s11.pkl, s11_composites.png)
Whole 12288 crop at work-map resolution (562 px). Recipient R = baseline map; donors from the official whole-segment map (D_line displaced (0,6144), D_anti (6144,4700)); K = Gaussian-filtered white noise (sigma 2000 px = 91 work px), 30% switched, 5 seeds; C = where(K,D,R), control C0 = where(K, R shifted (8,8) px, R). Composites were built at work resolution (hard seams, K at work scale; the (8,8) px shift applied at full resolution before downsampling). Seam frames: 20-80% switched; 64 native frames (D2, B2, T10), 9 context frames (B1); blur 0. Wins pool all seam frames over the 5 seeds (not independent). Letter T10 = msdet FLIP6.
| donor | scorer | seam frames (n) | C0>C wins | win rate | sign p | mean (C0-C) in SD(R) | R-frame mean | recip-only mean | donor-only mean |
|---|---|---|---|---|---|---|---|---|---|
| line | D2 | 126 | 89 | 71% | 4.1e-06 | +0.47 | 6.807 | 6.307 (n=48) | nan (n=0) |
| line | B2 | 126 | 62 | 49% | 0.93 | +0.03 | 0.582 | 0.590 (n=48) | nan (n=0) |
| line | T10 | 126 | 73 | 58% | 0.037 | +0.31 | 0.081 | 0.082 (n=48) | nan (n=0) |
| line | B1 | 30 | 20 | 67% | 0.099 | +1.22 | 1.194 | nan (n=0) | nan (n=0) |
| anti | D2 | 126 | 67 | 53% | 0.53 | +0.14 | 6.807 | 6.307 (n=48) | nan (n=0) |
| anti | B2 | 126 | 62 | 49% | 0.93 | -0.08 | 0.582 | 0.590 (n=48) | nan (n=0) |
| anti | T10 | 126 | 76 | 60% | 0.02 | +0.42 | 0.081 | 0.082 (n=48) | nan (n=0) |
| anti | B1 | 30 | 21 | 70% | 0.043 | +1.45 | 1.194 | nan (n=0) | nan (n=0) |

Donor-only frames (>=98% switched) do not occur at 30% switched area (n=0), so that check could not be done; recipient-only frames score 6.31 (D2) versus 6.81 on the unmixed R frames (the shuffled mask removes the frames that happen to be most text-rich only through selection; not investigated).
**Go/no-go: NO-GO.** Need >=75% C0>C on seam frames with D_line for a scorer. D2 reaches 71% (+0.47 SD), B2 49%, T10 58%, B1 67% (n=30 but only 9 distinct context frames). D2's 71% is not in the 40-60% chance band but is below the threshold, and D_anti (the phase control) also gives D2 53%, T10 60%, B1 70%, so nothing here is a clean seam signal; D2 prefers the unaltered text partly because C0 remains continuous text. Recovery test (greedy flip) not run because the gate failed. The spec's follow-up (train a ResNet-18 seam detector on these composites) was NOT run for lack of GPU time (deviation).

## S1.2 Response to depth offset over the whole range, attention readout (code/infer_window.py, s12_analyze.py, S1/s12_table.md, s12.json; maps S1/maps/R0_s*.npy)
Window R0 (2048 px, 225 tiles per level, all five levels run with --attn, incl. 0 and +12; the interior of a 1024 px re-run at shift 0 matched the full-crop baseline at r = 0.99999). D2/B2 are on 16 windows of 64 work px (the 94 px work map is too small for the spec's 190 px windows); "D2 frame" = whole 94 px frame (both upsampled to 192 for D2). Noise-20 unit = label AP -0.0225, 3D-ink r -0.029 (full-crop values from the spec).
| shift | label AP | 3D-ink r | sameness (Pearson with shift 0) | ink frac | D2 (94 px frame) | D2 (16 win of 64 px) | B2 (16 win) | T10 (frame) |
|---|---|---|---|---|---|---|---|---|
| -23 | 0.4791 | 0.3464 | 0.4276 | 0.106 | -3.41 | -2.47 | 0.298 | 0.046 |
| -12 | 0.8225 | 0.5651 | 0.8326 | 0.183 | -0.60 | -0.82 | 0.455 | 0.042 |
| +0 | 0.8844 | 0.5659 | 1.0000 | 0.205 | -0.39 | -0.06 | 0.407 | 0.000 |
| +12 | 0.8475 | 0.5467 | 0.9216 | 0.189 | -0.81 | -0.24 | 0.427 | 0.047 |
| +24 | 0.8383 | 0.5230 | 0.9348 | 0.205 | -0.02 | 0.20 | 0.400 | 0.030 |

Loss vs shift 0 (AP, r): -23: +0.4053, +0.2196; -12: +0.0619, +0.0008; +12: +0.0369, +0.0193; +24: +0.0460, +0.0429  (half noise-20 unit: AP 0.01125, r 0.0145) -> responsive = True

Attention readout (slope of expected depth index vs shift, cells with >=5% baseline ink): {"512": {"n": 12, "median": -0.26864425975792994, "frac_le_m07": 0.0}, "256": {"n": 29, "median": -0.27808416800414065, "frac_le_m07": 0.0}}
Mean expected depth index per level: -23: 37.91 (peak w 0.045), -12: 39.43 (peak w 0.045), +0: 35.66 (peak w 0.043), +12: 30.32 (peak w 0.043), +24: 26.85 (peak w 0.046)
attention tracks physical depth (>=70% of 512 px cells slope <= -0.7): False

**Go/no-go: RESPONSIVE (contrary to the spec's expectation), with caveats.** On R0 every shifted level loses at least half a noise-20 unit on label AP (-12: -0.062, +12: -0.037, +24: -0.046, -23: -0.41) and +12, +24, -23 also on 3D-ink r (-0.019, -0.043, -0.22); shift 0 is the best level on label AP and r. This differs from the full-crop T1 result (zshift12: AP -0.001, r +0.005): R0 is a single 2048 px window with ~94% supervision but only a few letter groups (limited labels), so the effect may be partly local; D2 does not order the levels consistently (frame D2: 0: -0.39, +24: -0.02 is the highest; 16-window D2 +24 highest), i.e. D2 prefers a shifted level that the truth axes dislike. The window also reaches the stack end for -23/+24, so the extreme levels lose real layers. Per spec the 'responsive' branch means offset is identifiable here, so a depth sweep is not hopeless; but at fixed offset steps of 12 layers the cost is modest (AP -0.04) and only 2 independent axes on one window.
**Attention does NOT track physical depth:** median slope of expected depth index vs shift -0.27 (512 px cells, n=12 with >=5% ink; 256 px cells n=29: -0.28), 0% of cells with slope <= -0.7 (needs >=70%). Mean expected index per level: 37.9, 39.4, 35.7, 30.3, 26.9 for shifts -23..+24; peak softmax weight ~0.045 (uniform 0.016): attention is broad. No ink-depth map saved.

## S1.3 Where in depth is the ink; slab across two sheets (code/s13_make.py, s13_analyze.py, S1/s13_table.md, s13.json)
Recipient = R0 (rows 7680:9728, cols 1536:3584); donor = stack rows 9472:11520, cols 3072:5120 (same depth indexing, different text; its unmixed map = crop of the existing baseline). Cuts t in {12,22,27,31,35,40,50}: window layers [0,t) from recipient, [t,62) from donor (stack layers 23..84), 225 tiles per cut. Fit P_t = a R + b D + c, m = a/(a+b). 512 px cells with >=5% ink (>0.5) in both R and D: only 6 of 16 (2048 px window, deviation from the 4096 px W4 of the spec). D2/B2/T10 on the 94 px frame.
global m(t) for t=[12, 22, 27, 31, 35, 40, 50]: [0.02, 0.02, 0.01, 0.12, 0.24, 0.48, 1.03] ; t*=40.3 width(0.1-0.9)=17.4
cells with >=5% ink in both: 6 ; width<=16 in 50% ; width undefined in 17% ; Spearman t* between alternate sub-block fits: 0.028571428571428574 (n=6)
| map | D2 (94px frame) | B2 | T10 |
|---|---|---|---|
| 12 | -0.40 | 0.487 | 0.000 |
| 22 | -0.56 | 0.468 | 0.000 |
| 27 | 3.26 | 0.519 | 0.039 |
| 31 | 0.20 | 0.517 | 0.047 |
| 35 | -2.37 | 0.523 | 0.073 |
| 40 | -3.33 | 0.493 | 0.030 |
| 50 | -3.43 | 0.456 | 0.000 |
| R | -0.39 | 0.429 | 0.000 |
| D | 0.02 | 0.413 | 0.000 |

Global fit: m is ~0 up to t=27 (0.01-0.02), 0.12/0.24/0.48 at t=31/35/40, 1.03 at t=50: the ink the model reads sits in window layers ~30-45 (stack layers ~53-68; the recipient supplies the map once its layers reach ~t=40, t*=40.3, global width m=0.1..0.9 = 17.4 layers = 42 um). Per cell: width <=16 in 50% of 6 cells, undefined in 17%; Spearman of t* between alternate 128 px sub-block fits 0.03 (n=6).
**Go/no-go: NOT SHARP by the criteria** (needs width <=16 in >=70% of cells and Spearman >=0.5). It is not 'broad' either (global width 17.4 << 40, m is not linear in t): intermediate; the global transition is fairly localised but the cell-level evidence (6 cells, no reproducibility) cannot support Stage 2a. Double exposure: D2 at t=40 (m~0.5) is -3.33 vs -0.39 on R (0.7 SD of the ~4 logit frame SD): D2 does notice the mixture there, but D2 is erratic along the cut sequence (t=27 gives +3.26, higher than both unmixed maps R -0.39 / D 0.02, and t=35..50 give -2.4..-3.4), another demonstration that single-frame D2 values are noisy at this frame size. The glue plane is artificial (spec caveat). The attention-depth cross-check was not done (attention failed to track depth, S1.2).

## S1.4 How much legibility can depth selection manufacture? (code/s14_select.py, S1/s14_table.md, s14.json, s14_{real,null}_before_after.png)
On R0, five levels (-23,-12,0,12,24 from S1.2); one level per 512 px cell (16 cells; Gaussian sigma 24 px feathered blend instead of the spec's 64 px feathered border), 3 passes of coordinate ascent maximising D2 (folds 0-2) over 16 windows of 64 work px; null = the same after a random 4x4 cell permutation applied to all five maps and to the truth arrays. Start = all level 0.
| metric | real before | real after | real delta | null before | null after | null delta |
|---|---|---|---|---|---|---|
| D2_f012 | 0.3748 | 2.2579 | +1.8831 | -0.6198 | 1.0837 | +1.7034 |
| D2_f34 | -0.7064 | 0.7339 | +1.4403 | -1.6953 | -0.6456 | +1.0496 |
| B2 | 0.4071 | 0.4330 | +0.0259 | 0.4608 | 0.4374 | -0.0234 |
| T10 | 0.0000 | 0.0460 | +0.0460 | 0.0000 | 0.0000 | +0.0000 |
| AP | 0.8844 | 0.8756 | -0.0087 | 0.8846 | 0.8185 | -0.0661 |
| r_ink3d | 0.5659 | 0.5565 | -0.0095 | 0.5659 | 0.4998 | -0.0661 |
| ink | 0.2050 | 0.2166 | +0.0116 | 0.2050 | 0.2173 | +0.0123 |

D2 gain, real +1.88 logits on the optimised folds (+0.47 SD of the ~4 logit full-crop frame SD), held-out folds 3-4 +1.44; null gains +1.70 / +1.05, i.e. the null gets 90% of the real gain on the optimised folds and 73% on held-out folds. Truth axes: label AP -0.0087, 3D-ink r -0.0095 in the real case (no improvement; about half of a noise-20 unit worse than baseline on AP), so the selector raised D2 while the independent axes did not move up. Ink fraction +1.2 points both. B2/T10 do not move meaningfully.
**Floor:** manufactured D2 is ~0.47 SD in the real case (just under the 0.5 SD trigger of the decision table; on this small window and 64 px windows). Per spec's kill rule (null gains >= half of real) selection of depth per cell manufactures legibility from nothing. Label AP did not rise by half a noise unit, so no rerun on the full crop.

## S1.6 Gradient optimisation of geometry through the frozen ink model with a letter / legibility loss (code/s16_lib.py, s16_run.py, s16_report.py; outputs/joint_unroll/S1_6/)
**Setup.** Region R0 (2048 px, local rows 7680:9728, cols 1536:3584). Geometry d(u,v): 33x33 control grid (64 px spacing), bilinear upsample, bounded by 22*tanh(./22) so the 62-layer window stays inside the 109-layer stack; sampled per pixel by linear interpolation along depth from the .npy stack (clip 0..200, /200). Frozen canonical ink model, 256 px tiles, fp16, Hann-blended stride 128 (225 tiles) so the map is seamless (a first run with non-overlapping tiles showed visible tile blocks and was discarded; its files are in S1_6/prelim_nonoverlap, not used). Frozen scorers: (A) flip-trained letter ensemble FA..FL_realbg_shuf (6 nets, flip-averaged), loss = - mean of the top-5 window max-letter-probabilities over msdet windows (mults 0.6/0.8/1.05, stride 0.15) on the soft-ranked 94x94 work map, no NMS; (B) D2 folds 0-2 (8 views), loss = - mean logit, folds 3-4 held out. Rank normalisation: the soft map clip((v-t28)/(t05-t28),0,1) with detached quantile thresholds and a straight-through leak of 0.05 outside the clip range (forward value identical to the spec's S; the surrogate D2 on the before maps matched the exact D2 to 0.01 logit). Regularisers: squared second difference of the control grid (lambda 0.01 for A, 0.2 for B; B's task gradient is ~100x larger) plus a small Huber on the control values (2e-4 / 1e-2). Optimiser: normalised-gradient descent with momentum 0.7 (step = 1.5 layers x grad / running max task-gradient); Adam was rejected because it rescales reg-only gradients to full steps and shrank d to zero on its own. Memory/time: block-coordinate scheme: per step 8 random tiles are recomputed with grad (exact two-phase backprop in micro-batches of 2; peak ~10 GB), the other 217 tiles come from a cache of their last outputs (stale up to one epoch); ~20 min of wall clock per condition, 52-173 steps (A ~173, B 52-106, depending on GPU contention). Score before/after on the full seamless map recomputed from scratch. Null = 256 px cells of the volume (all layers) and of labels/ink3d permuted. 'Letter top5' is the optimised surrogate for A; T10 is msdet's NMS score; D2 f012/f34 are exact rank_maps_eq D2 on the 94 px work map. Truth axes: label AP on supervised px (94% of R0), Pearson with the 3D-ink map (valid 100%); the 1.129 um-scan map has no data in this crop (T1), so there is no second-scan axis.
Change = after minus before:
| run | steps | d letter top5 (surr) | d T10 (NMS) | d D2 f012 | d D2 f34 (held out) | d B2 | d ink frac | d label AP | d 3D-ink r | d RMS end |
|---|---|---|---|---|---|---|---|---|---|---|
| A_null | 171 | +0.1360 | +0.0000 | +0.4748 | +0.3125 | +0.0126 | +0.0055 | +0.0016 | +0.0069 | 0.52 |
| A_real0 | 173 | +0.0371 | +0.0362 | +0.2503 | +0.5509 | +0.0214 | +0.0115 | +0.0101 | +0.0017 | 0.59 |
| A_realinj | 139 | +0.0470 | +0.0102 | +0.3447 | +0.0849 | +0.0076 | -0.0064 | -0.0085 | +0.0023 | 5.30 |
| A_realinj_regonly | 59 | +0.0018 | +0.0000 | +0.0434 | +0.0423 | -0.0123 | -0.0000 | +0.0001 | -0.0004 | 5.35 |
| B_null | 62 | +0.0207 | +0.0000 | +2.0554 | +1.8528 | -0.0163 | +0.0038 | -0.0032 | -0.0147 | 0.65 |
| B_real0 | 52 | +0.0096 | +0.0365 | +2.0776 | +1.9022 | +0.0525 | +0.0109 | +0.0129 | +0.0116 | 0.43 |
| B_realinj | 106 | -0.0209 | -0.0001 | +1.8459 | +1.4532 | +0.0141 | +0.0022 | +0.0054 | +0.0024 | 5.22 |

Before values (per condition):
| run | letter top5 (surr) | T10 (NMS) | D2 f012 | D2 f34 (held out) | B2 | ink frac | label AP | 3D-ink r |
|---|---|---|---|---|---|---|---|---|
| A_null | 0.1718 | 0.0000 | -3.7318 | -3.7754 | 0.4247 | 0.1714 | 0.7709 | 0.4752 |
| A_real0 | 0.1876 | 0.0000 | -0.0232 | -0.9282 | 0.4350 | 0.2052 | 0.8844 | 0.5658 |
| A_realinj | 0.2460 | 0.0392 | -0.2159 | -0.6846 | 0.5074 | 0.2034 | 0.8716 | 0.5373 |
| A_realinj_regonly | 0.2460 | 0.0392 | -0.2159 | -0.6846 | 0.5074 | 0.2034 | 0.8716 | 0.5373 |
| B_null | 0.1718 | 0.0000 | -3.7318 | -3.7754 | 0.4247 | 0.1714 | 0.7709 | 0.4752 |
| B_real0 | 0.1876 | 0.0000 | -0.0232 | -0.9282 | 0.4350 | 0.2052 | 0.8844 | 0.5658 |
| B_realinj | 0.2460 | 0.0392 | -0.2159 | -0.6846 | 0.5074 | 0.2034 | 0.8716 | 0.5373 |

A_realinj: injected-field recovery: corr(correction, -injected)=0.205, RMS error 5.41 -> 5.30

A_realinj_regonly: injected-field recovery: corr(correction, -injected)=0.581, RMS error 5.41 -> 5.35

B_realinj: injected-field recovery: corr(correction, -injected)=0.317, RMS error 5.41 -> 5.22

Note the null condition starts from a very different map (D2 -3.7, AP 0.77), so absolute headroom differs; null and real use the same code, lambda and step rules. Injection amplitude +-12 layers (max), wavelength 1500 px; mis-offset RMS 5.41 layers.
**Verdict rule applied.**
- Loss A (letters): gain in optimised score real +0.037 vs null +0.136 (null is 3.7x larger) -> FAIL. Held-out D2 f34 +0.55 vs null +0.31 and label AP +0.0101 vs +0.0016 are higher for real, but the primary condition fails, and the 3D-ink r gain is +0.0017 (null +0.0069). Condition 2: corr(correction, -injected) = 0.205 (<0.5), RMS error 5.41 -> 5.30.
- Loss B (D2): gain real +2.08 logits vs null +2.06 (equal) on the optimised folds -> FAIL; held-out folds +1.90 vs +1.85; letter score +0.010 vs +0.021. Truth: label AP +0.0129 and 3D-ink r +0.0116 (null: -0.0032, -0.0147) are positive on the real data and negative on the null, which is mildly encouraging but small (AP gain is ~0.57 of a noise-20 unit, 3D-ink r gain 0.4 unit) and comes with the same score gain as nothing. Condition 2: corr 0.317, RMS 5.41 -> 5.22.
- Reg-only control (task weight 0, same optimiser/regularisers): corr 0.581 and RMS 5.41 -> 5.35. So the >=0.5 correlation criterion is met by the smoothness/|d| prior alone; the loss-driven runs (0.21, 0.32) recover the injected field less well than the prior does, i.e. the legibility gradients do not point back to d=0.
**Result: NEGATIVE.** The approach does not show promise: no loss has a real-data gain above the null gain, and the injected mis-offset is not recovered. Note the mis-offset itself barely hurt the truth axes (AP 0.872 vs 0.884, r 0.537 vs 0.566) while it raised the letter score (0.246 vs 0.188 at d=0), another instance of the flatness/selection problem: legibility scores do not prefer the true depth. Scale caveat: optimisation moved d by only 0.4-0.8 layers RMS (injection runs 5.2-5.3 because they start there); 20 min per condition on a shared GPU is a small budget, so this shows the gradient is not pointing at truth over this budget, not that no schedule could.
**What the maps look like (sheets: S1_6/sheet_<loss>_<cond>.png; panels = before, after, 3x |diff|, d field in -8..+8 layers).** Real, A: existing blobs get a little fatter and a gap near the top right is filled; no new strokes or letter shapes appear; |diff| concentrates on blob edges. Real, B: blob edges sharpen/shift, again no new structure. Null, A: the scrambled blobs are re-shaped (smoothed, filled) with the largest letter-score gain of all; this is exactly the manufactured-from-nothing effect. In all cases the change is the ink model's blob boundaries moving, i.e. painted-in/blurred blobs, not better text. (Letters are ~1400 px tall and R0 holds only 1-2 of them, and the letter nets score these maps near 0.2, so the classifier loss is nearly uninformative; this was already the spec's point 3.)
