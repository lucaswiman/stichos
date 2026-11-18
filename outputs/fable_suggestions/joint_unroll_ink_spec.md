# Spec: joint unrolling and ink detection (geometry trained by a legibility loss)

Status: design. Pilot probes run while writing (marked "pilot"): a bucket listing, a 5-level depth sweep on one 0.9 mm patch, a backprop memory measurement, and projection profiles of the baseline map. The GPU was shared with seven other jobs, so no timings were taken. Builds on `outputs/scoring_eval/REPORT.md` up to T1.

## 0. Verdict

**Do not train the unrolling by back-propagating a letter or legibility loss through the ink model. Do use ink as evidence for a few discrete geometry decisions, through forward-only depth sweeps, and test today whether any scorer can see the geometry errors that matter.**

The physical picture:
- A papyrus sheet is roughly 0.1 to 0.3 mm thick (my recollection, not measured here), with ink as a thin layer on one face. Voxels are 2.4 µm.
- The ink model reads a slab of 62 layers (149 µm) around the traced surface in independent tiles of 256 px (0.6 mm), and collapses depth with a learned attention. A letter is about 1400 px tall, so the model detects ink texture, not letters.
- The slab's position therefore matters only once the slab no longer contains the inked face. The stack on disk lets the slab move by −23 to +24 layers, less than its own thickness.

Reasons, in order of weight:
1. **The errors that destroy text are discrete and large.** A sheet switch puts the surface on the neighbouring winding, which carries real text in the same hand. Legibility has no reason to prefer the right sheet; only continuity across the switch can. Untested; S1.1 tests it today.
2. **The one continuous freedom we can test is flat.** A shift of +12 layers (29 µm) changes the map (Pearson 0.916 with the unshifted one) but not its quality: label AP 0.8968 against 0.8976, agreement with the 3D-ink map 0.538 against 0.532, and neither D2, B1, B2 nor the blind judge prefers the unshifted map. Pilot, one ink-dense patch: maps at −23, −12, +12 and +24 correlate 0.93 to 0.95 with the unshifted one, and the −23 and +24 maps correlate 0.92 with each other although their slabs share only 15 of 62 layers. There is no gradient to train on and nothing to fix.
3. **The letter classifier does not read real ink maps** (AUROC 0.60 to 0.67, mirrored scored like upright). Its gradient points toward more stroke-like blobs; D2's points partly toward cleaner maps with more ink.
4. **Voxel gradients through a ResNet3D-152 are where adversarial examples come from.** Geometry only re-samples real CT, so it cannot paint, but it can select, per region, the depth or sheet whose ink looks most like text.

| Geometric freedom | Can an ink signal improve it? | How |
|---|---|---|
| Normal offset within ±55 µm; local tilt | No. Flat, and reading does not depend on it | Nothing to do |
| Normal offset beyond the model's tolerance (wrong face, drift into the gap) | Probably: ink evidence should vanish | Depth sweep per cell plus a smoothness prior. Stage 2 |
| Sheet switch | Only through continuity, not legibility | Discrete label per region; needs a seam scorer. S1.1, Stage 3 |
| Which face is recto; mirror | One bit per segment. Geometry already gives it (umbilicus direction, the recto-surface predictor). Ink depth asymmetry is an independent check. The letter net cannot, being mirror-blind | Readout of S1.2 and S1.3 |
| Smooth in-plane warp (several letter heights) | Cosmetic: straighter lines, no new text | Post hoc on the ink map; low priority |
| Fine in-plane warp (below a letter height) | Forbid it: this freedom assembles letters from blobs | Bandwidth limit |

A "single step" already exists in another form: the official data holds ink predicted directly in scroll coordinates (`representations/predictions/ink-3d/`), which removes the dependence on surface placement instead of optimising it. Its projection agrees with the canonical map only at r = 0.53 here (T1), so today it is a cheap ink field for geometry decisions, not a replacement.

## 1. Related work

- **`code/villa/spiral-fitting`, the challenge team's own code, on disk.** A differentiable unrolling model (a spiral plus a deformation) fitted by gradient descent on geometric losses. Ink enters only after the fit: `get_ink_metrics.py` scores the rendered strip by ink area, line-ness and column-ness. I found no ink term in `losses.py` or `config.py`. This is the nearest thing to the idea, coupled at the selection level, as `ink_model_scoring_spec.md` recommends.
- **Outside papyrology, from memory, not checked.** Text rectification trained only by a recognition loss works (RARE, ASTER), but with ground-truth transcripts and a jointly trained recogniser; we have neither. Autofocus in CT and SAR tunes geometry to an image-quality metric and can return sharp, wrong images. Recogniser-guided text super-resolution is known to invent characters.
- I know of no work that back-propagates an ink or legibility loss into scroll geometry. I did not search the web or the challenge Discord, so that absence is weakly supported.

## 2. Formulation, if it were built

**Geometry.** Base surface `X0(u,v)` from the tifxyz mesh, unit normal `n(u,v)`.
- `d(u,v)`: normal offset on a control grid of at least 512 px (1.2 mm). Tilt is its gradient, not a separate parameter.
- `k(u,v)`: integer winding label per region. Enumerated, never differentiated.
- `w(u,v)`: in-plane displacement on a grid of at least two letter heights. Off by default.
- One mirror bit per segment, enumerated.

**Sampling.** Tile voxel `(u,v,l)` reads CT at `X0(u+w) + (d + l)·n`, `l` = −31..30, by trilinear `grid_sample` from a CT slab on the GPU; on today's stack this is linear interpolation between adjacent layers. The ink model, D2 and the letter nets are frozen. Only `d` and `w` are trained; Stage 4 would replace them by a network.

**Loss.** `L = −a1·Leg − a2·Let − a3·Cont + b1·|∇²d|² + b2·Huber(d) + b3·Geo`
- `Leg`: mean D2 logit over 1 cm windows of the stitched map at 64 px per letter; rank normalisation with detached quantile thresholds.
- `Let`: flip-trained letter nets (`outputs/hs_v2/runs/F*`) on a fixed multi-scale window grid through `roi_align`, mean of the top 10 non-noise confidences. Weight 0 until the classifier passes the gate in `ink_model_scoring_spec.md` section 5.
- `Cont`: a seam scorer, which does not exist yet (S1.1). `Geo`: distance to the predicted recto surface, so that geometry decides and ink breaks ties.
- Every scorer is averaged over flips and quarter turns, so the loss cannot depend on handedness.

**Against hallucination** (requirements, not tuning knobs):
1. The bandwidth limits above; `|d|` at most half the winding pitch unless a whole region changes sheet.
2. A paired null: the identical optimisation on layout-shuffled input. Only real-minus-null gain counts.
3. An independent audit: optimise with D2 folds 0 to 2; accept on label AP, 3D-ink agreement, the 1.129 µm scan and the blind pair judge.
4. Mirror stability: optimising the mirrored input must return the mirrored field (kill below r = 0.5).
5. A fixed interpolation kernel. A fractional offset averages two noisy layers, which cleans the input, so an optimiser can prefer half-voxel offsets for that reason alone. Check D2 at `d` = 0.5 against 0.

**Compute on this machine.**
- Pilot, backprop to the input of one 62×256×256 tile: peak 5.2 GiB at batch 1 and 18.6 GiB at batch 4 (fp16 autocast), 8.2 GiB at batch 1 in fp32. About 4.5 GiB per tile: batch 8 is comfortable, batch 16 needs an idle machine.
- Speed not measured. Forward-only is 8.8 tiles/s; assume 2 to 3 for forward plus backward. One gradient step over 1 cm² (961 tiles) is then about 6 minutes, 100 steps about 10 hours. A forward sweep gives that patch's whole offset landscape at 1.8 minutes per level.
- Two routes keep the ink model out of the loop. (a) Cost volume: run it once per depth level and interpolate per cell; exact for an offset constant over a tile, since tiles are independent. (b) Sample the 3D ink field along the candidate surface; backprop then touches only `grid_sample` and a ResNet-18.

## 3. Stage 1: today, on data already on disk

**Conventions**
- `.venv/bin/python -I`. Code in `code/joint_unroll/`, outputs in `outputs/joint_unroll/S1/`. Smoke-test on a 512² patch; run inference in the background with a log. Check `nvidia-smi` first: with other jobs running the pilot was several times slower than 8.8 tiles/s. S1.1 needs no ink inference.
- After each experiment, append a table and its go/no-go line to `outputs/joint_unroll/S1/results.md` before starting the next.
- Coordinates are local to `data/crop_20230702185753_big/vol_y3584_x14336_12288.npy`. Window **W** = rows 6144:12288, cols 1024:7168 (20% label-supervised, 3D-ink valid on 92%). **W4** = rows 6144:10240, cols 1024:5120 (30% supervised). Offsets are multiples of 128, so tiles coincide with the existing full-crop maps; ignore a 128 px border in comparisons.
- Truth axes, reusing `code/scoring_eval/t1_truth.py`: label AP over supervised pixels (`data/T1_labels/`) and Pearson with the 3D-ink map on its valid area (`outputs/scoring_eval/T1/ink3d_L0.npy`). Pearson with the unshifted map is "sameness" only; T1 showed it is not a truth axis for depth.
- Unit of effect: the drop noise 20 causes in the same window (`outputs/scoring_eval/E3/pred_noise20.png`). On the full crop: label AP −0.0225, 3D-ink r −0.029, D2 −0.53 SD.
- Scorers: D2 as in `code/scoring_eval/e3_d2.py`; B1, B2 through `e3_score.full_sig`; letters through `msdet.Ens(FL, flip=True)` and `msdet.detect(...)["T10"]` as in `code/hs_v2/limegs_A1_flip.py`; frames from `e3_score.boxes()`.

### S1.1 Can any scorer see a sheet switch? (map space, about 10 min, little GPU)
1. `R` = the baseline map `outputs/pred_20230702185753_big_y3584_x14336_12288.png`. Pilot: text lines run along x, pitch about 2460 px.
2. Donors, same-size regions of the whole-segment official map (`data/official_pred_20230702185753/*.tif`; pilot: both have ink like `R`): `D_line` displaced (0, 6144) px, the same line heights with different text; `D_anti` displaced (6144, 4700) px, half a line pitch out of phase. `D_line` is the realistic case, since a neighbouring winding probably shows the same lines one turn further on (unverified).
3. Switch masks `K`: white noise, Gaussian-filtered at σ = 2000 px, thresholded at its 70th percentile; 5 seeds; hard seams.
4. Per seed and donor: `C = where(K, D, R)`, and the control `C0 = where(K, R shifted by (8, 8) px, R)`, which has the same seams and the same text.
5. Score `R`, `C`, `C0` on the 64 native frames (D2, B2, letter T10) and the 9 context frames (B1). Seam frames are those 20 to 80% switched.
6. Report per scorer and donor: wins of `C0` over `C` on seam frames (sign test) and the mean difference in SD of the `R` frames. Confirm donor-only frames score like recipient-only frames.

- **Go:** `C0` beats `C` in at least 75% of seam frames with `D_line`. Then add the recovery test: greedily flip whole connected regions of `K` to maximise the scorer, report the fraction of switched area repaired, and check that nothing flips on `C0`.
- **No-go** (expected for D2, B2, letters): 40 to 60%. Legibility cannot see sheet switches. The best next 30 minutes is then a ResNet-18 seam detector trained on these composites (seam against control windows, both donors, held-out seeds and frames) and re-tested the same way. That detector is `Cont`.
- A pass with `D_anti` only means the scorer reads line phase. Treat it as no-go.

### S1.2 Response to depth offset over the whole range, and the attention readout (13 min GPU)
1. Write `code/joint_unroll/infer_window.py` from `code/scoring_eval/infer_handicap.py` (checkpoint `data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt`): add `--y0 --x0 --size` (slice the memmap before moving it to the GPU), `.npy` output, and `--attn`, a forward hook on `net.decoder.depth_collapse.attn_conv` (output B×1×62×64×64; cast to float, softmax over dim 2) that saves the expected depth index and the peak weight, Hann-blended at quarter resolution.
2. Run shifts −23, −12, +24 on W with `--attn` (2209 tiles, 4.2 min each on a free GPU). Take shifts 0 and +12 from the existing full-crop maps; confirm with a 1024² re-run at shift 0 that the interior matches (r ≥ 0.995).
3. Table per level: label AP, 3D-ink r, sameness, ink fraction, D2 (16 windows of 190 px at stride 30 on the 281 px work map), B2, T10.
4. For 512 px cells with at least 5% baseline ink, fit the slope of expected depth index against shift.

- **Responsive** if any level loses at least half a noise-20 unit on label AP or 3D-ink r. Expected: not responsive. Then record that normal offset within ±55 µm is neither identifiable from ink nor relevant to reading, and skip offset recovery on this data: it cannot succeed, and maximising Pearson with the unshifted map would "recover" the offset only by recognising the same voxels.
- **Attention tracks physical depth** if the slope is −0.7 or below in at least 70% of cells (−1 is a fixed physical depth, 0 a fixed position in the window). Then save the ink depth map (stack layer = 23 + shift + expected index, median over levels), its mean offset from layer 54 and its spread. That map is ink-informed geometry with no optimisation at all.

### S1.3 Where in depth is the ink, and what does a slab across two sheets produce? (13 min GPU)
1. Recipient = W4. Donor = the stack at rows 7936:12032, cols 2560:6656: same sheet and depth indexing, different text. Their unmixed maps `R` and `D` are crops of the existing baseline.
2. For cut `t` in {12, 22, 27, 31, 35, 40, 50}, feed window layers [0, t) from the recipient and [t, 62) from the donor (the window is stack layers 23..84). 961 tiles, 1.8 min each.
3. Globally and per 512 px cell where both maps have at least 5% ink, fit `P_t ≈ a·R + b·D + c`. Mixing `m = a/(a+b)`; transition `t*` where `m` crosses 0.5; width from `m` = 0.1 to 0.9. Also D2, B2, T10 of each `P_t`.

- **Sharp:** width at most 16 layers (38 µm) in at least 70% of cells, and `t*` reproducible between fits on alternate 128 px sub-blocks of each cell (Spearman ≥ 0.5). Ink evidence is a thin layer the model can localise: go to Stage 2 as written. A cell-wise correlation of at least 0.5 between `23 + t*` and the attention depth map validates the cheap readout.
- **Broad:** width over 40 layers, or `m` linear in `t`. The model pools evidence through the thickness; ink can choose a sheet but cannot place a surface. Stage 2 keeps only its sheet-level tests.
- **Double exposure:** if D2 at `m` ≈ 0.5 (two texts superimposed) is within 0.5 SD of D2 on `R`, legibility cannot even see two pages at once. Drop `Leg` from the loss.
- Caveat: the glue plane is artificial; real neighbouring windings are separated by a gap.

### S1.4 How much legibility can depth selection manufacture? (minutes; lower priority)
- From the five maps on W, choose one level per 512 px cell (144 cells, 64 px feathered borders) to maximise mean D2 (folds 0 to 2) over the 16 windows, by three passes of coordinate ascent. Null: the same after one random permutation of the cells, applied to all five maps. Report the change in D2 (optimised and held-out folds), B2, T10, label AP, 3D-ink r and ink fraction, for real and null.
- If S1.2 found the levels equally true, any D2 gain here is manufactured by selection. In SD (1 SD was about 4.0 logits on the full crop), it is the floor every later stage must beat. If label AP also rises by half a noise-20 unit, rerun on the full crop: the flatness finding would be in doubt.

### S1.5 Is the backprop gradient meaningful? (5 min GPU; lower priority)
- On 64 random tiles with at least 20% ink, take the mean sigmoid output as objective. Analytic derivative with respect to depth offset at 0: back-propagate to the input and contract with (layers 24..85 minus layers 23..84)/200, after the 0 to 200 clip. Compare with central finite differences from exact integer shifts of ±1 and ±4 layers, and record forward-plus-backward tiles/s at batch 4.
- **Pass:** sign agreement with the ±4 difference at least 75% and correlation at least 0.5. **Fail:** the voxel gradient is mostly noise sensitivity; use sweeps for any offset-like freedom.

### What Stage 1 decides
| Outcome | Next |
|---|---|
| S1.1 fails for every scorer and for the seam detector, and S1.3 is broad | Stop the joint line. Keep ink as post-hoc QA of unrolling, as `get_ink_metrics.py` does |
| S1.3 sharp | Stage 2a, 2b: ink as a data term for surface placement |
| S1.1 passes, or the seam detector does | Stage 3, synthetic switches first |
| S1.4 floor at least 0.5 SD | Later legibility gains need real-minus-null and two independent axes |
| S1.5 fails | No backprop through the ink model; cost volumes or the 3D ink field only |

## 4. Later stages

**Data to fetch for Stage 2**, under `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/` (paths verified by listing):
- Mesh: `segments/20230702185753/mesh/20230702185753-on-20260411134726-2.4um.tifxyz/{x,y,z}.tif` and `meta.json`. 55 MB; one node per 20 flattened px.
- 3D ink field, fetch first: `representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr`. Scroll grid, six levels, blosc 256³ chunks; check which levels are populated (the segment render is labelled L2, 9.6 µm). A slab of ±3 mm around 1 cm² at that level is under 1 GB.
- Raw CT: `volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0/` (75784 × 32693 × 32693 uint8, raw 128³ chunks at `0/z/y/x`). Only chunks within 1 mm of a 4096² patch of the mesh, about 20 to 25 GB; adapt `code/fetch_crop.py`.
- Geometry prior: `representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr` and `representations/umbilicus/20260411134726-umbilicus-20260524235033.json`.
- Second scan for the audit: `data/T1_pred1um/pred1um.tif` is on disk and has data only from 2.4 µm row 19760 or so. Put the patch there.

**Stage 2: real re-sampling through the mesh.** Half a day of code (tifxyz sampler, normals, `grid_sample` from a slab), 1 to 2 GPU hours.
- 2a. Extended sweep, forward only. First on the 3D ink field over ±1 mm (seconds). Then the canonical model on re-sampled CT, offsets −300 to +300 layers in steps of 12 on a 2048² patch (22 min). Readouts: plateau width, where ink evidence falls off, distance to the next winding's peak, and inward-outward asymmetry (the recto and mirror bit). Go: evidence falls by at least half between sheets and the two ink sources agree on the peaks.
- 2b. Recovery with real cliffs. Inject a smooth offset field of ±200 µm into the mesh; recover it by (i) coarse-to-fine cost-volume argmax with a smoothness prior and (ii) gradient descent through the 3D ink field with `Leg`. Report residual error against the plateau half-width, and the same on a block-shuffled ink field.
- 2c. Real improvement. Optimise `d` from 0 with `|d|` ≤ 150 µm; audit on label AP, the 1.129 µm map and 32 blind pairs; accept only if two independent axes improve. Expect no change: this segment was hand-traced to Grand Prize standard, so a positive result needs a worse, auto-traced segment (I did not look for one).

**Stage 3: sheet switches and recto on real data.** One to two days.
- Candidates per region: the surfaces at winding index −1, 0, +1, from 2a's peaks or `representations/spiral/20260411134726-spiral-dataset-20261019084150/`. Data term: ink evidence plus `Geo`. Pairwise term: the seam scorer. Solve by graph cut or dynamic programming.
- Test on switches injected into the real mesh, then on a documented real switch (ask the user or the community for one).

**Stage 4: a trained surface model.** Days to weeks, and only after 2c or 3 shows an audited gain.
- A small 3D U-Net reading a CT slab and the 3D ink field at 9.6 µm, predicting `d` and sheet logits, trained across segments with the Stage 3 objective and validated on held-out segments and the other scan. Amortisation buys speed, not accuracy, so compare against the Stage 3 optimiser. The natural home is an ink term in `villa/spiral-fitting/losses.py`, which already owns the differentiable unrolling.

## 5. Risks and kill criteria

| Risk | Kill or guard |
|---|---|
| Selection and collage: the surface picks whichever depth or sheet looks most like text | Kill if the null gains half as much as the real data. No ink voxel may be claimed by two surfaces. Never optimise a freedom whose forward sweep is flat |
| Scores reward cleanliness | Covariate trip-wires from the scoring spec (ink fraction, stroke width, component count); the interpolation check in section 2 |
| Score rises, truth does not | At any stage: the selector gains and no independent axis moves. Stop |
| No headroom on a hand-traced segment | "No gain" here is not failure of the method; do not go past 2c without a worse segment |
| Thin truth axes: labels cover 17% of the crop and may be model-assisted; the 3D-ink map is weak (r about 0.5) | Require two axes; add the second scan in Stage 2 |
