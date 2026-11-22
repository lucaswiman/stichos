# Can rotating and translating a CT slab point toward ink?

On PHerc. Paris 4, the shape of the transformer's response as a slab moved contained a modest signal about ink on the mapped sheet. A reconstruction chosen on separate calibration regions reached **0.588 within-window AUROC** across 115 held-out windows in 59 regions (95% region-bootstrap interval 0.539–0.636). Raw CT features alone reached 0.556. The clearest failure came when we asked for a direction to move. On the final 24 regions, a bearing calculated from the transformer returns reached a mark in **42.4%** of short walks. Random walks reached one in **34.0%**, and the same procedure with scrambled slab positions reached one in **44.7%**. [Pooled ranking results](pooled_map_auc.json) · [Directional results](bearings.json)

![A representative final-test scan, its ink score and bearing maps, and the three spatial tests](radar.png)

The example has the median reconstruction AUROC in the final test. The three traces at lower left are actual readings from its central scan position. The arrows use the measured responses and surface geometry. We added the ink background afterward for comparison. Error bars summarize variation across regions.

## Moving the slab

We sampled the native Cartesian CT at 2.4 µm voxel pitch. Each reading used a 192 × 192 µm field with three planes at −19.2, 0 and +19.2 µm. From five positions on the tangent plane, we held each of 13 orientations fixed and moved the slab through 17 positions along its own normal, from −153.6 to +153.6 µm. That supplied 1,105 readings per window. There was one tangent view and 12 stratified random orientations with different tilts, bearings and rolls in each window. A separate direct comparison sampled seven orientations at each mapped site. Both pretrained transformers and their donor-trained ink readouts were frozen. [Scan implementation](../../../code/foundation/plane_radar_scan.py) · [Checkpoint history](../plane_scale/report.md)

Each reconstruction covered 13 × 13 surface sites, about 230 µm across at 19.2 µm nominal spacing. We selected windows containing both marked ink and reviewed bare papyrus without looking at model scores. The calibration set contained 64 windows from 24 regions. The test sets contained 25, 45 and 45 windows in 11, 24 and 24 other regions. The nearest test center to a calibration center in each set was 963, 888 and 1,303 µm respectively. All 179 windows had full CT coverage. The tests contained 19,421 reviewed grid sites. Ranking first compares sites **within the same window**, then averages by region, so correctly identifying an ink-rich neighborhood alone earns no ranking credit. The proportion of marked sites in these deliberately mixed test windows was 42–46% when averaged by region. This sampling does not estimate the prevalence of ink across the scroll.

## Reconstructing the ink map

We tested whether a reading could be distributed back over the sheet sites intersected by the slab. Simple backprojection and a regularized inverse gave near-chance results with real transformer readings. For a positive control we generated readings by integrating the published marks through the assumed slab footprint. The same inverse recovered that synthetic pattern at AUROC 1.000 in each set. This checks the reconstruction arithmetic under its assumed response law. The real transformer's response behaves differently.

The better approach learned the shape of the score change on either side of a candidate surface point. A ridge readout sampled each sweep around the candidate's expected crossing, weighting views by footprint and pooling several tilt bands. We fit the readouts on the 24 calibration regions and selected regularization with six region-grouped folds. The selected combination used raw CT, direct views and medium-transformer sweep features. All choices for that map stayed fixed across the three tests.

| Within-window AUROC | First 11 regions | Second 24 | Final 24 |
|---|---:|---:|---:|
| Single direct medium-transformer reading | 0.426 | 0.469 | 0.528 |
| Simple backprojection of medium readings | 0.439 | 0.503 | 0.525 |
| Regularized inverse of medium readings | 0.504 | 0.500 | 0.490 |
| Learned medium-transformer sweep profile | 0.647 | 0.567 | 0.574 |
| Learned large-transformer sweep profile | 0.608 | 0.589 | 0.570 |
| Raw CT sweep statistics | 0.603 | 0.542 | 0.548 |
| Selected CT and transformer reconstruction | **0.675** | **0.556** | **0.580** |

Correct distance tags improved the transformer-only maps by about 0.060 AUROC across all 59 regions for each checkpoint compared with circularly shifting the returns independently along each sweep. Both paired 95% intervals extend from just below zero to about +0.12. The selected reconstruction gained 0.032 over raw CT alone (−0.022 to +0.084). These controls support keeping the profiles as a candidate feature. The transformer's incremental value over CT is still uncertain. [First test](localization.json) · [Second test](confirmation_localization.json) · [Final test](bearing_localization.json)

## Following the change in score

We first moved to the neighboring site with the steepest increase in the reconstructed ink score per unit physical distance. We then tested a second method that preserves the direction of each individual reading. It measures a finite difference along each slab normal and the contrast between scanner positions, projects these vectors onto the local sheet, and learns their weights against the direction to the nearest marked site. The same weights apply to both tangent components. We set the regularization and used both frozen transformers before examining the last 24 regions. The scrambled control was trained and evaluated with the same circular-shift procedure. A CT-only bearing and a rule that moves toward the window center provide additional controls. [Bearing estimator](../../../code/foundation/plane_radar_bearing.py)

Each walk started on reviewed bare papyrus within roughly 60 µm of ink, with a fully reviewed surrounding neighborhood. It could take three steps to any of eight neighbors. We counted success if the path touched a marked site at any step. The random baseline is the exact expected hit rate from the same starting sites. Labels determine eligibility and success. The movement rules use only scan responses and geometry.

| Reached ink within three steps | First 11 regions | Second 24 | Final 24 |
|---|---:|---:|---:|
| Eligible starting sites | 344 | 754 | 695 |
| Random walk | 29.3% | 31.7% | 34.0% |
| Uphill on selected ink map | 46.2% | 34.1% | 35.7% |
| Signed bearing from transformer readings | 31.9% | 36.4% | 42.4% |
| Signed bearing with scrambled slab positions | 41.9% | 38.3% | 44.7% |
| Signed bearing from raw CT | 44.8% | 42.4% | 28.7% |
| Move toward window center | 24.5% | 40.4% | 37.7% |

In the final test the transformer's first step brought the search 2.1 µm closer to ink than a random first step on average (−1.4 to +5.5 µm). The three-step advantage over random was 8.4 percentage points (−0.2 to +17.2). Its difference against scrambled positions was −2.3 points (−11.1 to +5.8). Knowing exactly where a return rose or fell helped the map more consistently than it helped navigation.

## Finding the sheet first

For each window we also chose one marked and one reviewed bare site, then secretly displaced each scan origin by up to 76.8 µm along the known surface normal. The coarse pass acquired 25 depths 9.6 µm apart at 13 angles. A readout inferred the signed distance to the sheet from raw CT intensity profiles, using the mesh depth as the calibration target. We then **re-sampled the native CT** across nine finer depths 4.8 µm apart at seven angles. We compared centering this fine scan at the estimated sheet depth with spending the same 63 readings at the original displaced starting depth. Calibration fine scans used out-of-fold depth estimates.

| Two-pass test | First 11 regions | Second 24 | Final 24 |
|---|---:|---:|---:|
| Initial mean absolute sheet-depth error | 38.9 µm | 35.8 µm | 34.2 µm |
| After coarse CT depth estimate | 26.4 µm | 32.7 µm | 29.5 µm |
| Transformer fine scan ranked ink over nearby bare, starting depth | 57.6% | 52.1% | 60.4% |
| Transformer fine scan ranked ink over nearby bare, estimated depth | 62.1% | 58.3% | 66.7% |

Guiding the transformer-only fine scan gained 4.5–6.3 percentage points across the three sets. The final paired interval was −10.4 to +25.0 points. A fine readout combining CT and transformer scores lost 2.1–7.6 points after recentering across the three sets. CT helped find the physical sheet in all three. The benefit of recentering for ink discrimination depends on the readout and remains imprecise. [First paired test](refinement.json) · [Second paired test](confirmation_refinement.json) · [Final paired test](bearing_refinement.json)

## Scope of the result

The scan inputs are raw CT. The acquisition uses a registered surface to define approximate positions and normals. The map and directional readouts received local supervision from other regions of this same scroll. The released surface mask includes model-assisted marks and assigns a label along the sheet. A slab centered in low-density space can still cross marked ink and contribute evidence. These experiments measure agreement with marked surface locations and do not establish the presence of ink at a particular 3D voxel. The intervals use regional bootstrap resampling within Paris 4. Generalization to another scroll remains open. [Reference provenance](../paris_visible/reference.md)
