# Does a randomly oriented CT view intersect marked ink?

A positive call is correct for the field-level task whenever the physical field intersects a marked ink region. The earlier near-empty designation measured the fraction of dense material around the center in a surface-aligned slab. It could coexist with ink in an oblique view. The geometric audit recovered 15 mapped positives among the 16 held-out near-empty calls made by the medium model's oblique rejection rule. The sixteenth crossed a partly unmarked surface.

## Regrading the reported calls

The original benchmark used 192 × 192 µm squares in three planes at depths −19.2, 0 and +19.2 µm. I checked the center voxel, the sampled planes, and the entire 38.4 µm slab swept between them. Each orientation has its own footprint in the original Cartesian scan.

On the 37 held-out nearly empty cells, no mapped surface crossed the center voxel or the original aligned slab. After including the 12 oblique views, 32 fields crossed marked ink, three crossed only supervised bare surface, and two crossed incompletely annotated surface. The previous “45°” ensemble used twelve tilts between 4.3° and 44.9°. It used the same set of directions at each point.

| Original 1.01M decision at the calibrated threshold | Cells | Marked ink in combined views | Only mapped bare surface | Partly unmarked |
|---|---:|---:|---:|---:|
| All nearly empty cells | 37 | 32 | 3 | 2 |
| Original surface-view rule, calibrated cutoff | 27 | 25 | 1 | 1 |
| Positive with the oblique veto | 16 | 15 | 0 | 1 |
| Positive calls removed by the veto | 11 | 10 | 1 | 0 |

All rows in the table use the same combined footprint. The surface-view-only model received just the aligned planes, which contained no mapped surface at these 37 sites. It could not directly observe the ink in the extra views. All 32 combined hits were present on an actual sampled plane as well as in the swept volume. At this operating point the veto retained 15 of the 32 mapped positives. Its reduction of 11 near-empty calls is a poor measure of field-level specificity.

On the separate 59-site near-empty benchmark from the convergence report, two **aligned** slabs already crossed marked ink. One of the converged medium model's 34 original-view calls was such a hit. The other 33 called slabs had no mapped sheet contact. Their physical ink status remains unresolved where windings lack annotations. [Call regrading for both models and benchmarks](comparison.json) · [Per-site geometry](sites.csv)

In the example below, the center is 48 µm off the fitted sheet. Both sections pass through that same point, shown by the cyan cross. A 26.3° tilt brings marked surface into the lower-left corner. The orange trace shows the intersection of the sampled plane with the published ink annotation. Each panel shows raw CT at the same intensity scale. The example is the first veto-removed site with a marked trace in the interior of an oblique central plane.

![Original and angled CT sections, with the mapped ink traced on the angled section](registered_ink_crossing.png)

## New directions drawn independently at each point

I ran the 100,800-update frozen medium and large encoders with their unchanged donor-trained ink readouts. At each center I drew 36 near-tangent orientations, with normals uniform in solid angle up to 30° from the local normal, and 36 unrestricted orientations uniform over 3D rotations. Each set comprised three independent draws of 12. Site IDs and fixed seeds determine the draws. Both models saw the same views. Each view retained the model's original four quarter turns. All 31,828 evaluations per model, including the original orientation at each of 436 points, had native CT coverage.

The table shows the fraction of matched on-surface pairs for which the marked ink center scored above its nearby grooved bare center. The 36-view score is the mean of the logits. The 96-pair set also supplied operating thresholds for other metrics. Center ranking uses no threshold.

| Frozen encoder and regions | Original | 36 near-tangent views | 36 unrestricted views |
|---|---:|---:|---:|
| Medium, 44 pairs / 11 regions | 63.6% | 68.2% | 70.5% |
| Large, 44 pairs / 11 regions | 65.9% | 65.9% | 72.7% |
| Medium, 96 pairs / 24 other regions | 57.3% | 55.2% | 54.2% |
| Large, 96 pairs / 24 other regions | 56.2% | 55.2% | 52.1% |

Unrestricted averaging gained three wins out of 44 for each model. With region-level paired resampling, the 95% interval for the change was −15.9 to +29.5 percentage points for the medium model and −9.1 to +25.0 for the large. Across the three separate batches of 12 unrestricted views, the medium model ranked 63.6–72.7% correctly. These samples of the same scroll give mixed evidence for an improvement in center discrimination. [Scores by draw, view count, pooling rule and model](comparison.json)

## Did the particular view that scored highly contain ink?

For the 37 nearly empty sites, there were 1,332 unrestricted views. Of those, 901 touched marked ink, 216 crossed supervised bare surface alone, 65 included unmarked surface without a marked hit, and 150 had no mapped contact. I compared the 901 ink-touching views to the 216 bare-only views, setting aside unresolved views. A score that ranked a random ink-touching view above a random bare view half the time would have AUROC 0.50. The medium model scored **0.502** and the large model **0.486**. Allowing a ±2.4 µm tolerance around each plane changed the medium result to 0.506. Using the whole filled slab gave 0.503.

As a location-controlled check, I compared ink-touching and bare-only views **of the same center**, requiring their unsigned tilts to be within 10° of each other. Across the 26 eligible empty or nearly empty sites in seven regions, the ink-touching view scored higher 42.3% of the time for the medium model (regional bootstrap 33.9–51.0%) and 38.4% for the large model (29.1–47.3%). All results concern agreement with mapped marks. They do not establish that a bright CT feature is physically ink.

The distinction matters for pooling. For the first draw of 12 unrestricted views, the medium model's maximum-score rule called 23 of the 37 cells positive at a threshold fixed on separate regions. Eighteen of those 23 combined footprints contained mapped ink, but only ten had a view that both crossed marked ink and cleared the threshold itself. A footprint-level true positive can therefore coexist with weak localization.

## Registration and reproducibility

The audit mapped the banner chart and six additional Paris 4 charts into the 2.400 µm production scan. Each supplied an ink mask and a coverage mask indicating where the surface had been labeled. The marks are partly model-assisted. I interpolated each XYZ mesh to the boundaries of its 9.6 µm annotation pixels, triangulated the resulting surface patches, and clipped each labeled triangle to the rotated view. I then tested whether the clipped triangle's depth range met any input plane or the filled slab. The audit recovered the published class at all 280 labeled on-surface check coordinates on their own chart. Two charts contributed surface intersections. In their candidate neighborhoods, mesh edges measured at most 50.1 µm and the deviation introduced by triangulating the bilinear patches was bounded by 0.04 µm. Registration, ink depth, unmarked windings and mark boundaries remain larger sources of uncertainty. [Surface label provenance](../paris_visible/reference.md)

The masks in the downloadable arrays and CSV use bits 1 for ink, 2 for supervised bare, and 4 for unmarked surface. Zero denotes no mapped contact. An ink hit takes precedence if a field touches multiple surface classes. The per-segment array permits independent checks of chart overlap. [Footprints and orientations](footprints.npz) · [Frozen model logits and random orientations](random_views.npz)

```sh
.venv/bin/python code/foundation/plane_footprint.py
.venv/bin/python code/foundation/plane_footprint_atlas.py
.venv/bin/python code/foundation/plane_footprint_report.py
.venv/bin/python code/foundation/plane_footprint_figure.py
```
