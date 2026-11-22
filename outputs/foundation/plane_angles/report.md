# Scoring one point in scroll CT from several angles

An intersection audit subsequently found marked ink inside the oblique views at 32 of the 37 held-out nearly empty centers. Ten of the 11 calls removed by the medium model’s veto were positives for the task of finding ink anywhere in the combined views. The counts below measure how often a low-density center was called ink. [Corrected footprint evaluation and CT example](../plane_footprint/report.md)

On PHerc. Paris 4, oblique views helped the 1.01M-parameter transformer reject nearly empty fields. On a separate 11-region test, a two-stage rule cut ink calls on these fields from 27/37 to 16/37 and preserved every on-surface classification. Both rules found 27/44 marked ink sites and called 21/44 matched bare sites ink. The 4.36M-parameter transformer showed a smaller reduction, from 24/37 to 23/37. Directly averaging angular views gave inconsistent ink-versus-papyrus rankings across regions and models.

## Fixed-center sampling

The original readout already averaged embeddings from four in-plane quarter turns. Here each additional view sampled a new plane directly from the native Cartesian CT, through the same physical center. Each input contained a 192 × 192 µm field and three planes spaced 19.2 µm apart, area-binned to 24 × 24 pixels. Both transformers and their donor-trained linear readouts were frozen. Each view retained the four quarter turns. The readout pools central and surrounding features, so a score at one coordinate uses its neighborhood.

The five ensembles used 12 sampled orientations each. The tangent ensemble rotated within the local sheet. Two ensembles tilted the plane normal up to 15° or 45° away from the surface normal. The edge-on ensemble put the surface normal in the plane. The unrestricted ensemble sampled directed normals over the sphere. Bearings, rolls and solid angles were stratified with a fixed seed shared across sites and acquisitions. The primary pooling rule averaged logits. Results for medians and prefixes of one and four views are in [the numerical comparison](comparison.json).

The original benchmark supplied 39 ink–bare pairs in seven regions, imaged twice at 2.400 and 1.129 µm native pitch. Two subsequent samples supplied 96 pairs across 24 other regions and 44 pairs across a further 11 regions, both at 2.400 µm. Each paired a published ink mark with a nearby supervised bare site selected for groove texture. The fresh sites came from the same scroll and were chosen without transformer scores. Physical centers in the final set were at least 474 µm from the 24-region calibration set. The published mask includes pseudo-label-assisted marks, so the endpoint is agreement with a surface annotation. Direct evidence about the presence of ink at an individual voxel is more limited. [Reference provenance](../paris_visible/reference.md)

All sampled views had raw chunk coverage. Re-extracting the original orientation reproduced the archived logits within 0.00019 on both models, including the off-surface controls. The two registered acquisitions used the existing site-specific alignment. The 1.01M model had been selected using donor labels before the orientation experiment. [Checkpoint selection](../plane_scale/report.md)

## Can the angles distinguish ink from bare papyrus?

The table gives the percentage of pairs for which the marked ink scored higher than the nearby grooved bare site. Every region has equal weight, and the two scans in the registered benchmark share one vote per physical pair. The other two columns per model each use one scan.

| Orientation | 1.01M, 39 pairs | 1.01M, 96 pairs | 1.01M, final 44 | 4.36M, 39 pairs | 4.36M, 96 pairs | 4.36M, final 44 |
|---|---:|---:|---:|---:|---:|---:|
| Original surface view | 55.6% | 56.2% | 59.1% | 64.6% | 56.2% | 65.9% |
| Rotate in tangent plane | 50.8% | 53.1% | 56.8% | 57.6% | 63.5% | 61.4% |
| Tilt up to 15° | 59.9% | 56.2% | 59.1% | 59.9% | 61.5% | 61.4% |
| Tilt up to 45° | 56.1% | 47.9% | 56.8% | 59.9% | 62.5% | 65.9% |
| Unrestricted | 45.1% | 51.0% | 65.9% | 45.4% | 52.1% | 61.4% |
| Edge-on | 39.2% | 53.1% | 65.9% | 40.4% | 47.9% | 63.6% |

On the 24-region set, the larger model gained 7.3 percentage points from tangent rotations, with a paired 95% region-bootstrap interval of +1.0 to +13.5 points. It lost 7.0 points on the registered pairs. At 15° the medium model gained 4.3 points on the registered set and zero on the 24-region set. For the latter, the interval was −7.3 to +8.3 points. These intervals describe individual comparisons across regions of this scroll. [Region results and uncertainty](comparison.json) · [Paired differences figure](ranking.png)

## How often do oblique views suppress ink calls at low-density centers?

Rotating a plane changed which material it intersected. At the original 79 empty and nearly empty centers, 62% of the 45° views had tissue-like density in over 5% of their sampled area. The corresponding proportions were 16% for the canonical view and 96% for edge-on views. Control identities were always assigned from the complete 17-plane tangent slab. In the coarse registered scan, the 1.01M model's 45° score separated marked ink from near-empty fields with AUROC 0.73 and bare papyrus from the same fields with AUROC 0.79. That supports testing the oblique score as a material filter.

The two-stage rule rejects sites whose mean 45° score is below the tenth percentile among the 96 calibration ink marks. Remaining sites keep the original surface-view score. For the operating point below, each method's decision threshold retained exactly 48 of the 96 calibration positives. Those thresholds were then fixed. The final 11-region test supplied 44 new pairs and 77 measured low-density controls from 352 attempted offsets of ±48 or ±96 µm along the local sheet normal. An empty control had zero occupancy above the existing density threshold in the 17-plane slab. A nearly empty control had positive occupancy up to 5%. Nearby controls can share a region.

| Frozen model and scoring rule | Ink called / 44 | Grooved bare called / 44 | Nearly empty called / 37 | Empty called / 40 |
|---|---:|---:|---:|---:|
| 1.01M original | 27 | 21 | 27 | 1 |
| 1.01M original with 45° veto | 27 | 21 | 16 | 1 |
| 1.01M mean of 45° views alone | 22 | 15 | 5 | 9 |
| 4.36M original | 27 | 16 | 24 | 4 |
| 4.36M original with 45° veto | 31 | 16 | 23 | 4 |
| 4.36M mean of 45° views alone | 26 | 16 | 12 | 17 |

For the 1.01M model, the near-empty call rate fell by 29.7 percentage points. A paired bootstrap over the eight final regions that contained nearly empty controls gave a 95% interval of 15.2–43.3 points for the reduction. The two-stage rule also reduced near-empty calls at the original donor ink threshold, from 16/37 to 11/37, with the same 13/44 ink calls and 8/44 bare calls. The veto itself used positive marks from this scroll. Performance at these operating points therefore measures within-scroll calibration and transfer to separate locations. Counts on the balanced pairs cannot estimate precision at the scroll's natural ink prevalence. [Thresholds, paired uncertainty and full final results](gate.json)

For the medium model, a practical implementation can score the original surface view first and compute the 12 oblique views only for sites that pass the ink threshold. The two conditions produce the same binary decisions in either order. The remaining failure is specificity on the sheet, where 21 of 44 grooved bare sites still passed at the calibrated operating point.

## Reproduction

Run these commands in order from the repository root on a CUDA machine with access to the local CT caches. Missing public CT chunks for a selected physical site are fetched into the existing volume caches.

```sh
.venv/bin/python code/foundation/plane_angles.py all
.venv/bin/python code/foundation/plane_angles_regions.py
.venv/bin/python code/foundation/plane_angles_report.py
.venv/bin/python code/foundation/plane_angles_regions.py --holdout
.venv/bin/python code/foundation/plane_angles_gate.py
```
