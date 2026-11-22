# Ink calls on empty Paris 4 CT patches

The frozen three-plane transformer with its donor-scroll ink classifier sometimes calls a measured gap ink. This is particularly frequent when the field follows the papyrus orientation and contains a small amount of material. Both seeds also assign ink scores above 0.5 to some gaps with no above-threshold material anywhere in the entire slab. The earlier 57.6% result concerns preference within a matched pair. It supplies no operating threshold for classifying individual sites. [Original ranking benchmark](../paris_visible/published/compare_results.md)

## Measured gaps

An ink call here means a sigmoid score of at least 0.5 from the archived donor readout. Each row shows the two independent seeds scored on identical patches. A field covers 192 × 192 µm laterally and 38.4 µm in depth. Material was estimated throughout the slab, including the planes between the model's three inputs. **Empty** means zero samples above the acquisition-specific material threshold after 8 µm lateral averaging. **Nearly empty** means more than zero and at most 5% above the threshold. These are imaging criteria. A sparse field can still contain part of an inked sheet. [Measurements](results.json)

| Patch source | Material content | Fields | Seed 31 calls | Seed 79 calls |
|---|---|---:|---:|---:|
| Original 2.4 µm CT, oriented parallel to the sheet and displaced into nearby layers and gaps | Empty | 20 | 2 (10%) | 2 (10%) |
| Same | Nearly empty | 59 | 32 (54%) | 25 (42%) |
| Surface-following 2.4 µm CT stack, displaced from its nominal surface | Empty | 145 | 17 (12%) | 25 (17%) |
| Same | Nearly empty | 165 | 99 (60%) | 90 (55%) |
| Surface-following 2.4 µm stack, centered on its nominal surface | Empty | 5 | 1 (20%) | 1 (20%) |
| Same | Nearly empty | 26 | 15 (58%) | 13 (50%) |
| Original 2.4 µm CT, scanner-axis cuts | Empty | 118 | 1 (0.8%) | 2 (1.7%) |
| Same | Nearly empty | 172 | 29 (17%) | 40 (23%) |
| Original 1.129 µm CT, scanner-axis cuts | Empty | 9 | 1 (11%) | 1 (11%) |
| Same | Nearly empty | 37 | 6 (16%) | 16 (43%) |

The effect persists when visible material is excluded from the very center. Of the 59 nearly empty fields oriented along the sheet in the original CT, **53 had no above-threshold material in the central 48 × 48 µm across the slab**. Seeds 31 and 79 still called 29 and 22 of those sites ink. In the displaced surface-following stack the corresponding counts were 86 and 76 of 141. A stricter emptiness rule, lowering the material cutoff by ten intensity units, retained 136 displaced surface-stack gaps. The two seeds still called 14 and 21 of them ink. These are descriptive counts conditional on sampled sites. Neighboring fields can overlap. The 59 sparse raw fields span seven chart regions, and the 165 sparse surface-stack fields span 96 spatial blocks. [Per-field coordinates, occupancy and logits](scores.npz)

## Flat inputs and operating point

A completely uniform input at intensity 0, 40 or 120 receives the same ink score, 0.251 for seed 31 and 0.245 for seed 79. Per-patch preprocessing subtracts the field mean and divides by its standard deviation with a floor of one intensity unit. This removes absolute brightness from the encoder input. Weak structured variation can remain prominent in normalized coordinates. For example, a measured off-mesh field below even the stricter material cutoff scored 0.67 with both seeds. The figure shows the median and extreme examples selected by the two-seed mean score. [CT and normalized examples](gap_examples.png) · [Normalization](../../../code/foundation/plane_depth_train.py)

As a separate check, 16 registered Paris 4 locations had been graded visibly bare by both machine readers in both acquisitions. At the 0.5 cutoff, the two seeds called 2 and 2 of these sites ink in the coarse scan and 5 and 2 in the fine scan. Among 42 eligible sites with archived positive surface marks, the same seeds called 11 and 11 positive in the coarse scan and 9 and 11 in the fine scan. At a 0.75 cutoff **neither seed called any of the 42 archived positives in either scan**. Absolute score calibration and pixel-level specificity remain unestablished. [Reviewed bare reference](../paris_visible/reader_agreement.json) · [Reference scores](results.json)

## Sampling and reproducibility

For scanner-axis cuts, we sampled 144 complete, nonoverlapping blocks of 256³ native voxels per acquisition from the local raw cache, with 18 fields per block and equal representation of the three normal axes. A separate 24 blocks per acquisition determined the intensity cutoff by Otsu thresholding on laterally area-averaged CT. The cutoffs on the 8-bit intensity scale were 78 for the coarse and 76 for the fine scan. We excluded fields with a completely zero-filled depth column, a voxel with no measured signal within a 7.2 µm neighborhood, or negligible input variation. We also checked source chunk coverage. A total of 2,592 coarse and 2,511 fine scanner-axis fields qualified.

For the raw sheet-oriented control we took all 81 previously accepted registered centers. We used the measured tangent frame, chart-column offsets of −192, 0 and +192 µm, and normal offsets of −96, −48, +48 and +96 µm. Of 972 attempted fields, 945 qualified. For the surface-stack test, we selected a separate, nonoverlapping lateral footprint inside each of 2,304 grid cells across the existing R2 crop. We measured each at nominal layer 54 and at one random displacement of ±43.2 to ±105.6 µm. The same coarse material cutoff applied to both extraction methods. Orientation, resampling and which locations were available differ between these cohorts. Their rates cannot be extrapolated to the whole scroll.

The measurements used the CPU on the local DGX. All encoder and donor-head weights remained frozen. We verified the logits against the previous Paris 4 run by reproducing all archived pair margins for both seeds and scans to within numerical tolerance. From the repository root run the two commands below. The main run uses existing local data.

```sh
.venv/bin/python code/foundation/paris_empty.py
.venv/bin/python code/foundation/paris_empty_examples.py
```
