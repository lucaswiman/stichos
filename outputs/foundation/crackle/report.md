# Does the texture of the ink distinguish it from cracked papyrus?

On Handmer’s documented Y/K region in Fragment 3, a texture reader trained on Fragment 1 favored ink over a nearby groove-enriched bare control in 28 of 38 overlapping comparisons at a 0.25 mm field. Giving the five sampled spatial blocks equal weight put the rate at 85.7%. Across the wider fragment the same reader scored 49.2% on those controls. The historical example is reproducible and unusually favorable. [Registered historical image, CT and infrared](yk_registration.jpg) · [Handmer’s illustrated account](https://caseyhandmer.wordpress.com/2023/08/05/reading-ancient-scrolls/)

## Held-out comparisons

Each entry is the percentage of comparisons in which the marked ink interior scored higher than a nearby bare interior. Chance is 50%. The first reader learned from ordinary neighboring controls on Fragment 1. Both endpoints used its frozen coefficients. The two negative choices used exactly the same ink sites.

| Nominal field | Fragment 3 pairs / blocks | Nearest bare | Groove-enriched bare [95% interval] | Paris 4 pairs / regions | Nearest bare | Groove-enriched bare [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| 0.25 mm | 325 / 24 | 68.4% | 49.2% [38.8, 60.1] | 1,097 / 9 | 52.4% | 31.3% [27.2, 34.8] |
| 0.5 mm | 210 / 23 | 55.9% | 54.0% [42.0, 66.0] | 916 / 9 | 68.4% | 50.6% [42.9, 58.5] |
| 1 mm | 150 / 15 | 51.3% | 62.0% [47.3, 76.0] | 409 / 8 | 71.5% | 66.9% [56.7, 77.1] |

At 1 mm on Paris 4, shuffling spatial positions before training and scoring gave 59.0% against groove-enriched controls. The intact texture gained 7.8 percentage points with a paired 95% interval of −4.3 to +18.5. A reader using only the distribution of normalized intensities achieved 64.6%. The 1 mm field contains information associated with the released ink marks. The scores leave open how much comes from the arrangement of cracks.

At 0.25 mm, the 104 Fragment 3 comparisons with a fully inked square gave 73.5% against ordinary bare controls and 48.0% against groove-enriched ones. Only five fully inked 0.5 mm comparisons qualified, and neither fragment contained a fully inked 1 mm square. For the wider fields, restricting measurements to the marked interior let us test texture along a stroke. The median measured fraction of the 1 mm field was 36% on Fragment 3 and 57% on Paris 4. [Same ink and bare sites at all three scales](texture_pairs.jpg)

## What counts as a cracked control?

For each ink center we found fully marked bare squares in the same spatial block, within 2.43 mm on the fragments or 2.40 mm on Paris 4. The ordinary control was the nearest. For the groove-enriched control we chose the strongest dark-channel response among the nearest 32 eligible candidates, using only the central CT plane. This selection can also pick folds, voids and mineral edges. On Fragment 3 a separate visual review of 24 such controls per field, performed before viewing classifier scores, retained 7, 9 and 12 with a conspicuous cleft in the actual sampled area. The reader favored ink in 2/7, 4/9 and 8/12 of those pairs. Small samples and overlapping sites limit these descriptive counts. [0.25 mm review](bare_25.jpg) · [0.5 mm review](bare_51.jpg) · [1 mm review](bare_103.jpg) · [Recorded visual selections](audit_selection.json)

I also retrained on Fragment 1 using equal weight for ordinary and groove-enriched controls after seeing the initial results. On the groove-enriched endpoint, that reader reached 65.5%, 63.5% and 57.3% on Fragment 3 and 39.1%, 54.5% and 66.8% on Paris 4, in increasing field order. Teaching the reader about grooved negatives helped the two smaller fields on Fragment 3. Its 0.25 mm preference for grooved bare papyrus persisted on Paris 4.

## Registration, sampling and uncertainty

- All four historical CT images were registered by matching local image features against five released Fragment 3 planes and fitting a similarity transform with outlier rejection. The Y/K close-up matched plane 28 with 276 inliers spanning 98% of its width and 97% of its height. The median positional residual was 0.49 native pixels, approximately 1.6 µm. This measures screenshot-to-CT registration. The registered infrared photograph and its ink tracing were supplied by EduceLab. The named-case analysis used sites centered in the close-up and was kept separate from the fragment-wide sampling. [Transforms and residuals](registration.json) · [Public Fragment 3 release](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/working/54keV_exposed_surface/)
- The fragments supplied 54 keV CT planes 24, 28, 32, 36 and 40 at a native 3.24 µm pitch. We averaged 3 × 3 native pixels per working pixel laterally. Paris 4 used the existing five selected channels from the 9.6 µm, depth-averaged published-surface renders of winding 20230702185753 and its supervised labels. The 25, 51 and 103 pixel fields were 0.243, 0.496 and 1.001 mm on the fragments and 0.240, 0.490 and 0.989 mm on Paris 4. Paris 4 differs in acquisition, surface exposure, depth sampling and label provenance. Its annotations have no independent infrared verification here. [Public Fragment 1 release](https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg/working/54keV_exposed_surface/) · [EduceLab acquisition and registration methods](https://arxiv.org/html/2304.02084)
- The positive stencil kept only marked ink after a one-working-pixel erosion. For fragment labels, every constituent native pixel also had to agree. The stencil had to cover at least a quarter of the field. We translated exactly that stencil onto each bare control. The classifier received summaries of CT values at the sampled positions. It received no infrared, coordinates, mask image, crop outline or letter identity. As a check, replacing every excluded pixel in sample crops from both fragments and all nine Paris regions produced identical feature vectors. The accompanying images show where measurements were made. This experiment measures discriminability given marked interiors. A deployment detector would have to locate those interiors itself.
- We removed each depth plane’s fitted intensity slope and mean on the sampled support and normalized its residual variation. The texture summaries used clipped distribution moments, directional differences over multiple separations and narrow dark valleys measured in four directions. The shuffled control used the same random permutation of sampled sites at every depth, preserving the within-site depth profile. Separate conditional logistic readers learned to rank pairs on Fragment 1, with equal training weight per spatial block. The three fields supplied 381, 299 and 176 training pairs. The infrared darkness check favored the marked side in 99.5–100% of the fragment-wide groove-enriched comparisons. Infrared darkness and the tracings share the same optical source.
- The sampling lattice was divided into 384 × 384 working-pixel blocks. Both members of each pair fit inside the block. We sampled up to six fully inked centers and ten partly covered centers per block and scale. A separate named-example stratum used up to 14 sites per block. Fragment 3 rates weight spatial blocks equally. Paris 4 rates weight acquisition crop regions equally, discarding intersecting blocks from later crops. Intervals resample these groups 3,000 times with paired draws. They describe variation within the study specimens. Fields differ in which pairs qualify, so the scale comparison also includes changes in site composition.

The earlier 19 µm experiment measured pooled AUROC on different sites with different training donors. Its 0.540 AUROC and these matched-pair rates do not form a single performance curve. [Earlier 19 µm report](../ink_texture/report.md)

## Reproduction

From the project root, run the following commands with the project virtual environment. The Paris 4 inputs are the existing `s1_ds4_16pl.npy` and `s1_ds4_lab.npz` files in the nine scored pilot directories. The published visual review is saved alongside the results.

```sh
.venv/bin/python code/foundation/crackle_data.py
.venv/bin/python code/foundation/crackle_register.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python code/foundation/crackle_probe.py
.venv/bin/python code/foundation/crackle_figures.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python code/foundation/crackle_scores.py
```

[Per-field measurements, paired intervals and sensitivities](results.json) · [Sampling and texture code](../../../code/foundation/crackle_probe.py) · [Reader and scoring code](../../../code/foundation/crackle_scores.py)
