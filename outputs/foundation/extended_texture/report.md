# Does longer training improve crackle detection on fresh Paris 4 surfaces?

The further-trained original-size detector ranked marked ink above nearby grooved bare papyrus in **56.9%** of comparisons on three additional Paris 4 segments, up from **54.4%** for the preceding checkpoint. The paired change was **+2.5 percentage points** with a 95% interval from **−1.4 to +8.4**. The familiar 409-pair benchmark improved more clearly, from **71.2% to 74.4%**. The fresh test gives a lower estimate of performance on additional parts of the scroll. Its absolute win rate has a 95% interval of **51.3–62.9%**. [Results by tile and segment](prospective.json) · [Earlier benchmark comparisons](previous_benchmarks.json)

## Direct ink texture on additional segments

| Segment | Ink–groove pairs | Original model | Previous longer training | Further training |
|---|---:|---:|---:|---:|
| 20231007101619 | 255 | 52.4% | 53.0% | 58.6% |
| 20231031143852 | 320 | 57.2% | 57.2% | 57.2% |
| 20231106155351 | 286 | 51.1% | 53.0% | 54.9% |
| Equal-weight mean | 861 | 53.6% | 54.4% | **56.9%** |

On the easier comparison with the nearest eligible bare site, the extended detector reached 60.4%. Across systematically sampled marked interiors, AP rose from 0.383 to 0.387, with 0.287 average ink prevalence. AUROC rose from 0.610 to 0.616. On the 650 pairs eligible for a displacement check, the new detector scored 61.6% at the registered sites and 59.5% after moving both readings 0.61 mm sideways. The paired difference was +2.0 points [−4.0, +8.0]. That persistence after displacement is consistent with sensitivity to surrounding CT structure. The experiment provides limited evidence about precise ink localization. [Performance and spatial controls](prospective.json)

![Three example tiles selected by cohort order. Each row shows the surface CT, released ink and bare annotations, and the two detectors' within-tile score percentiles.](prospective_tiles.jpg)

Each row shows the first eligible tile in its primary segment. Orange marks ink and blue marks supervised bare papyrus. The remaining grayscale area has no class mark in the overlay. Both score maps also respond to unmarked surface structures. [Sites and coordinates](sites.json)

## Rechecks and possible training overlap

- On the familiar eight-region Paris 4 benchmark, the extended model’s gain over the preceding longer-trained model was **+3.2 points** [**+0.9, +5.5**]. Its AUROC on the historical π and σ outlines was 0.742 and 0.710, versus 0.741 and 0.712 previously. On seven reserved community images, AP rose from 0.493 to 0.504. These endpoints have been used previously in this project. [Recheck results](previous_benchmarks.json)
- On the three additional segments with possible training-source overlap, comprising another 60 tiles and 901 pairs, ink-versus-groove wins rose from 58.5% to 60.5%. These segments are reported separately from the primary estimate. [Potential exposure cohort](prospective.json)
- For the secondary 3D writing-face comparison, longer training raised the two-seed mean of selected validation APs from 0.275 to 0.290. On the same 20 held-out Paris 4 CT cubes, AP changed from 0.2522 to 0.2505, a paired change of −0.0017 [−0.0048, +0.0016]. The additional training produced little benefit on that task. [Writing-face results](face_results.json)

## Training and checkpoint selection

I continued the same 307,409-parameter texture transformer, using the original 39 training crops, objective, crop sampling, quarter turns and flips. Both seeds started from the validation-selected checkpoints of the previous longer run. All weights were trainable. AdamW restarted at 0.0001 and decayed toward 0.00001. I scored both fixed 5956 validation images every 400 updates and selected checkpoints with the highest mean validation average precision (AP), including step zero. Runs stopped after 3,200 updates without a new best, subject to a minimum of 4,000 and a maximum of 12,000. The two machines trained different seeds. [Protocol](protocol.md) · [Training script](../../../code/foundation/longer_texture.py) · [Checkpoint hashes](crackle_selection.json)

| Crackle seed | Additional updates run | Additional updates selected | AP at start | Selected AP |
|---|---:|---:|---:|---:|
| 0, DGX | 12,000 | 9,200 | 0.365 | 0.436 |
| 1, RTX | 9,200 | 6,000 | 0.297 | 0.339 |

![Average precision and loss on fixed validation images, with selected checkpoints marked.](learning_curves.png)

## What counted as a fresh test

Six additional segment IDs in the public catalogue have paired surface CT and ink/supervision marks for acquisition 20260411134726. I excluded the two segments used in prior registered Paris 4 experiments. Before scoring, I also excluded three IDs whose suffixes match the names of historical community training series. The primary test therefore uses three segment IDs. All 120 candidate tiles from the six segments were screened against all 39 training images and two validation images, including mirrored views. None met the feature-match threshold of eight geometrically consistent matches spanning more than 30 pixels. This screen can miss a match when acquisition or rendering changes. The three primary segments come from the same physical scroll, and their ink marks are interpretations of the scan. [Site manifest](sites.json) · [Overlap audit](overlap.json) · [Public label array metadata for one primary segment](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/20231007101619/ink-labels/2.4um-volume-20260411134726/20260918/inklabels.zarr/2/zarr.json)

Each segment supplied 20 nonoverlapping, 512 × 512 tiles at 9.6 µm per pixel, about 4.9 mm across. Fixed random ordering and label eligibility determined the tiles. The detector saw one measured surface image from the mean of depth planes 50–53, resampled to its usual 8 µm working grid. On eight known regions this input agreed with the earlier native-derived plane at mean correlation 0.99989 and mean absolute difference 0.27 on the 8-bit scale. [Registration checks](registration.json) · [CT extraction and pair construction](../../../code/foundation/extended_texture_sites.py)

A positive site lies inside a marked stroke, with at least 25% marked interior in its 103 × 103 neighborhood. Each hard negative is on supervised bare papyrus throughout that neighborhood. I selected the strongest generic dark-groove response among up to 32 nearby eligible bare sites within 2.4 mm. The hard control is unique per pair within each tile. The ordinary control is the nearest available bare site. The principal metric is the probability that the marked ink site scores higher, with half credit for ties. Each tile has equal weight within its segment and each segment has equal weight in the overall estimate. Paired 95% intervals resample segments and then whole tiles within segment. Three segments provide limited information about variation elsewhere in the scroll. Dense AP uses a fixed six-pixel lattice over labeled interiors and the same geographic weighting. The alignment check compares the registered coordinates with both lateral shifts of 64 scan pixels (0.61 mm), on common measured support. [Evaluation implementation](../../../code/foundation/extended_texture_score.py)

## Inference and reproduction

Use the `extended` variant to apply both selected texture checkpoints to a grayscale surface plane. Supply the actual input pixel spacing. The script returns float32 ranking scores on the original image grid. [Inference script](../../../code/foundation/detect_original_crackle.py) · [Seed 0 weights](crackle_0.pt) · [Seed 1 weights](crackle_1.pt)

```sh
.venv/bin/python code/foundation/detect_original_crackle.py surface.tif scores.tif --pitch-um 8 --variant extended
```

The full jobs reuse the previous longer checkpoints and the published historic training/validation splits. The RTX cache paths are `/tmp/scrollprize-data/crackle_scale` for `CRACKLE_CASES` and `/tmp/scrollprize-data/raw_sheet` for `RAW_SHEET_DATA`. Merge the two seeds’ checkpoints and histories into this results directory before evaluation. [Seed 0 history](crackle_0.json) · [Seed 1 history](crackle_1.json)

```sh
p=.venv/bin/python
src=code/foundation
for seed in 0 1
do
  $p $src/longer_texture.py crackle "$seed"
done
for seed in 38 81
do
  $p $src/longer_texture.py face "$seed"
done
$p $src/extended_texture_sites.py
$p $src/extended_texture_overlap.py
$p $src/extended_texture_registration.py
$p $src/extended_texture_score.py texture
$p $src/extended_texture_score.py face
$p $src/extended_texture_figures.py
```

