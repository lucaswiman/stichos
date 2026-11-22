# Detecting visible crackle in Handmer’s original scroll image

Two local texture transformers, trained on separate community annotations, produced a score for every pixel of the unmarked 3,001 × 1,701, 16-bit Monster1_7.png frame. Handmer’s historical outlines were registered and scored after inference. The score localizes visible patches of crackle inside the original π and σ regions. The optical check on Fragment 3 confirms transfer to some photographed ink. Its broader optical result limits the claim to visible crackle.

![Unmarked CT, learned crackle score and historical or infrared reference](original_detections.jpg)

| Region | AUROC [95% spatial interval] | Average precision | Marked fraction | Precision in highest-scoring 10% of evaluated pixels | AUROC with texture shuffled |
|---|---:|---:|---:|---:|---:|
| Original π | 0.721 [0.666, 0.771] | 0.740 | 45.5% | 96.1% | 0.491 |
| Original σ | 0.690 [0.615, 0.747] | 0.855 | 72.0% | 94.0% | 0.504 |
| Fragment 3, Y/K | 0.752 [0.681, 0.811] | 0.611 | 33.7% | — | — |
| Fragment 3, outside Y/K and buffer | 0.526 [0.495, 0.556] | 0.183 | 17.4% | — | — |

## What the detector found

Defining the top tenth once on the **entire original frame**, without using any outlines, gives a cutoff of 0.416. Among eligible pixels of the π crop, 93.5% of detections fall inside the outline and they cover 25.2% of its marked interior. The corresponding σ values are 92.3% and 20.6%. Pixels elsewhere on the full map generally lack a reference. The table’s top-tenth column is a separate, within-evaluation-region ranking measure.

A second cutoff, 0.882, came from the 95th percentile of unmarked validation pixels. All eligible π and σ pixels above this cutoff fell inside the respective outlines, but it retained only 1.2% and 0.3% of the interiors. Scores are ranking values. Their numerical magnitude varies between renderings.

Restricting the historical comparison to pixels at least 24 published-image pixels from either side of the contour gave AUROC 0.761 for π and 0.744 for σ. Shuffling within 16 × 16 tiles preserved each tile’s intensity distribution. It reduced AUROC to near chance. On a common central support, all eight lateral shifts gave lower AUROC than alignment. The simple dark-groove filter scored 0.683 and 0.629 on the two native-image regions.

For a harder comparison, I paired marked sites with nearby unmarked sites on a 12-pixel grid, matching local brightness, contrast and a generic dark-groove statistic within half a standard deviation each. The trained score favored the marked site at the following rates, with spatial blocks weighted equally. Background sites may recur.

| Region | Pairs | Distinct background centers | Matched win rate [95% block interval] |
|---|---:|---:|---:|
| π | 1052 | 556 | 65.0% [58.2%, 71.2%] |
| σ | 336 | 89 | 65.1% [50.9%, 77.9%] |
| Y/K optical reference | 222 | 143 | 75.5% [67.3%, 83.8%] |

Across the seven reserved community crops, mean per-crop AUROC was 0.748. Mean average precision was 0.476 against mean marked prevalence 0.225. The earlier Y/K groove-enriched comparison gave 27 wins out of 38, or 71.4% with equal weighting across its five blocks. The corresponding fragment-wide win rate was 44.0%. Generic papyrus grooves remain a source of false positives.

## Evidence and procedure

- The 16-bit source is the file in the author’s public album. The original π crop registered at native column 1219 and row 128 with 884 geometric inliers. The published σ used a different display scale. Its 158 inliers gave a scale factor of 1.3004 from published pixels to source pixels. Reference outlines were filled from the separately marked images, then registered. The reported spatial intervals resample 80-pixel blocks within one image. They describe uncertainty within those images. Handmer's outlines are historical interpretations and do not independently establish ink chemistry. [Original 16-bit file in Handmer’s album](https://photos.app.goo.gl/SM1ukfRe6FGPx8g2A) · [Illustrated primary account](https://caseyhandmer.wordpress.com/2023/08/05/reading-ancient-scrolls/) · [Source transforms and hash](native_registration.json)
- The training release contains 49 grayscale CT images and their paired crackle annotations. I used 39 training crops, two separate 5956 validation crops for checkpoint selection, and seven s5 crops for a final check. A feature-match screen identified a cross-split overlap and excluded 4424_Crop_15. No Handmer crop, historical outline, or Fragment 3 label entered training or checkpoint selection. The training groups may originate from the same acquisition family. The split is by named image series. [Community annotation release](https://dl.ash2txt.org/community-uploads/bruniss/labels/ink/crackle-annotated/) · [Overlap audit](overlap.json)
- Each detector takes one CT plane. Three local contrast measurements feed a convolutional encoder, two attention blocks and a dense decoder. Training uses 64 × 64 pixel crops, 32 × 32 supervised centers, rotations and flips. A crop covers about 0.51 mm at 8 µm sampling, plus the surrounding pixels used for contrast normalization. The two seeds trained for 1,800 updates each. The saved checkpoints were selected by mean validation average precision. Four rotated predictions per seed were averaged. The full-frame model saw no reference mask, coordinates or OCR. The prior frozen 3D-transformer study used different data, supervision, architecture and objectives, so the gain cannot be attributed to any one change.
- For the historical scoring region, the primary comparison removes a 12-pixel margin on both sides of the outline, keeps nearby comparison background within 120 pixels, and discards the 16-pixel crop border. Higher-scoring pixels can represent papyrus damage or coincident surface structure. For the independent optical evaluation, the detector used plane 28, resampled from 3.24 µm to approximately 8 µm. The scoring reference came from EduceLab’s registered infrared tracing. The outside region excludes the Y/K crop plus a 75-working-pixel buffer. [EduceLab Fragment 3](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/working/54keV_exposed_surface/)

## Running it

From the project root, pass a single grayscale flattened CT plane and its in-plane sampling pitch. The command writes a float32 score TIFF on the input grid. CPU inference is available with the device option.

```sh
.venv/bin/python code/foundation/detect_original_crackle.py data/crackle/original/author_original.png /tmp/Monster1_7_scores.tif --pitch-um 8
```

To reproduce training and scoring, run original_crackle_data.py, original_crackle_overlap.py and original_crackle_raw.py in code/foundation. Run original_crackle_model.py with seeds 0 and 1, then original_crackle_evaluate.py, original_crackle_checks.py and original_crackle_report.py.

[Full-frame preview](full_frame.jpg) · [Full-resolution score TIFF](Monster1_7_scores.tif) · [Inference script](../../../code/foundation/detect_original_crackle.py) · [First checkpoint](texture_0.pt) · [Second checkpoint](texture_1.pt) · [Metrics](metrics.json) · [Matched controls](matched_texture.json)
