# Can a second measurement confirm strokes proposed by handwriting OCR?

The shuffle test detected known writing and also rewarded an adapted map that lost substantial labelled precision. Independent CT evidence did not justify training on LetterSeg's added strokes. On PHerc. 1451 the frozen searches found no corroborated writing across 58.0 cm² at 9.6 µm and a 2.90 cm² pilot at 2.4 µm. [Intact and rearranged scores for each search](ocr_search/calibration.png)

## Can the calibrated score catch an already failed adaptation?

On PHerc. 1447, we replayed archived checkpoints that had gained letter score during adaptation. The intact maps below use the normal CT depth order on w058/w060. The checkpoint trained on reversed stacks also saw normal-order CT for this evaluation. The rank compares each arm's best setting with the best setting from each of its 31 rearrangements.

| Frozen map | Best mean letter score | Intact rank | Labelled AUC | Labelled average precision |
|---|---:|---:|---:|---:|
| Raw Argus | +0.049 | 1/32 | 0.810 | 0.670 |
| OCR-adapted Argus, extend step 50 | +0.083 | 1/32 | 0.730 | 0.469 |
| Argus adapted on reversed stacks, step 50 | +0.046 | 1/32 | 0.660 | 0.440 |

Ordinary reversed-input Argus ranked 32nd of 32 on the labelled windings. On held-out w062, the archived adapted model actually *run* on reversed CT ranked 6th of 32. Thus the referee rejected some poor inputs but also accepted both substantially degraded normal-input maps. The rearrangement test measures the spatial organization a model produced. An improvement claim about those maps needs a separate measurement of whether the strokes are in the right places. [Archived checkpoint stress test](adaptation_stress.md)

## PHerc0841 paired acquisitions

Frozen LetterSeg saw the reduced 2.403 µm acquisition through Argus. Its proposals were square footprints 8 pixels (77 µm) across, on the faint continuation of an existing Argus detection. The verifier used tequila on the registered 9.366 µm acquisition. Proposals and comparison methods received the same number of sites in each 0.01-wide bin of original Argus confidence in each frame. Three frames supplied the calibration threshold. Eight separate frames were reserved for evaluation, six of which supplied matched proposals.

| Selection of 154 holdout footprints | Mean native tequila support |
|---|---:|
| LetterSeg additions | 0.429 |
| Raw Argus at equal coverage and matched confidence | 0.437 |
| Gaussian smoothing, four widths | 0.369–0.389 |
| LetterSeg on reversed fine-scan depth order | 0.377 |
| LetterSeg positions shifted by 128 pixels | 0.403 |

The paired LetterSeg gain over raw Argus was −0.008 (95% spatial-frame bootstrap interval −0.064 to +0.045). All 154 additions fell below the frozen native confirmation threshold of 0.767. Team certainty labels covered added pixels on one holdout frame, which limits inference from their observed 70% precision. The labels originate on the fine acquisition. The separate-scan comparison provides evidence for the spatial localization of some LetterSeg proposals and gives no incremental advantage over raw Argus on the primary endpoint. The predeclared condition for training a student failed. [Protocol](pair_stroke_protocol.md) · [Results](pair_stroke.md)

A secondary comparison paired each addition with a nearby unproposed site in the same original Argus confidence bin. For the 131 of 154 primary proposals with a match, the native tequila difference was +0.035 (95% frame interval −0.007 to +0.080). Across 425 matched proposals before the primary quotas, it was +0.024 (−0.007 to +0.063). Only four labelled pairs contributed a pixel-wise label comparison. [Local matching results](pair_stroke_local.md)

## Paris 4 volumetric control

The registered 3D ink projection averaged 0.702 at 2,115 annotated stroke footprints and 0.296 after a 128-pixel displacement. The difference was positive in all four contributing frames. On the strong CT ink map, LetterSeg additions averaged 0.227 on that projection versus 0.292 for raw detector selection. On the weak ink map the corresponding values were 0.118 and 0.165, and smoothing reached 0.204–0.220. The comparison uses a model-derived projection on the same acquisition. The published volumetric method starts from expert-selected visible deposits and also uses a detector trained with surface-derived targets. Exact volumetric-model training overlap with this crop is unknown. [Local protocol and results](pair_stroke_paris4.md) · [Volumetric segmentation methods](https://arxiv.org/html/2606.29085v1)

## Search control on PHerc. 1447

The search used frozen LetterSeg fold A and averaged the centre response under horizontal reflection. Each intact layout competed against 31 rearrangements of the same blocks, with the same search over settings in every rearrangement. The primary statistic was the largest mean across nonoverlapping frames of a surface at a fixed model, depth, order and frame size. The largest single frame was a descriptive secondary endpoint. A centre-head parity check gave zero difference in logits against full LetterSeg, and the maximum change in the 32 scores after reflecting a test frame was 0.0000011.

On w058 the known writing yielded a best near-surface mean of +0.078, first of 32 layouts at the near-correct depths. The near-surface reversed search reached +0.002 (32nd of 32), and far depths in either order reached +0.011 (31st). Maximizing over all the control settings and both scales still selected the correct side and a plausible depth. The highest near-surface reversed single frame reached +0.126. [Search protocol](ocr_search_protocol.md) · [Control results](ocr_search/controls_summary.json)

## PHerc. 1451 at 9.6 µm

The frozen search covered three released surfaces with 58.0 cm² of valid pixels. Argus, tequila and ink9um supplied maps for three depths and both orders, yielding 54 maps and 108 settings after the two frame sizes. The three models used their established local input recipes, including 256-pixel Argus tiles and 128-pixel tequila and ink9um tiles. The nonoverlapping scoring grids retained 12–13 frames per target surface at 1024 pixels and 5–7 at 1536 pixels.

| Search endpoint | Best intact layout | Highest rearranged layout | Intact rank out of 32 |
|---|---:|---:|---:|
| Surface mean, all settings | +0.044 | +0.077 | 17 |
| Individual frame, all settings | +0.153 | +0.183 | 13 |
| Surface mean, 1024 pixels | +0.019 | +0.044 | 32 |
| Surface mean, 1536 pixels | +0.044 | +0.077 | 16 |

The highest surface mean came from tequila on t3yb_12, in the up order at −33.6 µm with 1536-pixel frames. The paired down order scored −0.037. Depth-order sensitivity alone did not distinguish the intact layout from the best same-budget search on rearranged maps. Across all three surfaces and both orders, Argus and tequila produced aligned stroke-scale correlations of 0.327–0.454, which fell close to zero on lateral displacement. Reversing both models preserved substantial agreement. Shared papyrus structure can therefore corroborate detector outputs on a single scan, even when the spatial arrangement of those outputs provides little evidence for writing. [All 108 settings](ocr_search/1451_settings.csv) · [Search maxima](ocr_search/1451_summary.json) · [Registered model comparisons](frozen1451/agreement.md) · [Best field in the winning setting](frozen1451/candidate.png)

## PHerc. 1451 at native 2.4 µm

Hecate saw the original 2.399 µm acquisition rendered at 2.4 µm in all three dimensions with the official 64-plane, 256-pixel input. We selected one contiguous window per released surface from the geometry mask before inference. Three depths and two orders gave 18 maps on 2.899 cm² of common target area. Each frame measures 0.983 cm per side. We tested both depth orders because the ink-bearing side on these surfaces is unknown. [Pilot selection and checkpoint](native1451_protocol.md)

The best score was +0.123 on t3h_00 at +24.0 µm, down order. Its paired up order scored −0.006. Eight of the 31 equally large rearranged searches scored higher, and their maximum was +0.170. Across all 18 maps, the largest same-order Hecate correlation with any of the three coarser detectors was 0.190. Inspection of the native maps found isolated bright regions and no legible sequence corroborated by another detector. The coarser detectors and Hecate all used the same acquisition. This geographically limited search leaves the rest of the native-resolution scan open. [All native settings](ocr_search/native_settings.csv) · [Native search maxima](ocr_search/native_summary.json) · [Highest-scoring field](native1451_calibrated_peak.png) · [Surface-centre images](native1451_gallery.png)

On the known-writing PHerc0841 control at the nominal surface, Hecate reached AUC 0.922 and AP 0.780 on the team validation mask. Reversing the same stack gave AUC 0.660 and AP 0.404. The reversed Hecate map retains some real signal on this crop. It is an informative degradation control with model-specific sensitivity. The crop was deliberately selected for validation ink and Hecate's training overlap is unknown. [Control image](native1451_control.png)

Over all six Hecate control settings, the highest calibrated letter score was +0.164 at +28.8 µm in the correct order, first of 32 layouts. At that offset labelled AP was 0.654, down from 0.780 at the nominal surface. This separates two uses of the score even on the known positive. It detected writing while giving the higher score to a less accurate ink map. [Six-condition control search](ocr_search/native_control_summary.json) · [All native label and agreement results](native1451_results.md)
