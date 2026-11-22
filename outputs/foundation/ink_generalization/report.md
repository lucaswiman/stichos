# Transferring local ink detection to fresh specimens

A 3D transformer recovered **51.9% and 58.0% of optically traced ink** on two fresh fragments at a 10% false-positive rate on grooved bare papyrus. The prior 2D crackle detector recovered 10.6% and 2.6%. A from-scratch 3D model was competitive. On the unopened Paris 4 scroll, the 2D crackle detector remained the stronger reader. The results support different cues in different scan preparations.

![CT plane, optical ink reference and both detector maps on held-out fragments](optical_transfer.jpg)

Each displayed crop spans 3.07 mm. Brighter colors indicate higher scores relative to grooved material in that specimen. The crops were chosen using only material coverage and proximity to 22% marked ink. The square seams in the 3D output show sensitivity to the window used for scoring. The maps should be interpreted at patch scale.

## Two locked optical tests

| Held-out specimen | Tested pixels / ink / spatial blocks | 2D crackle recall at 10% FPR | Mostly frozen 3D recall at 10% FPR | Scratch 3D recall at 10% FPR | Pretrained improvement over crackle, 95% spatial interval |
|---|---|---:|---:|---:|---:|
| Fragment 4, PHercParis1Fr39 | 27,056 / 7,534 / 112 | 10.6% | 51.9% | 51.4% | +41.3 points [+32.9, +50.9] |
| Fragment 5, PHerc1667Cr1Fr3 | 14,109 / 3,123 / 55 | 2.6% | 58.0% | 62.3% | +55.4 points [+39.7, +67.9] |

The equal-FPR columns compare rankings at a common measured false-positive rate. The deployment rule was set before the reference masks were opened. It scores local patches, expresses scores as percentiles of CT-grooved material on the specimen, and uses the more conservative of the donor-calibrated cutoff and the 90th percentile. Its achieved 3D recall / grooved-background false-positive rate was **43.9% / 6.7%** on Fragment 4 and **55.4% / 9.0%** on Fragment 5. The corresponding baseline results were 8.6% / 8.5% and 2.2% / 9.1%. Among optically inked sites missed by the baseline at its locked cutoff, the 3D model recovered 43.1% and 56.2%.

The pretrained-minus-scratch recall differences at 10% FPR were +0.6 points [−5.5, +7.5] and −4.3 points [−16.2, +6.1]. These are paired spatial intervals within each specimen with one training seed per selected architecture. A positive effect of pretraining on transfer remains unestablished. The intervention changed the depth information, labels and training examples together. [Fragment 4 results](test_4.json) · [Fragment 5 results](test_5.json) · [Locked checkpoints and thresholds](locked.json)

## What the detector used

- Moving the prediction about 1 mm sideways reduced 3D AUROC from 0.818 to 0.591 on Fragment 4 and from 0.821 to 0.560 on Fragment 5 on the common support.
- When optically inked sites were paired with nearby grooved bare sites of similar CT brightness, contrast and groove strength, the 3D detector favored ink in **75.1%** [66.8%, 82.7%] and **68.1%** [53.8%, 81.0%] of comparisons, respectively. Each spatial block received equal weight.
- On a fixed quarter of evaluation windows, replacing all 12 depth planes with their mean reduced AUROC from 0.831 to 0.640 on Fragment 4 and from 0.819 to 0.601 on Fragment 5. Shuffling pixels within 8 × 8 tiles while keeping each depth profile together reduced AUROC to 0.661 and 0.805. Fragment 5 relied more on the depth profile than on fine lateral arrangement.
- Giving every site in a window the same 3D score still yielded AUROCs of 0.785 and 0.810, compared with 0.821 and 0.825 intact. Within windows containing at least four sites of each class, discrimination averaged 0.754 on Fragment 4 (55 windows) and 0.605 on Fragment 5 (18 windows). Much of the signal localizes ink-bearing patches.

[Fragment 4 controls](controls_4.json) · [Fragment 5 controls](controls_5.json) · [Within-window results](within_window.json)

## Transfer to unopened scrolls

On Paris 4, the direct crackle reader ranked marked ink above grooved bare papyrus in **70.3%** [57.3%, 83.2%] of 409 comparisons across eight equally weighted regions. The fragment-trained 3D reader reached **45.4%** [32.9%, 56.1%]. An additional 3D readout trained on marked regions from PHerc0814 and PHerc0009B and selected on other donor segments reached 45.2%. Paris 4 supplied only unlabeled CT to 3D pretraining, from a separate part of the winding. These references are published scan annotations. Handmer’s historical single-plane image remains covered by the original detector. [Paris 4 regional results](rolled.json) · [Donor adaptation](rolled_donor_lock.json) · [Donor-adapted result](rolled_additional.json) · [Original π and σ](../original_crackle/report.md)

On two more unopened scrolls, PHerc0841 and PHerc1447, the pretrained optical reader scored 0.556 AUROC on each. The crackle reader scored 0.546 and 0.548. A fixed equal-weight combination of their percentile ranks reached 0.567 and 0.572. These exploratory results leave substantial room for improvement on unopened material. [Additional scrolls](other_scroll_checks.json)

## Training and evaluation

- Each input covers 64 × 64 lateral pixels at 8 µm, approximately 0.51 mm, and 12 surface-normal CT planes spaced 9.72 µm apart. A 3D convolution tokenizes local depth groups. A four-block transformer and a convolutional decoder predict the central 32 × 32 sites. No OCR, text or coordinates enter the reader.
- Masked-volume pretraining used six rolled-scroll sources and five fragment CT sources for 1,200 updates. A further 500 updates included an unlabeled Paris 4 region. For final optical fragments, only the top fifth was eligible for pretraining. Scoring started below that area plus a 128-pixel guard. Fragment 3 supplied development results. It shares the PHercParis1 parent with Fragment 4. PHerc1667 supplied no labeled training or development material.
- Only Fragments 1, 2 and 6 supplied optical training labels. Training sampled same-sheet ink/grooved-bare pairs matched on CT appearance. Sampling emphasized ink with low crackle scores and retained ordinary annotated ink. The 2,200-update adaptation trained the CT tokenizer, multiscale filters, last attention block and ink decoder. The first three attention blocks and positional embeddings were verified identical to the pretrained checkpoint, totaling **267,552 of 511,189 parameters**. The RTX ran the independent scratch control. The released alternate-energy donor scans lacked aligned surface stacks, so no cross-acquisition consistency loss was used.
- Fragment 3 development recall at 10% grooved FPR was 8.3% for the original crackle detector, 37.0% with the pretrained front end fixed, 55.9% for the best scratch checkpoint, 65.7% allowing all pretrained layers to adapt and 67.7% when the early CT filters could adapt with three attention blocks fixed. Checkpoints and score thresholds were locked before either final ink-label file was downloaded. Grooved negatives were the upper quartile of a CT groove statistic on material, with a five-pixel erosion of bare labels. Ink interiors used three-pixel erosion. Pixels near material boundaries were excluded.
- The ground truth for the two optical tests is provided by the released fragment ink masks. The tests concern local ink-associated CT signals under the specified surface preparation and sampling. The block intervals quantify spatial variability inside each measured specimen. [Protocol](protocol.md) · [Development results](development.json) · [Exposure counts](ssl.json) · [Paris 4 exposure](ssl_paris.json) · [Fragment 4 data](https://dl.ash2txt.org/fragments/Frag4/PHercParis1Fr39.volpkg/working/54keV_exposed_surface/) · [Fragment 5 data](https://dl.ash2txt.org/fragments/Frag5/PHerc1667Cr1Fr3.volpkg/working/PHerc1667Cr01Fr03_70keV_3.24um/surface_processing/)

## Run the detector

From the repository root, pass a 12-plane, surface-aligned ZYX TIFF or NumPy array at the working resolution. The script writes raw float32 scores. To produce a binary detection map with the locked operating rule, pass the registered groove-reference plane and material mask at the same pitch. The specimen supplies the unlabeled reference distribution. The CPU option is `--device cpu`.

```sh
.venv/bin/python code/foundation/detect_ink_texture_volume.py slab.npy ink_scores.tif \
  --groove-plane plane28.tif --material-mask material.png --mask-output detections.tif
```

[Pretrained, adapted checkpoint](frozen_stem_paris_38_2200.pt) · [Scratch checkpoint](scratch_38_2200.pt) · [Inference script](../../../code/foundation/detect_ink_texture_volume.py) · [Training implementation](../../../code/foundation/ink_generalization_model.py) · [Calibration and evaluation](../../../code/foundation/ink_generalization_score.py)

Full working-resolution TIFFs include both evaluated and unevaluated territory. Only the restricted, buffered test areas contributed to the metrics. [Fragment 4 scores](fragment_4_scores.tif) · [Fragment 4 detections](fragment_4_detections.tif) · [Fragment 5 scores](fragment_5_scores.tif) · [Fragment 5 detections](fragment_5_detections.tif)
