# Raw CT pretraining for ink texture

A three-block transformer pretrained on unlabeled CT learned features that rank marked ink above nearby grooved papyrus on PHerc0139. PHerc0139 contributed CT to pretraining. All supervised examples for that detector came from PHerc0814, PHerc0841 and PHerc1667. A single frozen checkpoint and linear ink readout also transferred to two physical specimens outside both training stages. Paris 4 remains a failure case for this detector.

## What transferred

The most informative objective first ranks voxel intensities separately within each measured plane. This makes the training inputs invariant to monotone intensity rescaling within a plane. The encoder receives three parallel planes close to a local sheet interface. From partially corrupted inputs it predicts the strengths of bright and dark ridges, local curvature and fine texture variation at two spatial scales. The targets are calculated from measured CT. Pretraining uses zero ink labels. A fixed regularized logistic readout then learns from the three labeled donor scrolls, with equal weight per donor. The released detector uses the 9,600-update checkpoint. [Pretraining](../../../code/foundation/plane_ssl.py) · [Donor data and readout](../../../code/foundation/plane_rolled_donors.py) · [Weights](rolled_texture.pt)

For the following test, pair a marked ink interior with a distinct grooved marked-bare site in the same 128-pixel tile. Also require their donor-trained histogram scores to differ by at most 0.1 logit. Those scores summarize three depth planes at three spatial scales. Give tiles equal weight within a segment and segments equal weight within a specimen. Chance is 50%. Intervals resample whole segments and tiles on PHerc0139, and tiles on the two single-segment fragments. [Matching and analysis](../../../code/foundation/plane_histogram_match.py)

| Specimen | Pairs / tiles | Frozen pretrained win rate, 95% interval | Frozen random | Paired gain over random, 95% interval |
|---|---:|---:|---:|---:|
| PHerc0139 | 2,422 / 314 | **64.8%** [60.7, 68.9] | 52.7% | +12.2 points [7.2, 17.2] |
| PHerc0009B | 609 / 70 | **62.9%** [57.9, 67.9] | 51.8% | +11.1 points [5.4, 16.7] |
| PHerc0500P2 | 555 / 72 | **65.0%** [59.6, 70.3] | 53.8% | +11.2 points [4.0, 18.4] |

The frozen comparison uses identical architecture, initialization seed, intensity-rank transform, sites, donors and readout fitting. A separately trained, fully supervised two-scale baseline scored 57.5%, 64.2% and 64.4% on these histogram-matched pairs. It used the same donors and a different training recipe. [PHerc0139 scratch comparison](scratch_match_PHerc0139.json) · [PHerc0009B scratch comparison](scratch_match_PHerc0009B.json) · [PHerc0500P2 scratch comparison](scratch_match_PHerc0500P2.json)

A second pretrained seed at 19,200 updates scored **63.7%, 64.9% and 65.6%** on the same three specimens. Without the histogram caliper, the released detector scored **64.8%, 66.3% and 68.9%**. The caliper controls one donor-trained summary of local intensity distributions. Other physical differences between annotated ink and bare sites may contribute. [PHerc0139](histogram_matched.json) · [PHerc0009B](external_PHerc0009B.json) · [PHerc0500P2](external_PHerc0500P2.json)

PHerc0139 guided this final exploratory objective after an earlier frozen relief encoder and a histogram-only readout tied at roughly 63%. I specified the two external specimens, both models and the matching rule before evaluating them. Each external specimen contributes one annotated segment. The three within-specimen intervals describe uncertainty across sampled regions. A population estimate for the entire catalog would need additional labeled manuscripts. [Earlier PHerc0139 test](confirmation.md) · [Histogram diagnostic](texture_controls.json) · [External-test protocol](external.md)

### A stricter test of texture specificity

I separately matched each pair on absolute intensity, local standard deviation, generic groove response and intensity relative to the two flanking planes, all measured in the original CT. Each of the four differences had to fall within half a segment standard deviation. This reduced PHerc0139 to 690 pairs, PHerc0009B to 120 and PHerc0500P2 to 137. The released detector scored **52.3% [45.7, 58.8], 59.5% [49.9, 68.8] and 54.8% [45.1, 64.4]**, respectively. All three intervals include chance, and all paired intervals against the random encoder include zero. The models therefore demonstrate transfer of ink-associated features. Whether those features distinguish ink from papyrus with the same measured material texture remains open. [Material-matched results](material_control.json) · [Measurement code](../../../code/foundation/plane_material_control.py)

I then retrained the linear ink readouts on **10,896 donor pairs** satisfying the same four-measurement rule, with equal donor and tile weights. Leave-one-donor-out validation selected regularization. The sheet-relief encoder ranked the marked site first on **57.6% [50.8, 64.4]** of the PHerc0139 pairs, **62.1% [50.8, 73.1]** on PHerc0009B and **53.8% [43.6, 64.4]** on PHerc0500P2. The corresponding seed-matched random encoder scored 60.3%, 57.2% and 52.2%. All three paired intervals for the first relief seed versus random include zero. This follow-up used the same target regions that motivated the harder training set. [Conditional training and matched comparisons](conditional_training.json) · [Pairwise readout](../../../code/foundation/plane_conditional.py) · [Alternative detector weights](rolled_material_matched.pt)

![Matched-site transfer and held-out CT loss](transfer_and_learning.png)

## The pretraining experiments

Both the DGX Spark and the RTX machine ran distinct jobs. I sampled 24 measured level-zero chunks from each of the 35 scroll entries in the archived catalog. This yielded **840 chunks and 2,509 tissue crops**, including 2,089 training crops and 420 validation crops. Each source chunk belongs entirely to one split. Thirteen scrolls had an acquisition near 2.4 µm per voxel, and 22 contributed measurements at 7.91–9.362 µm. These are samples from every catalogued scroll, covering a small fraction of each volume. The training sampler weights scrolls equally. [Corpus builder](../../../code/foundation/plane_corpus.py) · [Inventory log](corpus.log)

The encoder uses a convolutional stem, a 6 × 6 grid of tokens, three 64-wide transformer blocks with four attention heads, and a decoder that retains finer-resolution features. Training uses AdamW, a learning rate of 0.0004 and 24 freshly oriented patches per update. At 9,600 updates, a model has seen 230,400 patch presentations, about 110 per training crop on average. Actual presentations vary because scrolls are sampled uniformly. The table gives four-check means of fixed held-chunk validation loss. The objectives have different loss units.

| Training target | What the encoder must recover | 1,200 updates | 4,800 | 9,600 | 19,200 |
|---|---|---:|---:|---:|---:|
| Adjacent planes | Two farther intensity planes from three randomly oriented input planes | .3832 | .3650 | .3608 | |
| Blind interpolation | The withheld middle plane from observations on both sides | .2045 | .1996 | .1969 | |
| Cross-plane matching | The corresponding patch among 16 on a nearby plane after a spatial shift | .7535 | .0818 | .0492 | |
| Directional texture | Four directional intensity differences at two lags on an unseen plane | .0709 | .0625 | .0605 | |
| Sheet-oriented interpolation | The missing middle plane with its normal estimated from a local 3D structure tensor | .4573 | .4490 | .4460 | |
| Sheet-oriented relief | Intensity relief, through-plane contrast and local variation in a corrupted neighborhood | .0340 | .0224 | .0181 | .0157 |
| Rank-normalized curvature | Ridge and valley strength, curvature and fine variation on a corrupted sheet patch | .0210 | .0128 | .0097 | .0078 |

I also tested fine-acquisition-only training, a double-width physical field formed by box averaging the original native chunks, two-scale readouts, independent initializations, and readouts with signed and absolute interpolation errors. I extended the four original all-scroll runs from 1,200 to 4,800 and 9,600 updates, and all four corresponding fine-only runs through 9,600. The longer relief and curvature runs reached 19,200. Held-out CT losses continued to fall. On donor-scroll development data, the curvature model's mean leave-one-scroll-out ink AP moved from 0.437 at 9,600 updates to 0.430 at 19,200, which favored the earlier checkpoint. Cross-plane matching had the sharpest loss reduction and weak ink transfer. [Initial protocol](protocol.md) · [Donor selection](locked_narrow.json) · [Curvature development results](topology_dev.json) · [Extended fine-only checks](fine_extended.log)

## Independent ink references and the Paris 4 limit

- **Optical transfer.** I fit the readout on exposed fragments 1, 2 and 6, used fragment 3 for development, and evaluated fragments 4 and 5 against registered infrared ink tracings and CT-grooved bare papyrus. The frozen two-scale relief encoder reached **0.728 and 0.751 AP**, compared with **0.598 and 0.634** for matched random features and **0.734 and 0.719** for a fully supervised scratch network. Both paired intervals comparing the frozen encoder with fully supervised scratch include zero. At a 10% grooved-papyrus false-positive rate, the frozen encoder recovered 57.8% and 64.2% of marked ink. [Results](comparison.json)
- **Does spatial arrangement matter?** For the single-scale frozen relief encoder, scrambling all lateral positions identically across depth preserves each through-plane intensity profile. I refit the readout on donors subjected to the same transformation. Optical AP fell from 0.682 to 0.537 on fragment 4 and from 0.720 to 0.638 on fragment 5. Scrambling only within 4 × 4 neighborhoods also reduced AP by 0.029 and 0.044, with both paired spatial intervals excluding zero. [Spatial controls](optical_texture_controls.json)
- **Rolled Paris 4.** The donor-selected adjacent-plane texture encoder scored **0.265 AP** on 9,760 marked native-CT sites across 71 blocks. Random features scored 0.248, supervised scratch 0.260 and the released DINOvol baseline 0.271. The paired gain over random was +0.016 [−0.027, +0.070]. Only seven blocks contained both classes. After expanding adaptation to **23,445** measured sites from ten segments on the same three donor scrolls, the final curvature encoder won **50.1%** of 861 local ink-versus-groove pairs across three Paris 4 segments. These segments use previously evaluated released marks. [Native scores and lateral controls](comparison.json) · [Expanded donors](surface_dev.json) · [Local pair test](topology_paris4.json)
- **The original Handmer frame.** Applying the three-plane curvature probe to the one available registered frame by repeating the plane gave π/σ AUROCs of **0.364/0.453**. I also refit a single-plane, two-scale readout on rolled donors and averaged features over both contrast polarities. Its π/σ AUROCs were **0.430/0.470**. Neither preparation recovered those letters. For comparison, previous project results from a detector trained directly on crackle annotations are available separately. [Original-frame checks](topology_original.json) · [Single-plane refit](single_plane.json) · [Previous crackle experiment](../extended_texture/report.md)

## Run the detector

The default checkpoint includes the frozen curvature encoder and its fitted ink readout. At inference it samples a **192 × 192 µm** neighborhood at 8 µm in-plane spacing and three depth planes centered on the query, nominally at −19.2, 0 and +19.2 µm. It produces an uncalibrated ranking score for each location. The labeled-donor and PHerc0139 tests used registered CT layer stacks. Sampling a tangent plane in a Cartesian volume is also supported. Strong local sheet curvature can make a planar patch differ from a traced layer. [Inference code](../../../code/foundation/plane_detect.py) · [Default weights](rolled_texture.pt)

From the repository root, this example uses the saved PHerc0139 tile and site coordinates.

```bash
.venv/bin/python code/foundation/plane_detect.py \
  data/plane_ink/example/ct.npy data/plane_ink/example/sites.npz \
  /tmp/scroll-ink-scores.npz --pitch 2.399 9.596 9.596
```

For a different volume, pass a three-dimensional NumPy array in z, y, x order and an NPZ containing an N × 3 array named `zyx` with zero-based voxel coordinates. On raw Cartesian CT also supply `normal_zyx` in physical directions and optionally `row_zyx` in the sheet plane. A rectified stack defaults to the positive z normal. Supply scan pitch in µm for each axis. The output contains `zyx`, `score` and `valid`. The inference replay on 36 measured sites agreed with the scoring pipeline to within 0.0004 logit. The example uses the segment closest to the overall pair score and the middle eligible mixed tile in coordinate order. On an additional native Cartesian CT box, CPU and GPU scores agreed to within 0.0003 logit on the 15 sites with valid material support. [Registered-stack replay](replay.json) · [Cartesian replay](cartesian_replay.json)

![Held-out measured CT, annotated local sites, and detector scores](rolled_example.png)

The blind-plane and latent-matching experiments were motivated by blind-spot denoising and contrastive predictive coding. The specific curvature targets and evaluation results above are from these runs. [Noise2Void](https://openaccess.thecvf.com/content_CVPR_2019/html/Krull_Noise2Void_-_Learning_Denoising_From_Single_Noisy_Images_CVPR_2019_paper.html) · [Contrastive predictive coding](https://arxiv.org/abs/1807.03748)

