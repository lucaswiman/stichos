# Does locating the papyrus in raw CT improve ink detection?

The transformer found well-separated gaps between sheets in held-out Paris 4 CT. It had much more difficulty locating the writing face. Requiring surface confidence lowered the existing crackle detector’s ability to distinguish marked ink from nearby grooves on the original scroll.

## Geometry in the original CT

I used the harmonized manual annotations that give each papyrus sheet its own ID. A positive gap had to lie between two different IDs along a scan axis, with at most 32 voxels between the walls and more than two face-connected steps to labeled material. The other supervised classes were labeled sheet interior and labeled sheet boundary. The loss ignored ambiguous space. Evaluation required a nonzero CT measurement. The reference describes selected inter-sheet spaces and leaves fused layers, narrow gaps and incompletely traced material unresolved. [Publisher’s description](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumetric-instance-labels/README.txt) · [Primary protocol](protocol.md)

Of 59 selected 256³ cubes, 54 had matching position and orientation metadata. I used 28 cubes for training, six for validation and 20 from distant axial slices for testing. Each cube supplied 48 disjoint 36³ crops. A 3D convolutional tokenizer, two transformer blocks with four heads each and a dense decoder predicted the three classes. I trained two seeds, one on each machine, for 1,200 updates apiece and averaged their scores. I set detection thresholds on the validation cubes at a nominal 5% sheet false-positive rate. [Splits](usable.json) · [Architecture](../../../code/foundation/raw_sheet_model.py)

| Held-out gap test | Transformer | Local brightness alone |
|---|---:|---:|
| Gap recall | 99.83% | 99.20% |
| Sheet voxels called gaps | 1.43% | 2.40% |
| Gap AUROC | 0.99990 | 0.99914 |
| Gap ranked above a sheet voxel of identical brightness in the same crop | 98.23% | 50% with ties |

The scores give each test cube equal weight. There were 240,841 measured gap sites and 1,991 brightness-matched comparisons. The cube-bootstrap 95% interval on the matched comparison was 97.20–99.10%. Gap brightness spanned 50, 78 and 105 at the 10th, 50th and 90th percentiles on the working 8-bit scale. The model also recovered the annotated sheet boundary at 0.856 average precision (AP), with a boundary prevalence of 0.155. [Scores by cube, controls and intervals](geometry.json)

## Locating the side that can carry ink

As a follow-up, I added a writing-face output and retained the original gap supervision. Its labels came from proofread voxelized recto meshes. I used 24 Scroll 4 and 10 Scroll 5 training cubes, ten donor validation cubes and 20 Paris 4 writing-face test cubes. An additional 600-update run included writing-face labels from 16 Paris 4 cubes below the test band. Neither variant saw Paris 4 ink labels in training. Scroll 1 had already supplied general sheet geometry to both models. The writing-face reference has finite thickness and inherits the coverage of its source meshes. [Dataset and proofreading method](https://dl.ash2txt.org/datasets/seg-derived-recto-surfaces/readme.md) · [Donor split](recto_split.json) · [Additional geometry split](adapt_recto_split.json)

| Source of writing-face supervision | Writing-face AP | Writing-face AUROC | Recall at donor-selected threshold | Gap AUROC |
|---|---:|---:|---:|---:|
| Scrolls 4 and 5 | 0.237 | 0.614 | 9.3% | 0.99988 |
| Scrolls 4, 5 and a separate band of Paris 4 | 0.250 | 0.626 | 11.1% | 0.99991 |

Average writing-face prevalence was 0.179. The achieved writing-face false-positive rates were 5.8% and 6.0%. The model can follow many sheet boundaries while remaining uncertain which surface is the recto. [Donor writing-face scores](faces.json) · [Scores with additional Paris 4 geometry](adapt_faces.json)

![Two held-out Paris 4 sections showing CT, structural reference and model score. The first shows inter-sheet gaps and the second shows the writing face.](geometry_examples.jpg)

Both examples use the model with extra target geometry. Each shows a 144 × 144 voxel central section selected by reference coverage. Gray in the top reference marks ignored space. [Example coordinates](example_sites.json)

## Ink at registered surface sites

I fit a separate ink readout to marks on 78 windows from PHerc0814, PHerc0841 and PHerc1667. Inputs were 120³ Cartesian CT cubes at approximately 2.4 µm per voxel. The frozen geometry model saw the same volume at approximately 8 µm per voxel. At each registered mesh site I sampled the native texture and learned features at seven depths, 8 µm apart, from −24 to +24 µm along the surface normal. Surface confidence weighted the features for the conditional ink readout. Multiplying its output by surface support gave the joint score. A native texture readout with a fixed depth prior supplied the baseline. These outputs are ranking scores evaluated on the target. [Ink fitting and controls](../../../code/foundation/raw_sheet_ink.py) · [Native CT and mesh registration](../paris_transfer/results.md)

I scored 9,760 marked sites across 71 Paris 4 windows from two windings. Ink prevalence was 0.209. The first comparison was specified before scoring. The writing-face variants were follow-ups on the same endpoint. Each run exported predictions before reading target ink marks for scoring. Intervals below resample whole windows within winding. [Baseline prediction record](ink_lock.json) · [Writing-face record](recto_ink_lock.json) · [Additional geometry record](adapt_recto_ink_lock.json)

| Ink score | Pooled AP | Change from native texture, paired 95% interval |
|---|---:|---:|
| Native CT texture alone | 0.243 | Reference |
| Conditional ink × sheet-boundary support | 0.253 | +0.010 [−0.076, +0.103] |
| Conditional ink × writing-face support | 0.232 | −0.012 [−0.066, +0.041] |
| Conditional ink × writing-face support after additional Paris 4 geometry | 0.227 | −0.016 [−0.071, +0.034] |

The boundary support alone reached 0.250 AP. The ink readout conditional on that boundary alone reached 0.211. The joint score reached 0.358 on winding 00 and 0.177 on winding 01. Its pooled AP fell to 0.204 with laterally displaced CT, a change whose spatial interval included zero. The target marks come from annotations of the unopened scroll. [Primary scores and displaced controls](ink.json) · [Writing-face scores](recto_ink.json) · [Additional target geometry scores](adapt_recto_ink.json)

## Direct check on the established crackle detector

I also applied each geometry score to the existing single-plane texture reader on its original Paris 4 test sites. This follow-up uses 409 matched ink-versus-grooved-papyrus comparisons in eight regions. The ink and groove sites in every pair had valid CT and mesh support. Geometry came from the Cartesian 9.6 µm CT pyramid level, resampled to the encoder’s 8 µm grid. Each row gives the region-averaged fraction of pairs in which marked ink outranked a groove. Intervals for the changes resample whole regions.

| Score | Ink ranked above groove | Difference from crackle alone, percentage points |
|---|---:|---:|
| Existing crackle detector | 70.3% | Reference |
| Crackle × sheet-boundary support | 61.6% | −8.7 [−13.1, −3.9] |
| Crackle × writing-face support | 62.8% | −7.5 [−13.3, −0.9] |
| Crackle × writing-face support after additional target geometry | 62.5% | −7.8 [−13.1, −2.2] |
| Sheet-boundary support alone | 50.3% | −20.0 [−31.8, −7.2] |

Both sides of these comparisons were already sampled on a papyrus sheet. Confidence that the sheet is visible adds little information about which patch carries the ink texture, and the writing-face model can assign low confidence to a valid ink site. I would keep the direct crackle ranking for registered surfaces. A separate use for the geometry model is to adjust the depth used to sample a texture patch. That hypothesis needs evaluation against fixed-depth sampling on fresh regions. [All eight regions and comparisons](crackle_gate.json) · [Crackle model and original benchmark](../ink_generalization/report.md)

## Reproduce and run inference

Run from the repository root with a CUDA-enabled project environment. The native ink and crackle assays reuse their existing registered datasets and detector checkpoints. Both seed weights are needed for inference. The geometry data cache can be redirected with `RAW_SHEET_DATA`. [Geometry data preparation](../../../code/foundation/raw_sheet_data.py) · [Writing-face preparation](../../../code/foundation/raw_sheet_recto_data.py) · [Native ink cohort preparation](../../../code/foundation/paris_transfer_data.py)

```sh
p=.venv/bin/python
src=code/foundation
$p $src/raw_sheet_data.py
$p $src/raw_sheet_recto_data.py
$p $src/raw_sheet_recto_data.py --target-geometry
for seed in 38 81
do
  $p $src/raw_sheet_model.py "$seed"
  $p $src/raw_sheet_recto.py "$seed"
  $p $src/raw_sheet_recto.py "$seed" --target-geometry --steps 600
done
for flags in '' --recto --target-geometry
do
  $p $src/raw_sheet_ink.py $flags
  $p $src/raw_sheet_score.py $flags
done
$p $src/raw_sheet_faces_score.py
$p $src/raw_sheet_faces_score.py --target-geometry
$p $src/raw_sheet_crackle.py
$p $src/raw_sheet_figure.py
```

For a new 120³ raw CT cube at 2.4 µm with a registered mesh, provide a ZYX NumPy array and an NPZ with `center_zyx` and `normal_zyx` arrays of shape H × W × 3. Centers are expressed in local cube voxel coordinates. Output contains two 36³ score volumes, conditional and joint ink maps on the mesh, surface support and a site-validity mask. [Predictor](../../../code/foundation/raw_sheet_predict.py) · [Boundary checkpoint, seed 38](surface_38.pt) · [Boundary checkpoint, seed 81](surface_81.pt) · [Ink readouts](ink_readouts.json)

```sh
.venv/bin/python code/foundation/raw_sheet_predict.py cube.npy mesh.npz scores.npz --variant boundary
```

