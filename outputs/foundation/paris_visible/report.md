# Does the raw-CT transformer recognize visible ink on Paris 4?

The frozen pretrained transformer ranked archived ink marks better than a matched random encoder when both received a Paris-trained readout. Across the two scans it won 68.8% of the comparisons, versus 56.0% for random weights. The stronger claim, that it recognizes the material texture of ink on a scroll that supplied no ink supervision, remains open. Two machine readers agreed on one deposit candidate in the first scan. Both readers of the finer scan found that candidate ambiguous.

## Two acquisitions of the same papyrus

The experiment uses the banner segment 20230702185753 of PHerc. Paris 4. The production acquisition was taken on March 11, 2026 at 78 keV with 2.400 µm voxels. A second acquisition on March 15 used 78 keV and 1.129 µm voxels. The CT inputs came from their Cartesian scan volumes, sampled in a local frame tangent to the sheet. The surface mesh locates the tissue and orients the patches. The transformer saw a different, unlabeled Paris 4 acquisition at 137 keV during its 35-scan pretraining. The frozen donor readout received ink supervision from PHerc0814, PHerc0841 and PHerc1667. [Readout and corpus audit](visual_case/case.json)

We proposed 42 pairs in seven chart regions from inside the archived ink marks and from nearby supervised papyrus with strong grooves. Each region spans about 1.84 mm per side. The proposal used a classical CT groove measurement for the comparison sites. The machine readers saw shuffled site IDs and raw images, with the archived key and trained detector scores withheld. One reader excluded the first ten IDs after seeing their archived class during provenance research. This is an enriched sample of marked areas and difficult alternatives. It cannot estimate the prevalence of ink. [Coarse reader protocol](read_protocol.md) · [Candidate generation](../../../code/foundation/paris_visible_review.py)

The nominal acquisition transform was refined from nearby CT material. Of the 84 sites, 81 passed registration. The median, over those sites, of the 90th-percentile residual in held-out local registration blocks was 2.33 µm. Three sites exceeded the 6 µm threshold. Median CT correlation at the aligned sites was 0.950 and fell to 0.534 and 0.521 after moving the fine scan by −32 and +32 µm. These checks support a comparison of the same physical features. [Registration measurements](registration.json) · [Calibration against the published surface stack](layer_calibration.json)

## What the independent readings could establish

Among 71 eligible registered sites, the two coarse-scan readers agreed on one deposit candidate and 21 visibly bare locations. No original pair had both a concordant deposit and a concordant bare grade. The closest same-region concordant bare location to the candidate, s065, was s039, 792 µm away along the chart. Both frozen donor seeds ranked s065 higher than s039 in both acquisitions. The local supervised detector also did so at both resolutions. [Case scores](visual_case/case.md)

The finer acquisition reproduced the bright, cracked structure at s065. In orthogonal sections its brightness extended through a papyrus lamina, leaving the identity of a separate coating uncertain. Both fine-scan readers abstained there and graded s039 bare. Across the 71 fine-scan sites, one reader proposed two other deposits and the other proposed none. They jointly graded 18 sites visibly bare. One of these readers also read the coarse scan, and the other built the registration. Neither used detector outputs or archived class assignments for those fine-scan sites. [Matched raw CT](visual_case/registered_case.png) · [Wide-depth fine view of s065](../../../data/paris_visible/fine_review/sites/s065.png) · [Reader agreement](reader_agreement.json)

Sixteen locations received a bare grade from both readers on each scan. Seven of the sixteen carried an archived positive surface mark. A surface mark can cover a stroke whose ink has no separable bright deposit in these views. Conversely, cracks and bright edges occur in the substrate. The discrepancy measures how differently the two references define the target. The published study's expert-clicked exemplars would help anchor that distinction. Its public arrays contain embeddings without voxel coordinates, and the published figures give no registered crop origins. [Reference provenance](reference.md) · [Published CT study](https://arxiv.org/html/2606.29085v1)

## What transferred across scans

Thirty-nine archived-mark pairs survived registration. Each Paris-trained model learned from six regions in one acquisition and ranked the seventh region in the other acquisition. We repeated this in both directions. A win means the marked site scored above its paired grooved comparison. A random ordering wins 50% of these forced pairs. Each region receives equal weight. The intervals below resample the seven entire regions and describe uncertainty within this specimen. [Full scores, per-direction results and intervals](published/compare_results.md)

| Detector on the same 192 µm fields, with 8 µm lateral binning | Cross-scan pair wins | 95% region bootstrap interval |
|---|---:|---:|
| Nonlinear model trained on Paris CT texture and spatial features | 70.8% | 61.9–78.6% |
| Frozen pretrained transformer with a Paris-trained linear readout | 68.8% | 56.2–81.0% |
| Simple texture measurements with a Paris-trained linear readout | 60.2% | 47.4–71.4% |
| Frozen pretrained transformer with the donor-scroll readout | 57.6% | 42.9–71.3% |
| Frozen random transformer with a Paris-trained linear readout | 56.0% | 39.8–69.3% |

Pretraining added 12.8 percentage points over random initialization with the same Paris fitting rule. The paired bootstrap interval was +0.9 to +27.4 points. An exact two-sided region sign-flip sensitivity check gave p = 0.125, reflecting the limited number of spatial replicates. The locally adapted encoder scored 67.6% when tested on the fine scan and 70.0% in the reverse direction. The frozen donor result has wide uncertainty and its interval includes 50%. [Per-region data and paired contrasts](published/compare_results.json) · [Sign-flip calculation](aperture.json)

## Resolution and location of the signal

The nonlinear detector trained and tested on true native-spacing views scored 65.2% across the two directions. Binning both acquisitions to 8 µm on the same 192 µm field gave 70.8%. The native-minus-binned difference was −5.6 points, with a paired interval of −12.4 to +1.8. The fixed-size transformer used 24 × 24 inputs at three depths, −19.2, 0 and +19.2 µm. Its point-sampling sensitivity check retained the same 8 µm lattice while omitting area averaging. This design tested full native lateral detail only with the handcrafted local detectors. [Resolution methods and results](published/compare_results.md)

The ±32 µm shifts gave mixed changes in archived-label rankings, including increases in some directions. Those shifts preserve most of a 192 µm field. A follow-up fit gave the same nonlinear classifier access to only a 64 µm central square, or to an equally sized, disjoint corner square centered 90.5 µm away. Every crop was cut before normalization, filtering and fitting. The central square scored 57.9%, the four individual corners averaged 56.0%, and the full field scored 70.8%. The center-minus-corner difference was +1.9 points with an interval of −6.1 to +10.1. The larger field carries predictive information. These measurements leave its origin in ink, surrounding papyrus or a broader stroke-associated pattern unresolved. [Disjoint-crop results](aperture.json) · [Analysis](../../../code/foundation/paris_visible_aperture.py)

The next discriminating test needs physical references in several regions. One route is to recover the original expert-clicked voxel coordinates and commission paired bare-groove marks. Another is to have a papyrus CT expert mark deposits and bare faces directly in wider 3D fields, before revealing any model output. The registered images here provide review material. With those references, keep the donor-trained readout fixed, hold out entire marked regions and compare transferred rankings against the locally trained readout.

## Reproduction

From the repository root, the commands below use the existing project environment, cached Paris CT sources, mesh, surface labels and two archived transformer checkpoints. The visual grade JSON files preserve the machine readings as entered. The reader audit recomputes their agreement.

```sh
.venv/bin/python code/foundation/paris_visible_review.py
.venv/bin/python code/foundation/paris_visible_align.py
.venv/bin/python code/foundation/paris_visible_fine_review.py
.venv/bin/python code/foundation/paris_visible_review.py --audit-readers
.venv/bin/python code/foundation/paris_visible_compare.py
.venv/bin/python code/foundation/paris_visible_case.py
.venv/bin/python code/foundation/paris_visible_aperture.py
.venv/bin/python code/foundation/paris_visible_case_figure.py
```
