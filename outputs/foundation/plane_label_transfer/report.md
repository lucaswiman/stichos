# Does the frozen CT encoder transfer across ink references?

The encoder pretrained on 35 raw CT scans carries an ink-associated signal that transfers from rolled-scroll labels to infrared-traced exposed fragments. Switching to optical supervision improved ranking on exposed papyrus. The same switch gave little improvement on ink versus material-matched bare papyrus inside the rolls.

## Fixed encoder and crossed label sources

Freeze the three-plane, physical-spacing channel encoder at 19,200 updates, use the same 144 features, and fit sitewise logistic readouts separately on rolled or optical donors. Repeat with seed-matched untrained encoders. The rolled readout trains on 23,445 sites from PHerc0814, PHerc0841 and PHerc1667. The optical readout trains on 25,500 sites from fragments 1, 2 and 6, weighting the two physical manuscripts equally. Fragment 5 is from PHerc1667, so its rolled-trained readout excludes all PHerc1667 training sites. Both domains use 24 × 24 CT patches at 8 µm laterally and flanks nominally 19.2 µm from center (19.44 µm on the optical fragments). No target labels enter readout fitting. The benchmarks have been used in earlier experiments.

| Evaluation | Rolled donor labels | Optical donor labels | Rolled labels, random encoder | Optical labels, random encoder |
|---|---:|---:|---:|---:|
| Exposed fragment 4, average precision | .613 | .720 | .441 | .538 |
| Exposed fragment 5, average precision | .557 | .737 | .485 | .638 |
| Three rolled specimens, four-measurement matched wins | 54.8% | 55.3% | 53.9% | 53.8% |
| Three rolled specimens, histogram-matched wins | 65.5% | 63.5% | 55.2% | 53.9% |
| Paris 4, hard-pair wins | 48.9% | 44.3% | 47.9% | 44.2% |

The optical-minus-rolled readout AP differences on fragments 4 and 5 were +.106 [.078, .135] and +.180 [.151, .211]. The same contrast on the four-measurement rolled pairs was +0.5 percentage points [−5.1, +5.6]. Scores average the two seeds. Intervals use paired spatial resampling conditional on the sampled specimens. Rolled pair scores weight tiles within segments and segments within specimens. Here the same sitewise fitting rule is used in both domains. The previous depth report separately fitted a pairwise readout on the strict donor pairs. Acquisition, surrounding material, donor sampling and annotation provenance also differ between the optical and rolled settings. [Scores](results.json) · [Analysis](../../../code/foundation/plane_label_transfer.py)

## Resolution at identical physical locations

**Rolled Paris 4.** Compare the native 2.4 µm Cartesian voxels with 2× and 4× box-averaged versions of the same acquisition. Use identical 28.8 µm cubical fields of view and nine local intensity and gradient measurements, then fit the same linear pairwise readout separately at each resolution. The reference is the public 3D ink model's soft output on a 9.6 µm grid. Pair high-score voxels (at least 205/255) with low-score voxels (at most 20/255) in the same cube, 28.8–76.8 µm away and within two coarse CT intensity units. Train on 6,159 pairs from 151 cubes. Test on a separate slab with a 153.6 µm minimum axial gap, 1,482 pairs from 35 cubes. Each test cube contributes equal weight.

| CT pitch | Aligned wins | Wins after moving both patches ±76.8 µm laterally |
|---|---:|---:|
| 2.4 µm | 83.5% | 45.9% |
| 4.8 µm | 82.6% | 45.5% |
| 9.6 µm | 80.4% | 45.2% |

The native-minus-coarse difference was +3.1 points [1.2, 5.2] under paired resampling of the 35 cubes. These comparisons measure agreement with a CT-derived prediction in deposit-enriched regions. They cannot establish accuracy on independently identified ink. The paper reports directly visible deposits in favorable Paris 4 regions. [Measurements](deposit_resolution.json) · [Sampling and scoring](../../../code/foundation/deposit_resolution.py) · [Published CT study](https://arxiv.org/abs/2606.29085)

**Infrared-traced exposed fragments.** Independently compare native 3.24 µm TIFF data to 2× and 3× in-plane binning, keeping the same three measured depths, locations and 194.4 µm lateral field. Fit the same local intensity and gradient descriptors at three spatial scales to the same optical donors. Each held-out fragment supplies 8,500 sites. These handcrafted readouts are a sampling diagnostic separate from the transformer.

| CT pitch | Fragment 4 AP | Fragment 5 AP |
|---|---:|---:|
| 3.24 µm | .584 | .644 |
| 6.48 µm | .581 | .657 |
| 9.72 µm | .590 | .665 |

Native-minus-coarse AP was −.006 [−.016, .003] and −.021 [−.038, −.001]. Finer sampling helped recover the rolled model's deposit scores, while these simple optical-fragment measurements gave comparable or better results after binning. [Measurements](optical_resolution.json) · [Analysis](../../../code/foundation/optical_resolution.py)
