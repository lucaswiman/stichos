# Scaling fixed-depth CT pretraining

The two larger encoders reached **76,800 updates**. The 4.36M encoder had the lowest held-out CT losses. Its frozen ink readout ranked 64.6% of 39 registered Paris pairs correctly, 50.2% of the 861 historical Paris pairs, and 52.0% on the three-specimen material-matched benchmark. Ink gains varied across tests.

At 44.24M presentations, the primary 1M model ranked 62.1% of registered Paris pairs correctly, compared with 56.7% for the archived seed-31 encoder (+5.5 points [95% interval -7.4, +17.9]). On the three material-matched specimens the corresponding difference was -0.8 points [95% interval -6.4, +4.8]. These readouts used ink supervision from other scrolls.

Three transformers finished 38,400 updates each on identical examples. Each saw 1,228,800 three-plane fields, or 44,236,800 transformer token presentations. The fresh training bank covered 4,702,799,040 staged native voxels and 170,456 distinct candidate centers across 2,800 source chunks from 35 acquisitions. Rotations and repeated draws reuse tissue. Another 560 source chunks supplied validation. The old run used 700 training chunks and 16.59M presentations. [Sampling audit](coverage.json) · [Protocol](protocol.md)

Leaving each ink donor out in turn selected the **medium** encoder. Ink readouts were refit on all three donors for the transfer results. Paris supplied unlabeled CT during pretraining. All three encoders used seed 31. [Donor-only selection](selection.json)

## Pretraining and donor validation

Losses are the mean of the last four validation checks. The timed comparison charges each arm for input generation and optimizer work on the same DGX. Its duration is hardware-specific. Donor AP gives each held-out donor equal weight.

| Size | Active parameters | Curvature | Relief | Timed updates / seconds | Timed donor AP | Donor AP at 16.59M tokens | Donor AP at full budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 178,624 | 0.0180 | 0.0209 | 12,600 / 90.3 | 0.464 | 0.462 | 0.458 |
| medium | 1,007,968 | 0.0152 | 0.0186 | 10,000 / 90.8 | 0.465 | 0.463 | 0.465 |
| large | 4,360,928 | 0.0137 | 0.0168 | 8,800 / 90.5 | 0.462 | 0.462 | 0.463 |

[Curves](scaling_curve.png) · [Validation history](curve.json)

On the exact same fresh validation views, the archived seed-31 model gave curvature loss 0.0205 and relief loss 0.0229. [Reference check](reference_loss.json)

## Transfer to labeled regions

The 39-pair registered Paris result averages each region equally and both acquisitions. The older 861-pair Paris benchmark averages tiles within segments and segments equally. The three-specimen matched result uses the established pair-difference readout fitted only to donor pairs. The registered and historical Paris results use the sitewise donor logistic head. The 3-means control takes the mean of a central 3 × 3 window in each of the three normalized planes. All percentages below are pair wins.

| Model | Registered Paris | Historical Paris | Material-matched, three specimens |
|---|---:|---:|---:|
| old small | 56.7% | 47.6% | 52.9% |
| small | 59.2% | 47.3% | 52.6% |
| medium | 62.1% | 46.1% | 52.1% |
| large | 57.1% | 50.0% | 47.6% |
| three means | 58.7% | 46.8% | 54.7% |
| medium matched tokens | 60.4% | 50.0% | 53.1% |
| medium random | 68.7% | 52.7% | 53.2% |
| medium long | 55.6% | 46.8% | 53.5% |
| large long | 64.6% | 50.2% | 52.0% |

Differences use paired regional resampling for the registered test, and paired segment and tile resampling for the other benchmarks. They are conditional on these scrolls and seed. [Paired differences and 95% intervals](paired_differences.json)

## Sensitivity to random initialization

The seed-31 untrained 1M encoder scored 68.7% on the 39 registered pairs. An exploratory repeat across seven untrained initializations gave a median of 61.4% and a range of 56.7%–68.7%. Across the 861 older Paris pairs the untrained median was 50.1% (range 46.7%–52.7%). Every random encoder received the same donor-trained linear classifier fitting procedure as the trained encoder. These repeats measure initial-feature variability on fixed sites. [Results by seed](random_repeats.json)

## Longer pretraining

The 1M and 4.36M encoders continued from their optimizer checkpoints to 76,800 updates on the same sampling stream, for 2,457,600 fields and 88,473,600 spatial token presentations each. This gives the larger model about 20 presentations per trained parameter. The original donor-only architecture selection at 38,400 updates was kept fixed.

| Size | Curvature | Relief | Held-out donor AP | Registered Paris | Historical Paris | Three-specimen material match |
|---|---:|---:|---:|---:|---:|---:|
| medium | 0.0142 | 0.0173 | 0.465 | 55.6% | 46.8% | 53.5% |
| large | 0.0127 | 0.0156 | 0.462 | 64.6% | 50.2% | 52.0% |

[1M weights](extended/medium_76800.pt) · [1M readout](extended/readout_medium.npz) · [4.36M weights](extended/large_76800.pt) · [4.36M readout](extended/readout_large.npz)

## Absolute ink calls

Each count uses the archived 0.5 logistic-score cutoff. Measured gaps and near-empty fields use the same coordinates and intensity occupancy rules as the earlier specificity audit. Near-empty means >0% to 5% above the material cutoff throughout a 192 × 192 × 38.4 µm slab. Positive calls on archived surface marks provide a sensitivity comparison. [Earlier specificity audit](../paris_empty/report.md)

| Model | Raw tangent, empty | Raw tangent, near-empty | Surface stack off mesh, near-empty | Marked positives, coarse / fine scan |
|---|---:|---:|---:|---:|
| old small | 2/20 | 32/59 | 99/165 | 11/42 and 9/42 |
| small | 16/20 | 39/59 | 128/165 | 11/42 and 11/42 |
| medium | 4/20 | 39/59 | 121/165 | 9/42 and 8/42 |
| large | 4/20 | 37/59 | 97/165 | 10/42 and 8/42 |
| three means | 0/20 | 0/59 | 0/165 | 0/42 and 0/42 |
| medium matched tokens | 10/20 | 42/59 | 130/165 | 11/42 and 12/42 |
| medium random | 0/20 | 9/59 | 30/165 | 4/42 and 4/42 |
| medium long | 0/20 | 26/59 | 89/165 | 9/42 and 8/42 |
| large long | 1/20 | 33/59 | 99/165 | 12/42 and 10/42 |

## Artifacts

The size labels map to 64-wide/3-block, 128-wide/6-block, and 256-wide/7-block architectures. The 144-feature readouts and the pretrained weights are separate files. The raw model produces curvature and relief predictions until an ink readout is applied. The training archive supports resumption.

[Primary encoder](medium_38400.pt) · [Primary ink readout](readout_medium.npz) · [Selected encoder](medium_38400.pt) · [Selected ink readout](readout_medium.npz) · [Training configuration](config.json) · [Sampling and training code](../../../code/foundation/plane_scale_train.py) · [Evaluation code](../../../code/foundation/plane_scale_probe.py)

To reproduce from the repository root, use the existing project environment.

```sh
.venv/bin/python code/foundation/plane_scale_corpus.py
.venv/bin/python code/foundation/plane_scale_train.py
.venv/bin/python code/foundation/plane_scale_probe.py --prepare-gaps
.venv/bin/python code/foundation/plane_scale_probe.py
.venv/bin/python code/foundation/plane_scale_probe.py --random-controls
.venv/bin/python code/foundation/plane_scale_train.py --sizes medium large --steps 76800 --extend-from outputs/foundation/plane_scale/resume.pt --out outputs/foundation/plane_scale/extended
.venv/bin/python code/foundation/plane_scale_probe.py --length-study --out outputs/foundation/plane_scale/extended
.venv/bin/python code/foundation/plane_scale_report.py
```

For primary-model inference, start Python with `PYTHONPATH=code/foundation`. Supply `raw` as an array of shape (N, 3, 24, 24) containing CT intensities on the physical grid described in the protocol.

```python
import numpy as np
from scipy.special import expit
from paris_visible_compare import fixed3_input
from plane_depth_probe import features
from plane_scale_probe import load_net
from plane_scale_train import OUT

net = load_net('medium', OUT / 'medium_38400.pt', 'cpu')
values = features(net, fixed3_input(raw), 'legacy_joint', 'cpu', 96)
with np.load(OUT / 'readout_medium.npz') as head:
    ink_score = expit(values @ head['site_weights'] + head['site_bias'])
```
