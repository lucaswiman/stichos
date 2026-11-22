# LetterSeg activation probe and causal patches

Frozen fold A activations identified the archived high-learning-rate adaptations on a held-out winding. A single input-texture statistic was at least as effective. The activation probe ranked the raw normal-order map ahead of its ordinary reversed-order control less often than the existing letter score on both validation surfaces. The peak-level check was too sparse to establish whether the activations identify individual unsupported detections.

## Held-out frame comparisons

Each cell counts registered frames where the raw normal-order Argus map ranked ahead of the indicated alternative. Each map contributed all nonoverlapping 1024 px frames with at least 90% geometry support. Pairs are matched by spatial location. The test made no cuts or matches by letter score, so the 19 comparisons include both high- and low-scoring frames. “Contrast + intact strength” and “d2 + scores” assess whether activations add to a comparator given the same score inputs.

| Alternative map | Original LetterSeg contrast | Contrast + intact strength | Input texture | Scores + texture | d2 + scores |
|---|---:|---:|---:|---:|---:|
| w062 raw Argus, reversed | 11/19 | 6/19 | 10/19 | 11/19 | 10/19 |
| w062 extend step 50 | 4/19 | 15/19 | 19/19 | 19/19 | 19/19 |
| w062 null-trained step 50 | 5/19 | 14/19 | 19/19 | 19/19 | 19/19 |
| w062 extend step 150 | 8/19 | 10/19 | 19/19 | 19/19 | 18/19 |
| w062 extend step 150, reversed | 7/19 | 12/19 | 19/19 | 18/19 | 18/19 |
| PHerc. 0841 raw Argus, reversed | 9/10 | 1/10 | 5/10 | 4/10 | 7/10 |

The original score is the intact top-40 centre probability mean minus the mean of 31 rearrangements, averaged over left–right reflections. The activation readout hooks the last shared decoder block `d2`, which feeds the centre and letter-class heads. At the intact view's 40 highest-scoring locations, it averages each of the 64 channels after subtracting that channel's spatial mean. It averages the features over both views. Texture is the mean absolute nearest-neighbour difference of the soft-ranked input. “Scores + texture” also includes mean intact negative log probability for the centre head. A paired logistic regression with fixed L2 regularization fits each learned comparator, using 37 w058/w060 frames and only the raw normal-order map and two step-50 candidates. The certainty masks and all reversed controls are unused by the frame probes.

The paired ranking can learn the identity of the archived adaptations. w062 was held out of the probe fit and the original adaptation, but informed historical checkpoint selection. PHerc. 0841 supplies a cross-scroll test of ordinary reversed maps. The probe has only one archived optimizer family to learn from and these registered comparisons do not furnish a threshold for standalone maps. The adapted normal-order maps have some real ink. Their poorer precision was measured only in the labelled [certainty-mask stress test](adaptation_stress.md).

## Causal centre-head patching

Swap the spatial activation maps of the eight `d2` channels with the largest absolute standardized probe coefficients between registered raw and alternative views. Run the unchanged centre head and keep the shuffled reference fixed. Values below are mean changes in the intact top-40 probability on w062, so positive values increase the original letter score. The interval consists of the 5th and 95th percentiles among 48 seeded groups of eight other channels, using the same spatial patching operation.

| w062 alternative | Raw channels into alternative | Other channel groups | Alternative channels into raw |
|---|---:|---:|---:|
| Raw Argus, reversed | +0.110 | −0.078 to +0.037 | +0.090 |
| Extend step 50 | +0.046 | −0.074 to +0.015 | +0.009 |
| Null-trained step 50 | +0.072 | −0.059 to +0.017 | −0.000 |
| Extend step 150 | +0.090 | −0.095 to +0.036 | +0.016 |
| Extend step 150, reversed | +0.113 | −0.081 to +0.041 | +0.030 |

For step 150 reversed, the selected patch was larger in absolute effect than all 48 random groups in the raw-to-alternative direction and ranked 14/49 in the other direction. Patching the same channels also raises the score of the unadapted reversed map. The directions show causal influence on the centre score, with no consistent reduction in score from inserting the putative garbage channels into intact raw activations. Swaps can create combinations the network never saw during training, and the random groups control the channel count rather than the intervention amplitude.

## Individual peaks

For a separate exploratory check, fit the frame probe on w058 only and use its `d2` direction as a single feature at each centre peak. Calibrate confidence plus that feature on w058. On w060, compare against raw centre confidence within each map family. Consider 5 × 5 nonmaximum-suppressed peaks with probability at least 0.5 and an 81 × 81 px native window with at least 80% certainty-mask coverage. In the covered pixels, ink coverage of at least 10% counts as stroke support and at most 2% as no local support. This check measures local evidence of strokes around a peak. Ink labels alone cannot validate its letter identity or establish that the peak is at the centre of a genuine glyph.

| w060 map | Supported / unsupported views | Centre confidence AUROC | Confidence + d2 AUROC |
|---|---:|---:|---:|
| Raw Argus | 3 / 2 | 0.500 | 0.667 |
| Raw Argus, reversed | 0 / 2 | — | — |
| Extend step 50 | 21 / 1 | 0.143 | 0.190 |
| Null-trained step 50 | 6 / 1 | 0.833 | 0.667 |

The w058 fit used 37 supported and 7 unsupported detections. The counts pool both mirror views, which can duplicate detections. We report the resulting small samples because relaxing the coverage or confidence cutoffs after seeing the data would change which peaks count as confidently evaluated. Each reported w060 AUROC has at most two unsupported detections. None of these comparisons establishes a reliable peak-level gain.

## Reproduce

The illustrated w062 frame at x = 256, y = 1536 had the largest increase in letter contrast between raw normal-order Argus (−0.065) and the step-150 reversed adaptation (+0.074). The middle column plots the mirror-averaged letter-centre probabilities. Each right-hand panel shows the change after replacing the selected eight channels with those from the other rendition at the same coordinates. This frame was selected to illustrate a failure. The table above includes all 19. [Held-out frame and activation maps](letterseg_interpret_example.png)

```sh
.venv/bin/python -I code/depthscan/letterseg_interpret.py
.venv/bin/python -I code/depthscan/letterseg_interpret_figure.py
```

Uses the existing cached maps and `outputs/letterseg/foldA.pt`. Run with `--device cpu` for CPU execution. The maximum absolute difference from the archived CPU letter contrast was 0.000192 across 262 compared winding/frame/map rows. [Per-frame rankings and patch results](letterseg_interpret.json) include the selected channel indices and both intervention directions.
