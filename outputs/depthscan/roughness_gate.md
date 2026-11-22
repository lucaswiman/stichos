# Frozen roughness cutoff on archived ink predictions

A roughness veto calibrated on two high-learning-rate Argus adaptations rejected all eight OCR-positive frames from the high-learning-rate reversed extend checkpoint on held-out w062. Ordinary reversed Argus frames and several other reversed checkpoints still passed. The cutoff also rejected some independent-detector frames with good stroke-label agreement. These results support a warning for the archived texture failure, with limited transfer across checkpoints, detector families, and image scale.

## Calibration

Use a geometry-only, nonoverlapping 1024 px grid with at least 90% valid coverage. Average-pool each frame to 192 px, apply LetterSeg's soft rank, then average the absolute horizontal and vertical nearest-neighbour differences. Compute LetterSeg contrast from the intact top-40 centre confidence and the first seven archived arrangements, averaged over both mirror views. Seven rearrangements kept the CPU run bounded. The rates below are for this seven-rearrangement scorer.

Fit two scalar cutoffs on the 37 w058 and w060 locations, using balanced accuracy and breaking ties in favour of higher calibration specificity. For roughness use raw Argus versus the two high-learning-rate step-50 maps, `extend1_050` and `null0_050`. Learn the direction. For LetterSeg use raw Argus versus physically reversed raw Argus and fix the direction to higher contrast. No pixel labels enter either calibration. The frozen passes are **roughness ≤ 0.0237841** and **LetterSeg contrast ≥ 0.0267654**. The development balanced accuracies were 98.65% and 58.11%, respectively, on their different comparison sets. The combined pass requires both.

## Held-out pass counts

All w062 rows use the same 19 locations. PHerc. 0841 rows use 10 locations. “Hard reverse” denotes a physically reversed map that passed the LetterSeg threshold and scored at least as high as the registered normal-order raw Argus frame. Other adapted normal-order rows may contain genuine ink. The independent detector rows measure the effect of the rule on a different output family.

| Surface and map | LetterSeg | Roughness | Both | Hard reverse, both / eligible |
|---|---:|---:|---:|---:|
| w062 raw Argus | 5 | 19 | 5 | |
| w062 raw Argus, reversed | 6 | 19 | 6 | 4/4 |
| w062 Tequila | 2 | 0 | 0 | |
| w062 Ink9um | 7 | 3 | 2 | |
| w062 extend step 50 | 14 | 0 | 0 | |
| w062 extend step 100 | 8 | 19 | 8 | |
| w062 extend step 150 | 14 | 2 | 2 | |
| w062 extend step 150, reversed | 8 | 2 | 0 | 0/8 |
| w062 null-trained step 50 | 12 | 0 | 0 | |
| w062 null-trained step 150, reversed | 5 | 18 | 4 | 3/4 |
| w062 reinforce step 150, reversed | 8 | 6 | 2 | 0/6 |
| w062 low-LR extend step 150, reversed | 10 | 13 | 6 | 6/8 |
| w062 low-LR null-trained step 150, reversed | 6 | 5 | 1 | 1/4 |
| w062 low-LR reinforce step 150, reversed | 9 | 13 | 5 | 5/8 |
| w062 archived `pcextend_150_rev` | 9 | 1 | 0 | 0/8 |
| PHerc. 0841 raw Argus | 8 | 10 | 8 | |
| PHerc. 0841 raw Argus, reversed | 2 | 10 | 2 | 1/1 |
| PHerc. 0841 reduced fine-scan Argus, up | 7 | 10 | 7 | |
| PHerc. 0841 reduced fine-scan Argus, down | 2 | 10 | 2 | 1/1 |
| PHerc. 0841 Tequila | 3 | 0 | 0 | |
| PHerc. 0841 Ink9um | 5 | 5 | 3 | |

The extend, null-trained, and reinforce rows with no learning-rate qualifier use the archived 10⁻³ optimizer runs. Low-LR denotes the 10⁻⁴ runs. w062 was held out of optimization and informed historical checkpoint selection. The two step-50 arms and step-150 extend pair overlap the earlier probe experiment. Here the endpoint is an absolute threshold fixed on other windings, and the new transfer controls expose its failure cases.

Among w062 OCR passes within ±0.03 of the same-location raw score, the veto rejected 2/2 high-LR reversed extend frames, retained 2/2 raw reversed frames, and retained 2/2 late high-LR null-trained reversed frames. The JSON lists this stratum and all tested arms. For scale of sampling uncertainty, 0/8 gives an illustrative 95% Wilson interval of 0–32%, 6/19 gives 15–54%, and 19/19 gives 83–100%. Spatial dependence and repeated use of the same locations across arms make these frame-binomial intervals descriptive. The generalization units are the windings and detector families, with one w062 and one cross-scroll site.

## Certainty-mask check

Evaluate AP only in patches with at least 1% labelled coverage and at least 256 pixels of each class. This yields four w058, seven w060, and five PHerc. 0841 locations. Fit the cutoffs for each labelled PHerc. 1447 winding on the other winding. Use the original two-winding fit for PHerc. 0841. “Good” refers to AP ≥ 0.60 inside the certainty mask. “Degraded” means AP at least 0.05 below raw Argus at the same location. These tests can overlap when raw Argus is stronger.

- The two high-LR step-50 arms on labelled PHerc. 1447 yielded 21 degraded crop/arm examples. LetterSeg accepted 16, roughness accepted zero, and neither passed the combined gate.
- For the five low-LR labelled map arms on PHerc. 1447, 37 crop/arm examples had AP ≥ 0.60. LetterSeg accepted 17, roughness accepted 13, and the combined gate accepted 5. The extra rejects include frames with strong local stroke agreement.
- On PHerc. 0841 the combined gate retained all four OCR-positive good raw Argus examples and all four OCR-positive good fine-up examples. Tequila's only OCR-positive good example was rejected, as was one of two such Ink9um examples.
- The separately fitted roughness cutoffs were 0.02005 and 0.02378. Each had perfect balanced accuracy on its own winding for the original recipe distinction. Both the change in operating point and the limited labelled footprint constrain transfer claims. AP measures agreement with the available stroke targets inside their annotated region.

Counts across arms reuse the same few labelled locations. Yield and annotation quality outside the certainty masks remain unmeasured.

## Preprocessing sensitivity

On every third eligible location, stress seven w062 raw/reversed-extend pairs and four PHerc. 0841 raw frames. Positive affine intensity changes, gamma of 0.5 or 2, Gaussian blur of 2–8 native pixels, 2× and 4× downsample/upsample, antialiased bilinear pooling, and a 0.8 working-pixel Gaussian blur caused zero changes to roughness decisions in this subset. For the reversed adapted map, the strongest native blur reduced median roughness by 0.00441 without flipping a decision. The central 4/3 zoom changed apparent scale and removed the frame border. It reduced median roughness by 0.00863 for the reversed extend map and moved four of seven previously roughness-rejected frames below the cutoff. The combined score still rejected all seven zoomed reverse examples in this sample. The zoom result limits interpretation of total variation as a detector-independent quantity.

## Reproduce

```sh
.venv/bin/python -I code/depthscan/roughness_gate.py
```

The script uses the cached maps and frozen fold A weights on CPU. [Per-frame data, all pass counts and uncertainty intervals](roughness_gate.json).
