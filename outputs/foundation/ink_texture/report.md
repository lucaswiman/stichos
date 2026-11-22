# Can local CT texture distinguish inked from bare papyrus?

On Paris 4, a donor-trained texture classifier reached 0.540 AUROC (95% spatial interval 0.458–0.617). Local mean brightness at five signed depths reached 0.542. The measured texture descriptors gave little evidence of a transferable ink signature at this scale.

## Marked interiors

We used the registered native CT cubes at approximately 2.4 µm voxel pitch. Every evaluated center and its eight neighboring chart labels had to be marked as the same class. For each center, a 9 × 9 sampling grid followed the registered surface, spanning approximately 19 µm between its outer sample centers. Five parallel samples along the surface normal covered offsets from −4.8 to +4.8 µm. On Paris 4 the rule retained 1,354 marked ink centers and 5,196 marked background centers. Nearby centers overlap. Six of the 71 windows supplied both kinds of interior.

We fitted fixed-regularization linear classifiers using PHerc0814, PHerc0841 and PHerc1667 only, equalizing donor and class weight and the contributions of windows within each donor class. The brightness classifier saw only the five plane means. The texture classifier used fluctuations after subtracting each plane’s mean and linear slope. Its inputs measured contrast, distribution shape, pixel differences at several separations, directional variation and cross-depth correlation. Scores were calculated independently at each center. Stroke outline, coordinates, neighboring predictions and glyph identity were excluded from the classifiers.

| Donor-trained reader | Paris 4 AUROC | w00 | w01 |
|---|---:|---:|---:|
| Five mean brightness values | 0.542 | 0.586 | 0.469 |
| Contrast and distribution of residuals | 0.536 | 0.563 | 0.505 |
| Texture, including spatial relationships | 0.540 | 0.566 | 0.508 |
| Texture and brightness together | 0.543 | 0.587 | 0.474 |
| Texture with shuffled in-plane positions | 0.548 | 0.578 | 0.508 |

The shuffled control preserved the residual values in each plane and applied the same permutation at all five depths within a patch. Its reader was also trained with shuffled patches. The intact-minus-shuffled AUROC difference was −0.008 [−0.053, +0.045]. Lateral displacement of the intact texture probe by about 614 µm gave mean AUROC 0.501. The aligned advantage was +0.039 [−0.067, +0.153]. Intervals use 500 paired whole-window resamples within windings. The sampled texture features could capture changes in papyrus or scan conditions as well as the ink deposit.

![Examples from homogeneous labels on each Paris 4 winding](interiors.png)

For each winding, the figure uses the window with the most centers of its less frequent interior class. It shows the closest eligible ink and bare-papyrus centers from that window at the registered surface, with a shared intensity scale. Example selection used the marks alone.

The limited field of view, interpolated 8-bit CT measurements and uncertainty in the registered surface constrain the conclusion. Texture over a larger footprint or a displaced material layer remains a separate question. [Full scores and donor holdouts](results.json) · [Analysis code](../../../code/foundation/ink_texture.py)
