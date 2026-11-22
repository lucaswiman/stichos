# Random patches in native scan coordinates

Use the same 35 level-zero acquisitions as the previous experiment. Sample a scroll with equal probability and draw integer anchors uniformly across all three dimensions of its published scan grid. Include all intensities and empty chunks. Reserve 48 independent validation anchors per acquisition. Exclude training anchors only if their 56-voxel storage boxes would overlap those validation boxes.

For each 2,400 updates, draw 48 fresh anchors per scroll. For every training example, choose an anchor from the current bank, add a random subvoxel offset and up to four voxels of jitter per axis, and generate a new rotation uniformly over SO(3). Reflect query centers at the grid boundary and zero-pad CT outside the acquisition. All three input planes rotate together. Continue through eight banks, for 19,200 updates at batch size 24. Record the fraction of nonempty patches and the second moment of the sampled unit normals. Split validation loss by empty and nonempty input.

Use the existing curvature and relief targets, three-plane input, and AdamW settings. The small transformer uses three blocks at width 64. The larger transformer uses six blocks at width 128. Both use seed 31 and identical sampled inputs. Evaluate checkpoints at 9,600 and 19,200 updates.

Freeze each encoder and fit a linear readout to known ink and bare locations from PHerc0814, PHerc0841 and PHerc1667. The registered labels supply only the central Cartesian coordinates. Extract features directly from the native CT box at each coordinate, averaging 12 fixed, uniformly random 3D frames independently of sheet geometry. Use the identical coordinate set, rotations and readout for each encoder. Compare with a coordinate-centered raw 3×3×3 voxel mean, random encoders of both sizes, and the previously sheet-oriented small encoder. Evaluate on PHercParis4 and separately use leave-one-scroll-out validation on the three donors. For the public-archive example use the small final model, specified independently of these scores.

The requested follow-up excludes an input only when every sampled voxel in all three planes is exactly zero, before normalization or noise. Uniformly drawing from boxes that have any nonzero CT is a shortcut for skipping guaranteed rejections. At mixed boxes the sampler redraws the position and rotation until it has a full batch of eligible patches. The original unfiltered runs serve as equal-update controls. Validate on the same unrestricted centers and angles and report loss on their nonempty subset. Use the nonzero small model for the follow-up archive example, dropping only queries at which every sampled frame is zero.

This benchmark measures ranking at annotated locations. Random queries anywhere else in the volume receive scores but have no volumetric ink labels.

To draw and score 256 fresh positions in PHerc0139 using the final small model, run the following command from the repository root. The output records the accepted positions in native z, y, x voxel coordinates, their uncalibrated ink scores, the acquisition path, and the total number of candidate positions.

```bash
.venv/bin/python code/foundation/whole_scan_ink.py sample \
  --scroll PHerc0139 --count 256 --seed 91831 \
  --output /tmp/whole_scan_ink.npz
```
