# Paris 4 paired-acquisition CT distillation

The supervised transfer manifest and its donor-only label budgets are fixed by the common foundation experiment. The self-supervised student sees only Paris 4 training cubes. The two acquisitions are the specimen's 137 keV scan (20260323153942, 9.6 µm grids) and 78 keV scan (20260411134726, 4.8 µm grids). The catalogue transform followed by a local translation estimate aligns them. The registration records agreement on a disjoint slab for each cube. Validation reserves the highest-z fifth of accepted paired cube centers and removes any lower-z training center within 64 coarse voxels of that boundary.

A frozen published DINOvol encoder maps each registered 96³ fine volume to a 12³ token grid. Sixteen whitened PCA coordinates are fit exclusively on training-cube teacher tokens. Students all use the same scratch 3D architecture and matched cube IDs, crop offsets, optimizer, batch size, and number of updates. Coarse students observe 32³ training crops inside the registered 48³ coarse cube. The objective is Smooth L1 on the corresponding teacher tokens. The cross-acquisition arm uses 137 keV input. The synthetic-downsample arm uses a 2× area reduction of the same 78 keV fine teacher's source. The wrong-pair arm uses native 137 keV input and a distance-separated shuffled fine grid. Each sampled permutation is bijective and guarantees at least 128 coarse voxels of center separation. A fourth arm adds weight 0.25 on a separate head trained to regress the normalized within-token 137-keV-minus-downsampled-78-keV residual. The residual is acquisition-dependent and can contain registration, reconstruction, noise, and resolution differences.

Use 1,000 self-supervised updates per arm with batch 8 as a small-sample distillation budget, and three seeds 0, 1 and 2. Evaluate feature prediction on held-out paired cubes in both coarse domains, reporting cosine of spatial feature variation and the same score after moving the reference two token widths along each axis. The main task is ink AP on the registered PHerc0841 and PHerc1447 cores, applying the identical shared 400-step transfer routine at both the 10% and full donor-label budgets, with both a frozen probe and an end-to-end tune. Include a random initialization under the same architecture/training schedule. No held-out ink labels enter SSL, target PCA, or model selection. The provenance of the published teacher is handled separately from the student training split. This test estimates the joint acquisition and resolution change on one paired object.

Reproduce from the shared cached transfer manifest and aligned pair archive:

```bash
.venv/bin/python -I -B code/foundation/train_paired.py extract
.venv/bin/python -I -B code/foundation/train_paired.py train --steps 1000 --transfer 400 --seeds 0 1 2
.venv/bin/python -I -B code/foundation/probe_paired_residual.py
.venv/bin/python -I -B code/foundation/report_paired.py
```
