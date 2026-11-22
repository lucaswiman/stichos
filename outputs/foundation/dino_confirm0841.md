# Fixed native DINOvol prototype confirmation

The −57.6 µm setting was selected on w00 and held fixed here. This is an independently annotated mesh of the same 2.403 µm acquisition, 20260221022814. Center geometry and lateral controls are at least 550 µm from sampled w00 mesh vertices and pilot cube centers. All blocks that passed geometry and certainty coverage were sampled independently of their ink proportion.

11 windows in 6 spatial blocks, 2,719 certainty pixels, pooled ink prevalence 0.188. 2 blocks contain both classes. Every condition uses the same certainty-mask pixels. Lateral controls reuse the same normal offset and normalization on the same mesh at a shifted UV position.

| Fixed query | AP | AUC |
| --- | --- | --- |
| registered_-57.6um | 0.350 | 0.760 |
| registered_+0.0um | 0.454 | 0.747 |
| registered_+57.6um | 0.171 | 0.499 |
| lateral_y-48_x+0 | 0.337 | 0.633 |
| lateral_y+48_x+0 | 0.238 | 0.507 |
| lateral_y+0_x-48 | 0.188 | 0.551 |
| lateral_y+0_x+48 | 0.278 | 0.583 |

Pooled ΔAP vs prevalence +0.162, paired 95% spatial-block interval [-0.009, +0.624].
Pooled ΔAP vs mean lateral-shift AP +0.090, paired 95% spatial-block interval [-0.093, +0.376].
Within the 2 two-class blocks, mean AP was 0.712 versus mean prevalence 0.504 and mean lateral-shift AP 0.680.

[Spatial plan](dino_confirm0841_plan.json) · [Block results](dino_confirm0841.json)

