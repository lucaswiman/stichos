# Exposed-fragment optical benchmark

No weights or settings were fitted on this specimen. PHerc. Paris 2 Fr 47 contributed 49 aligned patch pairs in 19 spatial blocks and 193,455 covered model-grid pixels. The infrared-derived ink prevalence was 0.197. Infrared darkness reached AP 0.792 aligned and 0.294 after shifting 1.24 mm. This optical check measures alignment with labels drawn from the same photograph.

| Frozen donor checkpoint | Aligned AP | AUROC | Shifted AP | Reversed AP | ΔAP vs shifted [95% interval] | ΔAP vs scratch [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| scratch | 0.189 | 0.511 | 0.179 | 0.245 | +0.010 [-0.026, +0.033] | +0.000 [+0.000, +0.000] |
| coarse | 0.203 | 0.539 | 0.178 | 0.251 | +0.025 [-0.002, +0.059] | +0.014 [-0.009, +0.037] |
| centre | 0.189 | 0.504 | 0.189 | 0.235 | +0.000 [-0.043, +0.024] | +0.001 [-0.030, +0.013] |
| outpaint | 0.208 | 0.537 | 0.187 | 0.252 | +0.021 [-0.006, +0.070] | +0.019 [-0.009, +0.051] |
| matched | 0.239 | 0.573 | 0.173 | 0.235 | +0.066 [+0.004, +0.162] | +0.051 [-0.007, +0.126] |

The primary column averages the three fixed, fully donor-fine-tuned seeds. A positive AP difference versus scratch can occur even when the shifted CT prediction performs as well as the aligned prediction. Compare both columns. The block intervals use 500 paired resamples on one exposed fragment. Source labels came exclusively from PHerc0814 and PHerc0009B. The six self-supervised training objects and both rolled-scroll evaluation objects excluded PHerc. Paris 2 Fr 47. These compact checkpoints were trained from random weights within the project.

Data used in this benchmark were obtained from EduceLab-Scrolls. The exposed 54 keV acquisition and its infrared ink tracing have independent sensing modalities. The study authors registered infrared photography to the flattened CT surface. The fixed plane order was the public file order around plane 32. The anatomical sign relative to the two donor meshes has not been independently established. Resampling reduced the nominal 3.24 µm pitch to 9.72 µm and discarded finer information. The sampled surface is exposed to air. In a rolled scroll, both sides can be adjacent to papyrus. [EduceLab-Scrolls methods](https://arxiv.org/html/2304.02084) · [Official fragment release](https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg/working/54keV_exposed_surface/) · [Locked protocol](fragment_protocol.md) · [Per-seed measurements](fragment_ir.json)
