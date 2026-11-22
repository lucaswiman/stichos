# Fixed Paris 4 DINOvol prototype on PHerc. 0841

40 seeded 16×16 UV windows inside the preregistered evaluation cores. Matched conditions share 10,143 certainty-masked pixels with 0.287 ink prevalence. The cosine reference is the frozen Paris 4 release vector. No target labels fit or tune the score. [Released embedding](https://huggingface.co/scrollprize/ink_3d_dino_guided/tree/73a79525466037432191284dfa237baf830c49ec)

The original 2.403 µm CT uses 128³ cubes. Box pooling 4×4×4 on those exact cubes gives 32³ cubes at 9.612 µm with the same physical field of view. The separate 9.366 µm acquisition uses the existing 96³ resampled 9.6 µm cubes and therefore has a larger physical field of view. Local geometry supplies paired normal displacements. These are near-sheet controls, and nearby turns may be present. Raw cosine scores use robust-normalized CT and trilinear feature-grid sampling. The published guided detector uses an additional supervised model. This experiment measures the released prototype alone.

| Input CT | Normal displacement (µm) | AP | AUC | Mean cosine |
| --- | --- | --- | --- | --- |
| fine_2.403 | -57.6 | 0.514 | 0.723 | +0.386 |
| fine_2.403 | +0.0 | 0.372 | 0.552 | +0.402 |
| fine_2.403 | +57.6 | 0.282 | 0.501 | +0.421 |
| fine_pooled_9.612 | -57.6 | 0.252 | 0.435 | +0.217 |
| fine_pooled_9.612 | +0.0 | 0.270 | 0.370 | +0.219 |
| fine_pooled_9.612 | +57.6 | 0.265 | 0.418 | +0.221 |
| separate_native_9.6 | -57.6 | 0.271 | 0.493 | +0.277 |
| separate_native_9.6 | +0.0 | 0.241 | 0.414 | +0.268 |
| separate_native_9.6 | +57.6 | 0.240 | 0.416 | +0.270 |
