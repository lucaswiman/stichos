# Does explicitly labeling empty space help the ink reader?

A separate material output helped on one exposed fragment. A three-class softmax gave a smaller, uncertain gain. Neither approach established an advantage on both fragments or recovered the earlier crackle detector’s performance on the unopened Paris 4 scroll.

| Local reader | Fragment 4 ink recall | Fragment 5 ink recall | Paris 4 matched ink/groove win rate |
|---|---:|---:|---:|
| Matched binary control | 53.6% | 49.4% | 40.0% |
| Outside, bare papyrus, inked papyrus | 53.6% | 53.1% | 46.6% |
| Material head and conditional ink head | 52.7% | 58.5% | 51.1% |

The optical columns use 10% false positives on grooved bare papyrus. The Paris 4 comparison weights each of eight regions equally across 409 published ink/groove pairs. Its 95% regional interval for the two-head model was 37.9–65.1%. The earlier direct crackle detector scored 70.3% on the same endpoint. [Optical results and individual seeds](scores.json) · [Unopened-scroll results](rolled.json) · [Earlier baseline](../ink_generalization/report.md)

The softmax changed recall by −0.04 percentage points on Fragment 4 (paired 95% block interval −5.3 to +5.1) and by +3.7 points on Fragment 5 (−0.05 to +12.2). For the two heads the differences were −0.9 points (−7.2 to +5.4) and +9.1 points (+1.2 to +18.8). The two-head reader predicts the probability of sheet material and the probability of ink conditional on material. Their product supplies the final ink score. The original binary reader from the previous experiment reached 51.9% and 58.0%. The matched binary control here used the same boundary-enriched training batches as the other two arms. The Fragment 5 gain therefore brings the new formulation back to roughly the earlier performance level.

## What the empty class measures

On the evaluation lattice, all 16,413 confidently outside sites on Fragment 4 and all 12,090 on Fragment 5 had zero intensity on plane 28. The three-way classifier distinguished outside-render sites from labeled material with AUROC 0.9997 and 0.9983. These zeros come from the flattened surface image. Applying the same idea to physically measured gaps inside an unopened roll would require an independent source of surface or gap labels in the raw 3D scan. The challenge publishes 3D recto-surface annotations that can supervise a surface-location head. [Vesuvius Challenge datasets](https://scrollprize.org/data_datasets#surface-labels-2026-07)

## Why the maps look blocky

![Optical reference, matched binary and three-class predictions, with and without overlap](comparison.jpg)

On the two previously published example regions, adjacent 3D scores changed roughly 28× and 27× more at a tile seam than between nearby pixels inside a tile for the three-class reader. Scoring the same CT with overlapping windows every eight pixels and blending their central predictions with Gaussian weights reduced that ratio to 2.6× and 2.5×. The three-class and overlapping columns use exactly the same weights and display scale within each fragment. Smooth contours in the last column can still land on bare papyrus. [Seam measurements](seams.json)

On a uniform sample of 512 eligible windows per specimen, the same three-way model with overlapping inference recovered 57.3% versus 52.7% of ink on Fragment 4 and 57.8% versus 54.8% on Fragment 5 at 10% grooved-background false positives. Both paired intervals included zero. The seam reduction is clearer than the measured recall benefit. [Overlap test](overlap.json)

## Matched experiment

All variants used the same pretrained 3D backbone, training regions, ink/bare pairs, class exposures, central supervised field, optimizer schedule and layer-freezing policy. The two paired seeds received 2,200 updates each. Every batch had 24 matched ink/bare crops plus six windows crossing the boundary of the rendered sheet. A four-pixel exclusion around the outside boundary and the existing interior validity rules excluded uncertain sites. The models never received a material mask at inference. Their weights were evaluated on the two previously studied test specimens, without further model selection. The intervals quantify specimen-specific spatial uncertainty, conditional on the trained ensemble. [Protocol](protocol.md) · [Training](../../../code/foundation/ink_multiclass.py) · [Evaluation](../../../code/foundation/ink_multiclass_score.py)
