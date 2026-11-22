# Is there an ink head in a pretrained scroll transformer?

The search found a DINOvol head that ranked ink well on donor regions. Its association reversed between two windings of Paris 4, and removing it barely changed the donor-trained ink reader. The smaller outpainting model also produced decodable head activations, but its winners were insensitive to small spatial shifts. Neither experiment established a head suitable for scoring strokes or supplying an OCR optimization gradient.

## Released DINOvol PS8

The 24-block transformer was pretrained on 11 scroll volumes including Paris 4. We kept the encoder frozen. The interpretability screen fitted separate linear readouts on the 54-dimensional output of each of its 384 attention heads, before the attention output projection. Fitting and head selection used spatially separate regions on PHerc0814, PHerc0841 and PHerc1667. No Paris 4 ink labels entered the readouts, head selection, or choice of depth. The released certainty mask determined which target sites could be evaluated. The w01 extent had been examined in earlier experiments and w00 contributed separate registered regions. [Model card](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500) · [Locked screening design](dino_ink_heads/protocol.md)

**Block 23, head 9** (one-based, `blocks[22]`, head index `8`) won the donor screen by 0.289 average precision (AP) above the average within-donor ink prevalence. On the 9,760 marked Paris 4 sites at the exported surface its AP was 0.228 and its AUROC was 0.493. Raw CT intensity also had AP 0.228. Reading this head about 614 µm away averaged 0.259 AP. The two winding results explain why a single encouraging region would give a misleading answer. [Full probe results and depth controls](dino_ink_heads/report.md)

| Paris 4 winding | Marked ink fraction | Head AP | Head AP displaced | Frozen whole-model ink reader AP |
|---|---:|---:|---:|---:|
| w00 | 0.228 | 0.359 | 0.240 | 0.383 |
| w01 | 0.184 | 0.116 | 0.367 | 0.188 |
| Pooled | 0.209 | 0.228 | 0.259 | 0.271 |

Only seven of 71 windows contained both marked ink and marked background. When evaluating within those windows individually, the selected head had mean AUROC of 0.636 on the four mixed w00 windows and 0.159 on the three mixed w01 windows. The opposite directions also appear in the pooled winding analyses, which include the single-class windows. [Per-winding spatial intervals](dino_ink_heads/report.md)

![Selected DINOvol head, published marks and controls on Paris 4](dino_ink_heads/head_examples.png)

Each row shows the 12 × 12 window with the most pixels of its less frequent marked class on that winding. The example selection used the published marks alone. Both prediction columns for the head share one score-to-color mapping based on all marked Paris 4 sites. The reader column uses its own score percentiles. The shifted column queries a disjoint cube to the right along the registered surface. [Figure source](../../code/foundation/plot_ink_head_examples.py)

**Removing the selected head reduced the frozen native-resolution reader’s pooled AP by 0.0004**, with a paired 95% interval of −0.0006 to +0.0016. We zeroed each of the 16 heads in block 23 separately, holding the trained logistic weights fixed. The donor winner ranked fourth by AP loss. Its excess loss over the mean of the other 15 head interventions was +0.0003 [−0.0006, +0.0016]. A second, independently fitted diagnostic readout gave a similarly small change. Replaying the unchanged transformer suffix reproduced the full forward pass exactly on all 71 sites. [All 16 causal interventions](dino_ink_heads/transfer_report.md)

The whole-model native reader fit 11,113 marked pixels on the three donor scrolls and scored 0.271 pooled AP on Paris 4. The identically shaped random encoder reached 0.208 and the pretrained encoder on coarsened versions of the same cubes reached 0.287. The strongest result for the native reader was w00. The pooled differences from the random, lateral-shift, and coarse controls all had 95% intervals crossing zero. The random native comparison used one initialization. [Native versus matched-resolution transfer](paris_transfer/results.md)

## Locally pretrained outpainting transformer

We screened all 36 heads in each of three pretrained and three matched random encoders. The pretrained donor winners averaged 0.291 AP on PHerc0841 and 0.298 on PHerc1447. Shifting their predictions by 16 pixels reduced AP by only 0.0006 and 0.0026. The random-encoder winners reached 0.252 and 0.304. A 3 × 3 neighborhood readout from intermediate blocks improved some pooled rankings, with the largest tested alignment advantage measuring 0.0091 AP. [Probes, head indices and neighbor readouts](ink_heads/probe_report.md)

Replacing the top three probe heads with their donor-average outputs changed the fixed reader’s AP by less than 0.001 on both targets. A separate donor search for the most consequential ablations identified early heads. Replacing those triples caused more harm than replacing layer-matched control triples on PHerc0841 (+0.00647 excess AP loss). PHerc1447 showed an excess loss of +0.00018. Full-precision inference reproduced both estimates. The weak fixed reader limits what its ablation can reveal about ink information in the rest of the network. [Small-model interventions](ink_heads/interventions.md)

## Next experiment

Keep the DINOvol candidate and whole-model classifier fixed. Sample independent marked stroke boundaries containing ink and immediately adjacent background on the same papyrus face. First verify that a reference reader resolves those boundaries on the same inputs. Then measure how often each probe ranks the ink side above its paired neighbor, reporting each winding separately. This gives a direct criterion for tracking strokes and avoids rewarding high scores across an entire ink-rich region.
