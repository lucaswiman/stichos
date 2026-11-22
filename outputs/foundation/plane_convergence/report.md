# Why the main CT pretrain transfers poorly to ink on rolled papyrus

The 76,800-update endpoint was premature. Both transformers still reduced held-out curvature and relief loss, and a lower learning rate helped. Continuing the same runs to 100,800 updates brought both objectives to a measured plateau. The additional 24,000 updates yielded little change in transferred ink ranking. Changing the source of supervision for the frozen ink readout had a much larger effect.

## Did pretraining converge?

The original trainer drew new orientations from 170,456 candidate centers with replacement. There is no complete pass through an epoch. At 76,800 updates each model had seen 2,457,600 fields, equivalent in count to 14.4 passes through those centers. At 100,800 it had seen 3,225,600 fields, equivalent to 18.9 passes. A field contains three CT planes spaced 19.2 µm apart. Training used AdamW with batch 32, weight decay 0.01, gradient clipping at 2, and two normalized Smooth L1 losses. The checkpoints reproduced the original validation losses before the first resumed step. [Original protocol](../plane_scale/protocol.md) · [Continuation code](../../../code/foundation/plane_convergence.py)

The original learning rate was fixed at 0.0004. Over the last two consecutive 6,400-update windows of the original run, mean validation curvature and relief losses fell by 0.57% and 0.47% for the 1.01M model and 1.40% and 1.26% for the 4.36M model. Training losses also fell on both heads. Continuing for 6,400 updates at that same rate reduced both fresh-view losses a further 1.1–1.2% relative to the 76,800 checkpoint. On identical training batches, a learning rate of 0.0001 yielded 2.2–3.6% lower losses than continuing at 0.0004.

I monitored each target every 400 updates on the original 768 fixed validation views and averaged four checks into a window. The plateau criterion required three consecutive windows without a fresh 0.5% improvement on either target relative to its last qualifying best window. The delayed-decay experiment kept the learning rate at 0.0001 until both models met that criterion at 94,400 updates, then applied the same rule at 0.000025. Both stopped at 100,800. An earlier drop at 83,200 had produced a first plateau at 89,600. Delaying that drop improved the final losses by another 0.7–0.9%. This difference is why the higher-rate check matters. [Validation curves](convergence.png) · [Earlier decay](continuation.json) · [Delayed decay](patient/continuation.json)

I verified the result on 7,168 freshly drawn views of the 560 reserved CT chunks, using a separate seed and equal weighting of the 35 acquisitions. The intervals below resample acquisitions in matched pairs. All 35 showed lower loss on both targets from the original endpoint to the final checkpoint.

| Model | Target | Loss at 76,800 | Loss at 100,800 | Relative reduction | Reduction in last 4,800 updates, 95% interval |
|---|---|---:|---:|---:|---:|
| 1.01M | Curvature | .013858 | .013082 | 5.60% | 0.26% [0.20, 0.32] |
| 1.01M | Relief | .017043 | .016261 | 4.59% | 0.18% [0.15, 0.22] |
| 4.36M | Curvature | .012404 | .011569 | 6.74% | 0.24% [0.18, 0.30] |
| 4.36M | Relief | .015383 | .014452 | 6.05% | 0.21% [0.17, 0.24] |

The final slope is still slightly downward. The evidence supports convergence to the stated 0.5% tolerance on the corpus average. Six individual acquisitions for the medium curvature head and four for the large curvature head still improved by over 0.5% in the final window comparison. One did for large-model relief. The largest individual reduction was 0.82%. These checks use new views on held-out chunks of known scrolls. They do not estimate convergence on unseen scrolls. [Fresh-view losses and per-acquisition breakdown](patient/fresh_validation.json)

## What happened to ink detection?

Each row uses the same architecture, the same donor cohort and the same linear readout procedure. Readouts were refitted after pretraining. Donor AP averages leave-one-donor-out average precision over PHerc0814, PHerc0841 and PHerc1667. All other columns show percentage of ink–bare pairs ranked correctly, averaged by region or by segment and tile. A 50% reference applies to these forced pairs. Donor AP instead has an average prevalence reference of 39.0%.

| Model and updates | Donor AP | Registered Paris, 39 pairs | Historical Paris, 861 pairs | Separate Paris regions, 44 pairs | Material-matched, 3 other specimens |
|---|---:|---:|---:|---:|---:|
| 1.01M, 76,800 | .4653 | 55.6% | 46.8% | 59.1% | 53.5% |
| 1.01M, 100,800 | .4631 | 56.8% | 46.1% | 63.6% | 53.1% |
| 4.36M, 76,800 | .4619 | 64.6% | 50.2% | 65.9% | 52.0% |
| 4.36M, 100,800 | .4626 | 67.0% | 50.0% | 65.9% | 51.9% |

On the historical pairs the change was −0.8 percentage points [−3.4, +1.5] for the medium model and −0.2 [−1.5, +1.1] for the large model. The smaller registered cohort shows somewhat better scores, particularly with the large model. At the archived donor threshold the medium model's near-empty ink calls went from 26/59 to 34/59, and the large model's went from 33/59 to 31/59. The medium endpoint's donor logistic fit took 84 of its allowed 600 solver iterations. [Paired changes](ink_differences.json) · [Final medium transfer](patient/transfer_medium_plateau.json) · [Final large transfer](patient/transfer_large_plateau.json)

## Which explanations fit the evidence?

The near-empty counts measure calls at low-density centers. A subsequent geometric audit regraded calls whenever the sampled CT views crossed marked ink on a mapped surface. [Footprint labels and corrected counts](../plane_footprint/report.md)

**The donor readout transfers poorly to Paris.** I froze the 76,800-update weights and trained the same standardized logistic readout on 96 marked ink–bare pairs from 24 Paris regions. I mapped all 1,722 historical evaluation sites into the production CT. Excluding an entire tile with any site within 450 µm of a fitting site left 845 pairs across 59 tiles and three segments. The medium model rose from 47.1% with the donor readout to 60.7% with the Paris readout, a +13.6-point difference [0.3, 24.1]. The large model rose from 50.5% to 62.7%, +12.2 points [1.6, 21.6]. The effect persisted at the final checkpoint. Training a readout on material-matched pairs from the original donors alone gave 48.1% and 47.0% on the full 861-pair benchmark. The results implicate the source of supervision, including its acquisition and choice of negatives. This experiment cannot assign a share to each. The local readout was variable on the smaller tests, including a decline from 64.6% to 52.6% for the large model on the registered 39 pairs. [Paired readout comparison](ink_differences.json) · [Physical separation audit](historical_separation.json) · [Matched-donor control](controls.json)

**The CT objective rewards local geometry that many materials share.** Curvature supervises rank-based center-plane derivatives and local contrast. Relief supervises intensity residuals, cross-depth contrast and gradient structure. A model can lower loss by reproducing common papyrus features without learning which patterns predict ink. I computed the exact targets from the clean CT and gave their pooled values directly to the same linear readout. This achieved .472 held-out donor AP, comparable to the medium transformer's .465. On the historical pairs the exact-target readout scored 44.5% with donor labels and 62.9% with local Paris labels. This isolates an objective/readout mismatch. These targets contain information about the Paris marks, but predicting them more accurately does not establish a portable ink signature. [Exact-target control](ink_exact_targets.json) · [Target definitions](../../../code/foundation/plane_ssl.py)

**Patch normalization removes a cue for rejecting gaps.** Each three-plane field is centered and divided by its own standard deviation. An additive offset shared by the whole field cancels exactly. On the 44 marked ink sites and 37 nearly empty controls from the separate 11-region cohort, mean raw attenuation gave AUROC 1.00, as it also did for bare papyrus versus the same controls. The frozen medium ink score gave .40 and .34 respectively. The gap controls were selected by a density criterion, so raw intensity is expected to separate material there. Raw mean ranked ink above grooved bare in 72.7% of those 44 pairs, but only 47.6% of the registered pairs and 53.2% of the historical pairs. Appending mean and log-standard-deviation to the donor readout raised its gap AUROC from .40 to .49 and left historical pair wins at 45.9%. A dedicated material output and appropriate gap supervision are better motivated than relying on an ink head to learn the rejection rule from donor ink labels. [Gap and density control](controls.json) · [Density readout ablation](density_side_channel.json)

**The backbone learns texture that helps in another ink task.** With each model frozen and readouts trained on the same optically labeled donors, the 1.01M encoder improved AP on two held-out infrared-traced fragments from .558 to .731 and from .635 to .713 relative to its seed-matched untrained encoder. The large encoder improved from .540 to .703 and .631 to .715. Each evaluation used 8,500 sites. Optical donors and test fragments differ in both acquisition and label provenance from the rolled tests. This positive control supports retaining raw-CT pretraining as a research direction. [Optical fragment results](controls.json)

**Point versus area sampling had mixed effects.** Pretraining point-samples three planes at 8 µm lateral spacing, while the registered benchmark averages native voxel samples into 8 µm bins. I rescored identical raw coordinates both ways. The medium model's coarse registered ranking fell 4.8 points with point sampling, its fine ranking rose 1.2 points, and its separate 44-pair ranking rose 2.3 points. The large model's coarse ranking rose 4.8 points but its fine ranking fell 10.0 points. Matching sampling conventions alone did not consistently recover the lost discrimination. Intrinsic resolution remains a separate question. Thirteen of the 35 training acquisitions had a pitch near 2.4 µm and 22 had pitches of 7.91–9.36 µm. All used the same 8 µm input grid after sampling. [Physical sampling control](sampling.json) · [Corpus inventory](../../../data/plane_scale_corpus/audit.json)

I would keep the CT plateau rule and use held-donor ink transfer as a separate model-selection signal. The next hypothesis to test is whether an absolute-density material output plus a texture objective trained on surface-centered, physically matched examples improves discrimination on a held-out scroll. A decisive comparison would keep a whole labeled scroll out of readout fitting, retain grooved bare controls, and compare the frozen encoder to the exact-target and untrained controls. The current Paris experiment uses published, partly model-assisted surface marks. It measures agreement with those marks, and mechanistic attribution to ink material remains open. [Reference provenance](../paris_visible/reference.md)

## Reproduction and weights

Both schedules start from the archived optimizer, random generator and model states at 76,800. All experiments ran on the local DGX. [Final medium weights](patient/medium_decay_100800.pt) · [Medium readout](patient/readout_medium_plateau.npz) · [Final large weights](patient/large_decay_100800.pt) · [Large readout](patient/readout_large_plateau.npz)

```sh
.venv/bin/python code/foundation/plane_convergence.py
.venv/bin/python code/foundation/plane_convergence.py --patient
.venv/bin/python code/foundation/plane_convergence_validation.py
.venv/bin/python code/foundation/plane_convergence_validation.py --patient
.venv/bin/python code/foundation/plane_convergence_ink.py before
.venv/bin/python code/foundation/plane_convergence_ink.py after
.venv/bin/python code/foundation/plane_convergence_ink.py patient
.venv/bin/python code/foundation/plane_convergence_controls.py
.venv/bin/python code/foundation/plane_convergence_density.py
.venv/bin/python code/foundation/plane_convergence_sampling.py
.venv/bin/python code/foundation/plane_convergence_overlap.py
.venv/bin/python code/foundation/plane_convergence_summary.py
```
