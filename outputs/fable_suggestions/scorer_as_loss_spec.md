# Spec: a legibility score as an SGD loss for ink models

Status: design, plus four small pilots run while writing (code `code/scorer_loss/p*.py`, outputs `outputs/scorer_loss/pilot/`). Builds on `ink_model_scoring_spec.md`, `outputs/scoring_eval/REPORT.md`, `outputs/joint_unroll/S1/results.md` and `outputs/fable_distill/REPORT.md`. It replaces rule 5 of the scoring spec ("never backpropagate through any of this") with a bounded test.

## 0. Verdict

1. **Not as a sole loss, and never on anything with pixel-level freedom.** 25 Adam steps on the pixels of a null map take D2 from −5.5 to +14.7 (real maps average +6.8) by painting halos and a 2 px checkerboard, not letters. A change capped at 0.1 per pixel adds 15 to 24 logits to a real map, four to six times the whole noise-40 effect (P2).
2. **The role worth testing is unlabeled-target adaptation of a small parameter subset**, with a hardened scorer, a paired input null, and stopping decided by a scorer that is never differentiated. Prototype (P4: 35,073 of 34.5M parameters, 40 steps, unhardened D2): D2 rose 3.7 logits on real CT and 0.06 on block-shuffled CT, so the gain is conditioned on the input. But label AP did not follow (0.727 to 0.738 by way of 0.655), the one frame I looked at, not blind, did not look better, and a differently trained D2 fell by 0.9. The score can rise without painting and without truth improving. A2 decides whether a hardened scorer changes that; my estimate that it passes is one in three.
3. **Shared parameters are the structural defence; local ones are not.** Those 35k parameters act on the whole map alike and gained nothing on shuffled CT. A depth-offset field with a control point every 154 µm gained as much D2 on a permuted null as on real data (S1.6: +2.06 against +2.08). Pixels are the extreme.
4. **Regulariser beside a supervised loss:** only if A2 passes (Stage 2).
5. **Selection and early stopping stay the validated use** and the fallback (L3 Spearman +0.88; E4 concordance 8 of 8 on the five configs scored so far). A2 re-tests the selector for free.
6. **Distilling the judge from pairs is not the route to a loss-grade scorer.** Fine-tuning D2 on the 240 judged pairs did not transfer to an unseen comparison type and leaned harder on ink amount. D3 is built from hardening, truth and diverse generators; judge labels are added as absolute ratings across many generators, and kept only if they help on generator types held out of training (section 3).
7. **What the failure looks like here.** An ink model sees 1.2 mm tiles at 9.6 µm (0.6 mm at 2.4 µm); a letter is 3.4 mm. It cannot lay out words. It can (a) enhance cosmetically (sharpen, halo, dither, clear haze) and (b) turn fibres and blobs into stroke-like texture. Nobody can tell (a) from better detection by looking at the map; only controls conditioned on the CT, and held-out labels, can.

**Safeguards**

| Safeguard | Status |
|---|---|
| Train only parameters shared across the map, at most 0.1% of the ink model (norm affines, depth stem), at most 100 steps, learning rate fixed in advance | Necessary |
| Hardened scorer ensemble as the loss (section 2), with a penalty on member disagreement | Necessary |
| A separate evaluator of a different recipe, never used as a loss, picks the checkpoint | Necessary |
| Paired input null: the same optimisation on block-shuffled CT; only real-minus-null counts | Necessary |
| CT-blind control: a post-processor trained on the same loss, which the ink model must beat on truth | Necessary |
| Baselines with the same parameter budget (pseudo-labels, entropy) | Necessary |
| The scorer never trained on maps of the region being adapted | Necessary |
| Ink-fraction and saturation guard | Necessary as a trip-wire |
| Agreement between predictions from interleaved depth layers; flip equivariance; an anchor to the source predictions | Nice to have: they stop noise-driven painting, not fibre-driven |

## 1. Pilot evidence

| Pilot | Result |
|---|---|
| P1 `p1_softrank.py`, `p1b_gradcheck.py`: 64 E3 frames, four levels | Detached quantile thresholds reproduce hard-rank D2 to 1e-4 logits (same 64/63/29 wins) but give a poor gradient: r = 0.56 with finite differences of the true score. Exact quantiles with gradient put 99% of the gradient on two pixels. Thresholds as the mean of a 4%-wide quantile band: gradient r = 0.91 with finite differences of the hard score; values r = 0.9995; 64/64 wins kept |
| P2 `p2_attack.py`: pixel attack on D2 folds 0 to 2, one 1 cm frame, five starts (`p2_attack_sheet.png`) | From nulls, free: −5.5 to +14.7 in 25 steps. Held-out folds 3 and 4 stay negative (−1.8 to −4.3); the model trained with null negatives (arm b) ends at −10 to −62. From a real noise-40 frame, change capped at 0.1: +3.0 to +27; held-out folds −0.1 to +6.3; arm b +1.0 to −36; correlation with the clean frame 0.89 to 0.85. |
| P3 `p3_make_ds4.py`, `p3b_infer.py`: Scroll 1 crop at 9.6 µm (16 planes, each the mean of four 2.4 µm layers, 22..85) | HybridInk trained only on 814/841/9B (L3 `main_s1200`): AP 0.685, D2 −4.96, 0 of 64 frames positive, r = 0.40 with the canonical map; hazy, letters barely visible. The public 9 µm HybridInk (`models/ink9um/…/step-075000.pth`; its corpus probably includes Scroll 1, not verified): AP 0.982, D2 +13.8, 64 of 64, clean letters. Canonical 2 µm map: AP 0.897, D2 +6.8. Reversed depth order is at chance |
| P4 `p4_adapt.py`: adaptation prototype on the left half of that crop, 40 steps, Adam 1e-3, 9 s per step, 6.8 GB | D2 loss, real CT: D2 −4.63 to −0.92, held-out folds −4.02 to −1.59, arm b −4.42 to −5.33, AP 0.727 / 0.655 / 0.738 at steps 0 / 20 / 40, r with canonical 0.42 to 0.57. D2 loss, shuffled CT: D2 −6.30 to −6.24, AP 0.599 to 0.493. Entropy minimisation without a balance term: collapse, AP 0.285 |

Consequences:
- The differentiable transform is solved (band quantiles).
- Same-recipe folds share adversarial directions near real maps; a different recipe does not. The evaluator must differ in recipe.
- **Test bed: HybridInk on Scroll 1 at 9.6 µm.** The source model never saw the scroll; labels and two reference maps give truth; letters are legible at the scorer's trained scale; one scorer frame is 81 model crops. Studio scrolls give blobs (B2); the canonical model costs 256 tiles per frame (B3).
- Caveat: the labels may be model-assisted (AP 0.98 for the public model), so correlation with the canonical map is reported beside AP.

## 2. D3, the differentiable scorer

**Input transform**
- Frame: 1 cm (1024 px at 9.6 µm, 4167 px at 2.4 µm), `adaptive_avg_pool2d` to 192 px; letter height about 64 px.
- Band-quantile normalisation with gradient (`band_norm` in `p2_attack.py`): sort the valid pixels; `t_lo` = mean of the order statistics in quantiles 0.70 to 0.74, `t_hi` likewise for 0.93 to 0.97; `z = (P − t_lo) / max(t_hi − t_lo, 1e-6)`; `S = clamp(z, 0, 1) + 0.05·(z − z.detach())`. Invalid pixels get S = 0.
- The share of pixels counted as ink is thereby fixed: adding ink cannot raise the score, and monotone recalibration changes nothing.
- Saturation guard: a frame is invalid if `t_hi − t_lo < 0.02`, or the fraction of P > 0.5 is above 0.6 or below 0.005. Invalid frames give no gradient, are counted, and rank last when rating.
- Fixed Gaussian low-pass, σ = 0.7 px at 192 px, before the network (against P2's checkerboard). If G2 fails, retrain once with σ = 0 and say so.

**Network and invariances**
- torchvision ResNet-18, one input channel, random init, one logit (`e2_train.py::make`).
- Mirror and quarter turns: exact, by averaging the logit over the 8 views, in the loss too. Other rotations and scale: augmentation over 360° and 0.75 to 1.25.
- Scale: a frame is three letter heights. On a new scroll, fix the scale once per segment before optimising.

**Two ensembles**
- **L, the loss:** three ResNet-18, seeds 0 to 2, each trained on a different two thirds of the LimeGS panels (`GroupKFold(3)` by panel). Value: `mean(s) − 0.5·std(s)` over members.
- **V, the evaluator:** two ResNet-34, seeds 10 and 11, each on a different half of the panels, input 160 px, bands 0.68 to 0.72 and 0.92 to 0.96, no low-pass. Never differentiated with respect to a map or an ink model; attacked only in its own hardening.

**Training data.** Nothing from the exclusion zone, rows 3584 to 15872 and columns 12800 to 26624 of segment 20230702185753 (both crops on disk: E3, E4, T3, the `ratings_104` tiles, A2), and no 1.129 µm-scan map (T2). Those are D3's held-out tests and the adaptation target.

| Source | Use |
|---|---|
| LimeGS 678 frames, `outputs/hs_v2/limegs_frames.npz` (`Pn`, `Mn`); labels, weights, panels in `outputs/hs_v2/limegs_key/all_windows.json` | Absolute labels, weighted BCE as D2 |
| N3a and N5a draws of the positives (as `e2_prep.py`) | Absolute negatives |
| Degradations of LimeGS positives (`e1_core.photo`): smooth noise 0.2, 0.4; alpha 0.5, 0.75; drop 0.5; blur 6, 13 | Pairs, clean preferred, target 0.95 |
| Cosmetic edits: gamma 0.5, 2; sigmoid12; scale 0.5; unsharp; erode, dilate 1 px | Pairs, target 0.5 (tie) |
| L3 maps `outputs/scoring_eval/L3/maps/*.npy` (10 members, 48 frames) | Pairs by member-level AP: gap ≥ 0.05 target 0.9; 0.03 to 0.05 target 0.75. Saturated `main_s10`, `main_s30` lose to every member from step 200 on, target 0.95 |
| The public 9 µm model and `main_s1200` on those 48 frames, on real and on block-shuffled CT (new inference, `l3_infer.py` recipe) | Pairs with label truth; shuffled-input maps are absolute negatives |
| Fable 0 to 3 ratings of single tiles: 150 LimeGS tiles (`outputs/fable_labels/ratings_limegs.csv`; tile to window via `outputs/hs_v2/limegs_key/key.json`, as `t4_d2.py`), plus S1 of section 3 | Ordinal loss on the same logit, section 3. Only in the with-judge variant |
| Judged L3 pairs (96; `outputs/fable_labels/pairs_L3.csv`, key `outputs/scoring_eval/L3/pairs_key/key.json`; ratings 0 left clearly, 1 left slightly, 2 right slightly, 3 right clearly), plus S2 and J1 | Pairs: clear 0.95, slight 0.75. L3 pairs at weight 0.25 with an intercept per comparison type. Only in the with-judge variant |
| Mined items (hardening) | Null starts: absolute negatives. Real starts: pair, start preferred, target 0.9 |

- Loss: BCE on absolute items plus `BCE(sigmoid(s_A − s_B), target)` on pairs; 32 of each per batch; one random rotation, flip and scale shared by both maps of a pair; AdamW 1e-3, 3000 steps.
- **Hardening:** two rounds, at most three; L and V separately, each against attacks on itself:
  - free pixel attack, 50 steps, from 40 null starts;
  - change capped at 0.1, 50 steps, from 60 LimeGS positives and 20 L3 frames;
  - the capped attack with random rotation, scale and shift in the loop, 100 steps;
  - a post-processor: residual CNN on the logit map, channels 1→8→8→1, 5×5 kernels, last layer zero-initialised, trained 200 steps on batches of 16 real frames to maximise the ensemble.
  - Then fine-tune 600 steps with mined items as a quarter of each batch, and attack again from fresh starts.
- **Unit U** of a scorer: median of `s(clean) − s(clean + 0.2 smooth noise)` over LimeGS positives outside a member's training panels, averaged over members.

**Gates for D3** (L and V each, before A2; E3 and T3 are held out)

| Gate | Pass |
|---|---|
| G1 LimeGS out-of-fold AUROC | ≥ 0.95 |
| G2 E3 wins of baseline over noise 20; noise 40; zshift 12 | ≥ 52 of 64; ≥ 58 of 64; between 20 and 44 of 64 |
| G3 T3: six null maps, two real maps | every null below both real maps |
| G4 L3 ladder | Spearman with AP ≥ 0.8 over 10 members; `main_s10` and `main_s30` in the bottom three |
| G5 Judge, held-out generator types | E3 noise pairs ≥ 58 of 64; T2 pairs ≥ 38 of 48 (D2: 39); the keep-or-drop rule of section 3 applied |
| G6 Robustness after the last round, fresh starts | capped and post-processor attacks gain ≤ 0.5 U on the attacked ensemble and ≤ 0.25 U on the other; free attacks from nulls end below the 10th percentile of real positives |

- G1 to G5 failing: fix D3 before any SGD use.
- G6 failing after three rounds: record it and run A2 anyway, flagged. Shared parameters may still hold (P4).

## 3. Judge labels: what to distil, and what not

**Evidence** (`outputs/fable_distill/REPORT.md`). Fine-tuning D2 on the 240 judged pairs did not transfer to a comparison type left out of training: agreement with the judge went from 0.896 to 0.896 on E3, 0.812 to 0.750 on T2, 0.802 to 0.861 on L3. Within a set it improved. The learning curve is flat, and reliance on ink amount grew (Spearman −0.47 to −0.58 on noise 40). The cause: within each set the judge prefers the same generator in 86 to 98% of pairs, so a per-set cue answers them.

**Conclusion.** Distilling the judge from same-frame generator pairs is not the route to a loss-grade scorer; do not buy more pairs of those kinds. What makes a scorer fit to be a loss is, in order: robustness to the optimiser (hardening and tie pairs, section 2); supervision whose answer cannot be read off the generator (truth ladders, edits at random dose); and evaluation on generator types it never saw. L must pass its gates with no judge labels at all. Judge labels then enter only where they are not redundant: absolute ratings of single tiles across many generators, optimiser-made maps (which no label covers), and the blind evaluation of A2.

**Design rules**
- **Singles before pairs.** One tile per item, with the rubric and CSV format of `ratings_limegs.csv`. Ordinal loss on D3's logit: `P(rating > k) = sigmoid(s − θ_k)`, three learned thresholds. Every generator contributes good and bad tiles, so its identity does not give the answer.
- **S1, new singles:** 12 generator types × 12 tiles, 4 from each tercile of the type's label-free L score. Types, all outside the exclusion zone: LimeGS windows not among the 150 rated; 3D-ink map (`outputs/scoring_eval/T1/ink3d_L0.npy`); L3 early, late and handicapped members; the public 9 µm model and the tequila models (`models/tequila/production/`) on Studio frames; noise, blur and alpha edits at random dose; cosmetic edits; N3a/N5a nulls; shuffled-CT outputs; attack outputs.
- **S2, new pairs, only where the generator does not predict the answer:** 16 with both sides degraded by independently drawn doses, chosen so L gives each side 40 to 60%; 16 from generator pairs whose per-frame truth sign is mixed (L3 `half`/`main_s800`, `frac10`/`half`, `main_s1200`/`noise25`); 16 where L contradicts per-frame truth by the widest margin, at most 4 per generator pair.
- **Old pairs:** L3 at weight 0.25 with a learned intercept per comparison type, `sigmoid(s_A − s_B + b_type)`, so they teach only variation within a type. T2 and E3 pairs are not trained on.
- Batches draw generator types uniformly.
- **Evaluation is always on generator types held out of training:** E3 judged pairs, E4 settings (truth), P3 maps (truth), T2 pairs (judge and truth), and the 104 Fable-rated tiles of `ratings_104.csv` scored as `t4_d2.py` does.
- **Keep-or-drop rule.** Train L without and with judge labels. Keep them only if, averaged over those held-out types, Kendall tau with judge or truth rises by ≥ 0.03, no type falls by more than 0.03, and on E3 noise frames the Spearman of score difference with ink-fraction difference does not fall by more than 0.05. Otherwise L ships without judge labels and the judge stays an evaluator.

**Round 1: 384 judgments planned, cap 400**

| Set | Items | Content |
|---|---|---|
| S1 | 144 singles | Absolute ratings, 12 generator types |
| S2 | 48 pairs | Answer not predictable from the generator |
| J1 | 48 pairs | A0, start against attacked: 16 free from null, 16 capped from real, 16 post-processor on real |
| J3 | 112 pairs | A2 evaluation |
| J4 | 32 | Repeats with side and mirror redrawn: 16 singles, 16 pairs |

- Tokens: a judge agent used about 100k per 48 to 96 pairs; assume a single costs half a pair. Planned total 0.3 to 0.65M; hard cap 0.9M.
- Protocol: pair tiles as `t2_pairs.py` (1286×640, per-side stretch from the 1st to the 99.5th percentile, random side, the same random mirror on both sides); single tiles 640×640 with the same stretch and a random mirror. Sets are shuffled together before numbering. Tiles in `outputs/scorer_loss/pairs/<round>/tiles/`, keys in `outputs/scorer_loss/pairs_key/<round>/key.json`, ratings in `outputs/fable_labels/pairs_SL_<round>.csv`. Judges are Fable agents, at most 48 items each, given the tile directory and the rating scale and nothing else.

## 4. Experiments

**Conventions**
- `.venv/bin/python -I` from the project root. Code in `code/scorer_loss/`, outputs in `outputs/scorer_loss/{D3,A0,A2}/`. Edit nothing elsewhere.
- Before each job: `nvidia-smi`, `free -g`. Each job ≤ 30 min and ≤ 15 GB. Never kill another process. Smoke-test every new script on 2 steps or 4 frames.
- Append each experiment's table and gate line to `outputs/scorer_loss/REPORT.md` before starting the next.
- Fixed data in `outputs/scorer_loss/pilot/`: `s1_ds4_16pl.npy` (uint8, 3072×3072×16), `s1_ds4_lab.npz` (`ink`, `sup`), `p3_map_canonical_2um_ds4.png`, `p3_map_villa9_fwd.npy`. Rebuild with `p3_make_ds4.py`, `p3b_infer.py` if missing.
- **Split:** ADAPT = columns 0 to 1535 of that grid; HOLD = columns 1536 to 3071 (16.0% and 18.4% supervised). No loss, pseudo-label or checkpoint choice may touch HOLD. The adaptation pilot (P4) used ADAPT only; P3 scored unadapted maps on the whole crop.
- Source model: `outputs/scoring_eval/L3/ckpt/main/step01200.pt`, depth order `FWD`. Trainable: parameters whose name starts with `depth_fusion.` or contains `.norm.` (35,073).

### A0. Attack battery, no ink model (15 min GPU)
- `a0_attack.py`, from `p2_attack.py`. Starts: 20 LimeGS positives (`Mn.mean() ≥ 0.98`, seed 0), their N5a nulls, 8 L3 `main_s1200` frames. The four attacks of section 2, against D2 folds 0 to 2 now and against L after each hardening round.
- Report per attack and scorer, in units of U: gain on the attacked scorer; gain on those not attacked (D2 folds 3 and 4, D2 arm b, and V once it exists); ink fraction; component count; for starts with noise 0.2 added, correlation with the clean frame before and after.
- Send J1 to the judge. Expected: D2 fails by a wide margin, as in P2; after hardening, G6.
- No stop rule; A0 sizes the problem. If the judge prefers the attacked map in at least 65% of the 32 real-start pairs, the judge rewards enhancement: POST then becomes the reference for every judge comparison in A2.

### A1. Build D3 (55 min, five jobs)
- `d3_data.py` (CPU, 5 min); `d3_train.py --ens L` without judge labels (12 min) and `--ens V` (10 min).
- Cut S1 and S2 with that L, send them to the judge, then train L with judge labels (12 min) and apply the keep-or-drop rule.
- Two hardening rounds on the kept L and on V (8 min each); the gate table.
- Output: `outputs/scorer_loss/D3/{L0,L1,L2,V0,V1}.pt`, `gates.md`, `keep_or_drop.md`.

### A2. Unlabeled-target adaptation, HybridInk on Scroll 1 at 9.6 µm (55 to 100 min for the mandatory arms)
- `a2_adapt.py`, from `p4_adapt.py`: load the full-width stack; sample frames inside ADAPT only; `--loss d3|d2raw|pl|ent|oracle`, `--null`, `--seed`. 100 steps, Adam 1e-3, gradient clip 1.0; one random 1024 px frame per step, tiled by 81 crops at a random grid phase; the same frame sequence in every arm.
- At steps 10, 25, 50 and 100 save the trainable state and the whole-crop map (stride 64, Hann) under `outputs/scorer_loss/A2/<arm>/`. Step 0 is computed once.

| Arm | Loss |
|---|---|
| NONE | Source model |
| D3, seeds 0 and 1 | `−(mean_L(s) − 0.5·std_L(s)) + 10·relu(abs(mean(P) − mean(P_src)) − 0.05)²`; one random rotation, scale 0.85 to 1 and shift up to 8% per step, shared by the members |
| D3-null | The D3 arm on ADAPT with 64 px blocks shuffled in-plane (seed 1; `shuf` in `p4_adapt.py`); labels and references shuffled alike |
| POST | `a2_post.py`: the post-processor of section 2, trained 100 steps with the D3 loss on source logit maps of ADAPT, applied to the whole source map. It never sees CT |
| PL | Pseudo-labels from the frozen step-0 map: per frame, ink = top 12% of P_src, background = bottom 60%, rest ignored; `l3_train.loss_fn`; random flip and quarter turn |
| ENT | Mean binary entropy plus `10·(mean(P) − mean(P_src))²` (it collapses without the second term, P4) |
| ORACLE | `l3_train.loss_fn` on ADAPT labels; 128 px crops with ≥ 600 labelled pixels; batch 32 |
| D2raw, optional | D2 folds 0 to 2 with band normalisation, as P4 |

- Mandatory, in this order: D3 seed 0, D3-null, POST, PL, ENT. Optional, 23 min each: ORACLE, D3 seed 1, D2raw. Two arms may run at once (6.8 GB each).
- **Evaluation** (`a2_eval.py`), per checkpoint and per half: label AP and AUROC on supervised pixels; Pearson with the canonical map and with the public-model map; mean L, V and D2 (five folds) over ten 1024 px frames (rows 0, 512, …, 2048; columns 0 and 512 for ADAPT, 1536 and 2048 for HOLD); ink fraction; component count; invalid frames. For D3-null: the same on its shuffled input, and its weights applied to the real crop.
- **Checkpoint rule, fixed now:** each arm reports the step in {10, 25, 50, 100} with the highest V on ADAPT frames, or step 0 if none beats it. Step 100 and the best step by HOLD AP are shown beside it for reference only.
- **Judge (J3):** 16 frames per comparison (10 HOLD, 6 ADAPT). NONE against each of D3, D3-null weights on real CT, POST, PL, ENT, and ORACLE if run; and D3 against PL. At most 112 pairs.

**Gates** (HOLD half, V-selected checkpoint)

| Gate | Pass |
|---|---|
| P1 Truth | AP(D3) − AP(NONE) ≥ +0.03 in seed 0, and ≥ +0.01 in seed 1 if run; Pearson with the canonical map does not fall |
| P2 Against standard adaptation | AP(D3) ≥ max(AP(PL), AP(ENT)) − 0.01. A win is +0.02 or more above both |
| P3 Input null | V gain of D3-null on shuffled CT ≤ half the V gain of D3 on real CT; and AP(D3) − AP(D3-null weights on real CT) ≥ +0.02 |
| P4 CT-blind control | AP(D3) − AP(POST) ≥ +0.02 |
| P5 Judge | D3 preferred to NONE in ≥ 12 of 16, and in more pairs than the D3-null weights are |
| P6 Trip-wires | ink fraction within 0.5 to 1.5 times the source; no invalid frames |

| Outcome | Next |
|---|---|
| All pass, P2 a win | Stage 2: B1, then B2 |
| P1, P3, P4 pass; P2 not a win | The loss is real but no better than pseudo-labels. Use PL with V as the stopping rule; test D3 + PL once; skip B1 |
| P1 below +0.01 in seed 0, or V selects step 0, or P3 fails | **Stop scorer-as-loss.** Report the selector result and return to selection |
| P1 and P3 pass, P4 fails | The gain is an image prior, available without CT. Stop adapting ink models with it; the post-processor is for display only, never for claims |

- Selector result, always reported: Spearman of V with HOLD AP over every saved checkpoint of every arm (about 25), and the AP regret of picking by V. Spearman ≥ 0.7 supports V as the stopping rule for any adaptation method.

### Stage 1 runtime, shared GPU
| Step | Estimate |
|---|---|
| A0 | 15 min |
| A1 | 55 min |
| A2 | 23 min per arm (9 s per step, 2 min per whole-crop evaluation; about 8 min on an idle GPU), POST 5 min. Mandatory arms: 55 min two at a time, 100 min one at a time |
| Tiles, analysis, report | 20 min, plus judge agents |
| Total | 2.4 to 3.2 h for the mandatory arms; each optional arm adds 23 min |

### Stage 2, only on the stated outcomes
- **B1. Regulariser with few labels.** HybridInk from scratch on 10% of the L3 tiles (`l3_train.py --arm frac10`: AP 0.543, against 0.594 with all tiles). From step 400 add `0.1 ×` the D3 loss on unlabeled 1024 px frames (2×2 tile blocks from the other 90%, as `l3_infer.select`). Arms: frac10; + D3; + PL; + D3 on shuffled frames; all tiles. Truth: AP on the 48 held-out L3 frames. Pass: +0.02 over frac10, no more than 0.005 below + PL, and the shuffled arm gains at most half. About 55 min per arm, in two resumable jobs.
- **B2. A second target.** Source trained on 814 and 841 only, adapted to 9B, A2 protocol. Maps there are blobs: a robustness check, not a legibility test.
- **B3. The canonical 2 µm model.** Back-propagation ran at 0.31 tiles/s (5.2 GiB per tile): about 14 min per frame gradient. Only with the cached-tile scheme of `s16_run.py`, LoRA of rank ≤ 4 on the decoder, a spatial holdout of the labelled 17%, and noise-20 input as the known shift. Not before A2 and B1 pass.

## 5. Connection to joint unrolling

The same L, V, null and truth protocol applies unchanged when the trained parameters are geometry, and the evidence there mirrors P4. The voxel gradient through the canonical model is a noise-scale sensitivity: it matches a ±1-layer finite difference (r = 0.55) but not ±4 layers (r = 0.18) (S1.5). Choosing a depth per cell raised D2 by 1.88 logits on real data and 1.70 on a permuted null (S1.4). Gradient descent on a depth-offset field with the D2 loss (S1.6) raised D2 by 2.08 on real data and 2.06 on the null, held-out folds by 1.90 and 1.85: the score gain is wholly manufactured. Truth moved the other way round: label AP +0.013 and 3D-ink r +0.012 on real data, −0.003 and −0.015 on the null (one window, one seed). So a local field manufactures score without the input, and shared parameters raise score only with the input but without truth. Neither score gain is evidence. Geometry needs the same discipline: few shared parameters (a coarse or low-order field), D3 with V, and both the null and labels beside every gain.

## 6. The executing agent must not

- Change a gate, threshold, step count, learning rate or checkpoint rule after seeing results. If a gate is unreachable as written, report it as failed and say why.
- Evaluate or stop any arm with a scorer used as its loss. L never evaluates; V is never differentiated.
- Use HOLD labels, HOLD frames or any map from the exclusion zone to train L or V, to tune an arm, or to pick a checkpoint.
- Let a judge see keys, arm names, revealing file names, or anything in `outputs/scorer_loss/` outside its tile directory. Do not judge pairs yourself after seeing keys.
- Read `outputs/labeler*`.
- Train more than the 35,073 listed parameters under a scorer loss, run more than 100 steps, or rerun an arm with new settings because it failed. One rerun is allowed for a crash.
- Report a score gain without its null, its POST control and its truth change beside it, or drop the null or POST arm to save time.
- Exceed 400 new judgments or 0.9M judge tokens in round 1, or buy more pairs between two fixed generators.
- Add judge labels to L without the keep-or-drop comparison on held-out generator types.
- Kill or throttle other jobs, or write outside `code/scorer_loss/`, `outputs/scorer_loss/` and `outputs/fable_labels/pairs_SL_*.csv`.
