# Getting a useful gradient from a handwriting model into an ink model

Independent review, 2026-11-19. Written after reading EXPERIMENTS.md (sections 7, 9 and "Is the handwriting model good enough?"),
`code/scorer_loss/a2_adapt.py`, `a2_common.py`, `code/letters_truth/letterseg.py` and `code/scoring_eval/hw/pages.py::soft_rank`.
Two small CPU-only measurements were run for this note (no GPU):
- `pixgrad_cpu.txt`: does LetterSeg's own pixel gradient on the weak map point towards the standard map? (section 1.1)
- `trust_cpu.txt`, `trust_rows.json`: can a label-free per-frame score pick frames where LetterSeg's traces are mostly real ink? (idea 1)
Scripts: `outputs/fable_suggestions/pixgrad.py`, `trust.py`; both are short and can be rerun from the repo root with `.venv/bin/python -I`.

Words used below:
- **Truth direction**: the change in a map that would raise its agreement with the standard map.
- **Leverage**: how much the map changes per unit of parameter change in a given direction. Gradient descent on parameters favours
  map changes with high leverage, whether or not they are the ones the loss "meant".
- **Anchor**: any loss term on data where the truth is known, added to keep the update honest.
- **Trace**: LetterSeg's ink output, thresholded into ink / background labels (the "route 1" of the log).
- **Twin input**: a doctored copy of the target CT that keeps its texture but not its ink (idea 5).

---

## 1. Diagnosis: why the gradient finds mesh

**Short version.** At the weak map, the handwriting model's gradient carries essentially no information about where the ink is: it is
the kind of direction that fools a classifier (an "adversarial" direction), and it can be satisfied by changes too small to alter the map's
agreement with truth. The ink model cannot draw arbitrary pixel noise; it can only re-weight what it already computes from the CT. So the
update is the adversarial direction *projected onto what the ink model can draw*, and the strongest, most letter-compatible thing it can
draw is the fibre weave. Three things make that projection land on mesh rather than nowhere: the soft-rank input forces 28% of every
frame to be shown as ink, Adam moves every parameter a full step even when its gradient is noise, and the trainable parameters are channel
gains on a network whose strongest input is the weave. This is why every map-side regulariser was worked around: none of them adds
information about which strokes are in the CT.

### 1.1 Measured: LetterSeg's pixel gradient is orthogonal to the truth direction

`pixgrad.py`, six regions, 110 frames of 1 cm, each LetterSeg fold used only on regions outside its noise set (fold A: r1, r2, r7;
fold B: r3, r4, r6). Loss exactly as `a2_adapt.py --loss ls` (minus the 40 strongest centre responses, plus 0.3 x naming entropy),
on the weak map pooled to 192 px and soft-ranked. Measured in *pixel space*, with no ink model involved:

| Region | cos(descent direction, truth direction) | Frames where cos > 0 | 40 small pixel steps: loss | agreement (corr. with standard map) | same-size random smooth steps: agreement | weave max abs corr. |
|---|---|---|---|---|---|---|
| r1 | +0.001 | 17/25 | +0.46 -> -0.68 | 0.406 -> 0.400 | 0.402 | 0.127 -> 0.126 |
| r2 | +0.004 | 19/25 | +0.40 -> -0.66 | 0.321 -> 0.316 | 0.317 | 0.107 -> 0.106 |
| r7 | +0.003 | 8/10 | +0.47 -> -0.71 | 0.297 -> 0.293 | 0.290 | 0.115 -> 0.114 |
| r3 | +0.001 | 8/14 | +0.48 -> -0.68 | 0.277 -> 0.273 | 0.274 | 0.194 -> 0.191 |
| r4 | +0.003 | 13/20 | +0.43 -> -0.66 | 0.243 -> 0.239 | 0.240 | 0.163 -> 0.161 |
| r6 | -0.003 | 5/16 | +0.45 -> -0.67 | 0.289 -> 0.284 | 0.286 | 0.132 -> 0.129 |

- The cosine between the descent direction and the truth direction is +0.001 to +0.004: indistinguishable from a random direction in a
  36,864-pixel space (a random direction gives about +-0.005). There is a faint majority of positive frames in r1, r2, r7 (the regions
  where the weak map already shows text), none in r3 and r6.
- Forty small steps (each 0.004 rms on a 0-1 map) take the loss from +0.45 to -0.67, a huge improvement for LetterSeg, while agreement
  moves exactly as much as random smooth noise of the same size. The score can be bought for free in pixel space.
- In pixel space the weave correlation does not rise. Mesh is not what LetterSeg's gradient asks for; it is what the ink model can supply
  when asked for "anything that raises the score".
- Caveats: one loss (LetterSeg centre + entropy); Idea 5's gradient was not measured and did once help region 1; first-order and small
  steps only. It would be worth one rerun with the Idea 5 ensemble (about 10 CPU minutes).

**This also explains why tracing works and gradients do not.** LetterSeg's *ink output* was trained as a cleaner: given a noisy page, its
output is a guess at the clean strokes, so "output minus input" points from the noisy map towards clean handwriting. That is a trained
direction. The *input gradient* of its centre and class outputs was never trained to mean anything, and gradients of image classifiers are
known not to (it is the reason adversarial examples exist). The project has been using LetterSeg's outputs where it worked (traces) and
its gradients where it failed.

### 1.2 The soft-rank input forces a fixed ink budget and starves most pixels of gradient

`pages.soft_rank` maps every frame so that exactly the top 5% of pixels are 1, the next 23% ramp linearly, and the bottom 72% are 0,
whatever the map contains.
1. **The handwriting model never sees a frame that says "little here".** Every frame is shown with about 28% of its area as ink.
   True ink covers 19-24% of the surface in regions 1, 2, 7 and 10-14% in regions 3, 4, 6. In every frame, and much more in the line-start
   regions, 5-18% of what LetterSeg is shown as ink *must* be something else, and the gradient asks for it to look like strokes too.
   The mean-ink penalty acts on P, not on the soft-ranked frame, so it does not relieve this.
2. **Only the ramp pixels get a gradient**: 23% of pixels, in my measurement and in `outputs/scorer_loss/pilot/p1_softrank.json`.
   The gradient can reshape the edges of whatever the weak map already ranks in its top 28%, about half of which is real ink (my
   measurement: 47-55% of true ink pixels lie inside the weak map's top 28%). It can never pull a missed stroke up from the bottom 72%.
3. **The gradient through the thresholds is unreliable.** `p1_softrank.json` compares analytic gradients with finite differences on four
   frames: -1.83 vs -0.07, -3.50 vs -0.58, -1.50 vs +1.43 (opposite sign).

### 1.3 Adam turns a flat, noisy objective into full-size drift

Adam scales each parameter's step by its own running gradient size, so each of the 35,073 parameters moves about the learning rate
(1e-3) per step whether or not its gradient carries information: about 0.1 over 100 steps, a 10% change to every channel gain. The log
records that the training objective itself hardly moved (centre strength 0.36-0.54 with no trend) while the maps collapsed: drift, not
successful optimisation. The drift has a consistent component (weight-change cosine 0.73 between seeds, 0.43-0.66 between regions, near
zero or negative against the real-label direction), and with 1.1 in mind that component is "whatever re-weighting raises LetterSeg's
score most cheaply", not "towards ink".

### 1.4 The trainable parameters are gains on texture channels, and texture is the strongest thing in the CT

Depth fusion plus InstanceNorm affines can only re-weight features the network already computes. The weave holds 42-52% of CT variance
at 0.3-1.5 mm, 56-66% of it within 10 degrees of the fibre axes. Turning up a texture channel changes the map a lot per unit of
parameter change (high leverage); turning up a faint-ink channel changes it little. Evidence for this reading: the collapsed maps copy
the weave of *some* depth group with *either* sign depending on the seed (a scorer preference would pick one pattern; leverage picks
whichever strong channel the noise pushed first); removing everything coarser than 0.08 mm from the input did not prevent it (the lattice
was rebuilt from fine texture); and the user's "some other structure would serve as well" is exactly what this predicts.

### 1.5 The letter prior does not resist mesh, especially on this papyrus

Greek bookhand capitals are mostly straight horizontal and vertical strokes plus arcs, and on the recto the writing runs along the
horizontal fibres, so the fibre grid is aligned with the letters' own stroke axes; locally a brick maze is a field of H, Pi, T, Gamma, E
fragments (region 7 drifted to H and Pi). This explains why the score does not push back on region 2 (maze scores the same as the start,
+0.01) while it does on region 1 (maze -0.72): where the start already shows letters, mesh replaces them and the score drops; where it
shows little, mesh is as good as anything. The same split decides where tracing helps.

### 1.6 Contradicting or open evidence, and one more cheap measurement
- The Idea 5 gradient did help region 1 (+0.05 to +0.14), and those weights helped all nine regions. My reading: in region 1 the faint
  positive component (17/25 frames positive above) plus a start whose letters outscore mesh was enough; it is a property of the start.
- The xs3 tracer, at the same pixel precision as LetterSeg, gave no gain while LetterSeg's traces did. Precision is not the whole story;
  "LetterSeg chooses which blobs by letter shape" is plausible and untested.
- **Measurement that would close the diagnosis (about 10 min GPU):** at step 0 on 20 frames, compute the pixel gradient G, the parameter
  gradient g = J^T G, and the map change one parameter step actually makes, dP = P(theta - eps g) - P(theta). Correlate dP with the
  truth direction and with the 12 weave images. Prediction from this note: dP correlates with the weave (|corr| well above the
  starting 0.1) even though G does not. If dP does *not* point at the weave, sections 1.3-1.4 are wrong and the collapse builds up only
  over many steps.

---

## 2. Ideas, ranked by my estimate of the chance each gives a reliable gain

Shared protocol, to beat the testbed noise (SD 0.07 between reruns of one recipe): three regions of different character (for example
r2, r4, r7, avoiding r1 which flatters everything), two seeds, change in agreement on the untouched half, plus the weave-copy index.
"Reliable gain" = mean at least +0.05 and no region below -0.02. Always run the matching control without the handwriting part.

Given 1.1, the ideas that survive are those that use the handwriting model's **outputs** (traces, ratings) rather than its input gradient,
or that make its gradient meaningful before using it.

### Idea 1 (about 40%). Harvest trustworthy traces from the whole scroll, not from the region being adapted

**Mechanism.** (a) The correction the 35k parameters need is scan-wide: region 1's three letters give +0.16 to +0.26 in all nine regions.
(b) Traces help where they are mostly right (>= ~50% real) and hurt where they are mostly wrong. So we never need traces to be right
everywhere; we need about ten letters' worth of right traces *anywhere on the scroll*. Rank every frame of every region by a label-free
trust score, take traces only from the top frames, adapt once, apply everywhere. No gradient passes through LetterSeg, so nothing is
"drawn for the scorer"; the only risk is bad labels, and the selection attacks exactly that.

**Measured (CPU, `trust.py`).** 375 frames of 1 cm at 2.5 mm stride on r1, r2, r3, r4, r6, r7 (LetterSeg fold not trained on the region's
noise). Trust T = z(centre strength of the 16 strongest peaks) - z(shape similarity at those peaks) + z(orientation specificity), where
orientation specificity = centre strength upright minus its mean over the other 7 turns/mirrors (writing is not four-fold symmetric, a
fibre lattice nearly is); z = standardised over all frames; formula fixed before looking. Precision = share of traced ink (LetterSeg ink
>= 0.6) where the standard map > 0.5.

| Frames | Trace precision |
|---|---|
| All 375 | 0.397 (by region: r1 0.56, r2 0.52, r7 0.39, r4 0.31, r6 0.28, r3 0.25) |
| Top 15 / 30 / 60 by T | 0.555 / 0.575 / 0.481 |
| Top 15 / 30 by shape similarity alone | 0.606 / 0.551 |
| Top 30 by T, split: r2 (16 frames) / r4 (10) / r1 (3) / r6 (1) | 0.689 / 0.428 / 0.716 / 0.486 |

Selection lifts pooled precision from 0.40 to about 0.57, the level of regions 1 and 2 where tracing gave +0.03 to +0.19, and it lifts
precision *within* a region (r2 0.52 -> 0.69, r4 0.31 -> 0.43). It is short of the 0.60 I would have liked, and the top frames come
mostly from r2 and r4, so it is a borderline pass. Spearman of T with per-frame precision is only +0.24: good at the top, weak overall.

**Procedure.**
1. Take the top 30 frames by T over all regions (or, better, all nine regions once fold coverage allows). Labels in those frames: ink where
   LetterSeg's ink >= 0.6, background where <= 0.1, nothing elsewhere; one uint8 label file (0/1/2) per region, the `--labfile` format.
2. Adapt the weak model with `a2_adapt.py --loss oracle --labfile ...`. Since frames come from several regions, either (simplest)
   adapt in each contributing region with its own label file and average the weight changes, or extend the oracle loader to draw
   candidate tiles from several regions' CT.
3. Apply to all regions (`apply_weights.py`), measure whole-region agreement, including regions that contributed no frames.

**Cheapest decisive test (about 30-40 min GPU).** The run above, two seeds, plus a control with 30 random frames (same label rule). If
helpful, a second variant with labels made stricter in the selected frames (trace and 0.3 mm-blurred weak map agree, the `mk_labels` rule).

**Kills it.** Mean whole-region change under +0.05, or no better than the random-frame control, or harm in the regions that supplied no frames.

### Idea 2 (about 25%). Search a few global knobs with the handwriting model as judge, not as gradient

**Mechanism.** Every label-free success in the log is a *selection* (stopping, gating, rating checkpoints); every failure is
high-dimensional optimisation against the same signal. How far a judge can be fooled grows with the number of directions searched; with
four or five there is little room to construct a mesh, and section 1.1 says the gradient is useless anyway. The log also says the needed
correction is scan-wide, i.e. plausibly low-dimensional.

**Two subspaces, cheapest first.**
- (a) Input knobs, ink model frozen, 4-6 numbers: depth offset of the 16-plane window (shift within the 16 with edge padding, or fetch
  more layers), in-plane rescale of the CT (0.8-1.25; E5 showed scale moves maps a lot), gain and gamma on the MAD-normalised intensity.
  These are the usual causes of scan-to-scan shift and none of them can build a fibre detector.
- (b) Weight directions, 3-8 vectors in the 35k space: the changes obtained by adapting each leave-one-scroll-out weak model to its held-out
  source scroll with that scroll's labels (same parameters, 100 steps); optionally the change from `main` to a model trained with more
  scrolls. These are what a real cross-scroll correction looks like for this network.

**Procedure.** theta(a) = theta0 + sum_i a_i d_i (or the input transform with parameters a). Judge J(a) = mean over 24 frames of the
untouched half of [z(centre strength) - z(shape similarity)] from both LetterSeg folds, vetoed if the weave-copy index rises more than 0.05.
Search by a coarse grid or CMA-ES (100-300 forward-only map evaluations). Apply the best a to all regions.

**Cheapest decisive test.** First an oracle check of the subspace: (a) grid over depth offset and scale on r2, r4, r7 scored by
agreement - is there any setting worth +0.05? (b) project region 1's 3-letter and 10-letter weight changes onto span{d_i}, apply the
projection, see what share of their +0.2 survives. If neither subspace has headroom, stop. If one does, run the label-free search (30 min).

**Kills it.** No oracle headroom; or the judge's choice is worse than the start in 2 of 3 regions.

### Idea 3 (about 15%). The owner's proposal in its strongest form: a domain-blind anchor, the same handwriting loss on both sides

**What section 1.1 implies for it.** The handwriting gradient at the weak map is close to random with respect to truth, so in the plain
version the anchor can, at best, stop the damage; any gain will come from the source supervised loss itself, which is simply more
cross-scroll training (already known to transfer, +0.01 to +0.09 AP). The essential control is therefore **source loss alone, no
handwriting term**: the proposal works only if it beats that by +0.05. Where it could still add: in regions like r1 where the gradient has
a faint positive component, and as the start improves (after one round of tracing the gradient may carry more truth; rerun `pixgrad.py`
on round-1 maps to check, it is cheap).

**The scroll-separation worry, made concrete.** A convolutional network cannot know which scroll it is on; it responds to input
statistics. Separation happens when the feature that draws mesh fires on Scroll 1's CT but not on the source CT: different weave pitch in
pixels, contrast, or depth of the fibre layer among the 16 planes. Then turning that feature up costs nothing on source labels.

**Design that blocks it.**
- Source supervised term L_sup (`l3_train.loss_fn` on 32 source tiles from `L3/cache/`), each tile first **style-matched** to Scroll 1:
  (i) in-plane resample so the fibre pitch matches Scroll 1's (peak of the in-plane power spectrum ridge, measured once per scroll);
  (ii) per depth plane, replace the tile's Fourier *amplitude* at low and middle frequencies with Scroll 1's average amplitude, keeping
  the tile's phase (letter positions live in the phase, so labels stay valid; published as "Fourier domain adaptation");
  (iii) per-plane histogram matching after `robust_mad`; (iv) random turns and mirrors.
- The **same** handwriting loss on style-matched source frames, L_hw(S), next to L_hw(T) on Scroll 1. If the update draws mesh, it now
  draws it where L_sup can see.
- Conflict removal with a held-out check: g_T = grad L_hw(T); g_S = grad (L_sup + L_hw(S)); g_V = grad L_sup on a *different* source batch.
  A step along -g_T changes held-out source loss by about -lr (g_T . g_V); if g_T . g_V < 0, remove that component:
  g_T <- g_T - (g_T . g_V / |g_V|^2) g_V. Step on g_S + lambda g_T, lambda set so |lambda g_T| = 0.5 |g_S| at step 1, then fixed.
- SGD with momentum instead of Adam (1.3), so parameters with uninformative gradients stay put.
- Note on the source labels: 4.3% of pixels are labelled ink, 8.8% background, 87% unlabelled; mesh drawn on unlabelled papyrus is not
  charged. Adding the LOO weak model's confident-background pixels as extra background would widen the net.

**How to detect separation (log every 10 steps).**
1. Weave-copy index on source frames and on Scroll 1 frames. Separation = target index rises, source index flat.
2. A domain probe: logistic regression on pooled activations just before depth fusion, source vs Scroll 1 tiles, refitted at each
   checkpoint; rising accuracy = the network is pulling the domains apart.
3. Swap test: run the adapted weights on source CT and compute LetterSeg centre strength and weave index there. Target collapsed but
   source not = the anchor was blind.
4. How often the projection fires (g_T . g_V < 0). Never firing plus a collapse = blind anchor.

**Cheapest decisive test (about 15 min GPU, inference only): the anchor-visibility test.** Take Scroll 1 checkpoints that collapsed
(`A2_r2/i5_s0..s3`, `A2/ls_s0_grad_foldA`, `A2/ls_s0_graddiv_foldA`, `A2_r2_high8/*`) and ones that improved (`A2*/oracle_*_n10`, good
`A2/i5_*` seeds), load their 35k weights into the weak model, run them on the 1,800 source tiles, compute source label loss and AP.
Spearman of source AP change against Scroll 1 agreement change over 30-60 checkpoints. If collapsed weights cost the source 0.05 AP or
more, the plain anchor has teeth. If source AP barely moves, the plain version is blind for exactly the reason the owner suspected, and
the plain run's result should not be read as evidence about the idea; repeat the test with style-matched tiles to see if visibility returns.

**Kills it.** Does not beat source-loss-alone by +0.05; or visibility stays near zero even with style matching.

### Idea 4 (about 12%). Make the handwriting model's gradient meaningful before using it: adversarially robust LetterSeg

**Mechanism.** Section 1.1 shows the gradient is adversarial noise. Image classifiers trained to resist small worst-case input
perturbations ("adversarial training") are known to acquire gradients that look like the thing they detect: following the gradient
draws the class. A LetterSeg trained that way should, when asked "more letters here", ask for letter-shaped strokes rather than
invisible noise, and the cheapest way for the ink model to supply letter-shaped strokes is from real ink, not from a rectilinear lattice
(much less so than now, at least).

**Procedure.** Retrain LetterSeg as now (`letterseg.py train`, 6,000 steps), but for each batch first find a perturbation delta of the
soft-ranked input with L2 norm up to epsilon (3 steps of projected gradient ascent on its own loss; epsilon about 0.5-1% of the frame's
norm) and train on X + delta. Everything else unchanged.

**Cheapest decisive test (about 1 h GPU for training, then CPU).** Rerun `pixgrad.py` with the robust weights. Pass if the cosine with
the truth direction rises from about 0.00 to at least 0.05 and 40 pixel steps raise agreement clearly above the random-step control in
4 of 6 regions. Only then try it as an ink-model gradient (with idea 3's anchor). It may also be a better tracer; check trace precision.

**Kills it.** Cosine stays under 0.02, or the robust model reads the standard map much worse (finds/names well below 146/97).

### Idea 5 (about 10%). Make the handwriting term conditional on the CT: reward the margin over a texture-only twin

**Mechanism.** Mesh costs the model nothing because it comes from texture, and texture is everywhere. For each training frame build a
*twin* from the same scroll and place that keeps the texture statistics but not the ink, and reward only the difference in score between
the real CT's map and the twin's map. Anything drawn from texture appears in both and cancels; the forced ink budget applies to both and
cancels; and the twin is the same scroll, so the model cannot treat it as another domain. It does not fix 1.1 (the remaining gradient may
still carry little truth), which is why it is ranked here, but as a *rating* it may be the first one that resists optimised maps.

**Twins.** (1) Local phase randomisation: in overlapping 2.5 mm windows of each plane keep the local Fourier amplitude, randomise the phase,
overlap-add (keeps fibre orientation, pitch, contrast; destroys letter shapes, letters are about 3 mm). (2) The same place 12-20 layers
deeper, past the ink surface (needs more layers fetched). (3) Blank intercolumn papyrus where it exists.

**Loss.** L = -[H(M(x)) - H(M(x~))] + mean-ink penalty on both, H = centre strength - 0.3 x naming entropy, LetterSeg frozen, twin redrawn each step.

**Cheapest decisive test (inference only, about 20 min).** Use the margin as a rating on the existing checkpoints against the dense
yardstick (the checkpoint list in `outputs/scoring_eval/HW/dense_holdout.json`). Every scorer so far ranks region 2's checkpoints at
Spearman 0.05-0.25. If the margin reaches 0.5 there, try it as a loss. Also check the twin: the standard model's map of it should be
nearly empty.

**Kills it.** Margin rating under 0.35 on region 2, or the standard model still paints the twin heavily.

### Idea 6 (about 8%). Language-model filter on the traces

**Mechanism.** The strongest prior not yet used in training is the Greek 5-gram model. A lattice read as letters gives strings like
HPTHPI, nearly impossible under the model; real text gives plausible strings. Keep traced letters only where LetterSeg's reading of the
line, decoded with the language model (beam search over the classes at its centres, in reading order), gives that letter a high posterior.

**Why low.** On the weak map LetterSeg names 8-13 of 161 letters correctly, so the strings are noise. Possibly useful as a round-2
filter, after a first round of tracing (idea 1) improves naming.

**Cheapest decisive test (CPU).** On round-1 adapted maps of r1, r2, r7 (on disk), trace precision with and without the filter.
**Kills it.** Precision gain under 10 points, or recall under a third of the unfiltered traces.

### Idea 7 (about 5%). Remove the forced ink budget; change optimiser and preconditioning

**Mechanism.** Sections 1.2-1.4: region-level soft-rank thresholds (computed every 100 steps over the whole half, detached) so frames with
little ink may stay dark; SGD instead of Adam; and a penalty that makes directions which change source predictions expensive
(mu sum_i F_i (theta_i - theta0_i)^2, F_i = mean squared gradient of the source loss, known as elastic weight consolidation).
**Why low.** These change *how* an uninformative gradient is expressed, not whether it is informative (1.1). Expect slower collapse, not gain.
**Cheapest test.** Region-level thresholds + SGD on r2, two seeds: does time-to-collapse lengthen? Worth running only to confirm the diagnosis.
**Kills it.** Same collapse timing as now.

### Not recommended
- More hand-made map penalties (spectral, TV, weave correlation, diversity of letters or shapes): each was worked around; a map-only
  term has no information about which strokes are in the CT, and 1.1 shows the score itself has almost none at the weak map.
- Training LetterSeg on mesh negatives: Idea 7a (scorer taught bare weave) shows the next exploit is found.
- A critic that sees CT and map: that critic is an ink model (the log's bitter-lesson argument stands).

---

## 3. What I would run first

**Idea 1's adaptation run: traces from the 30 most trustworthy frames of the whole scroll, adapted once, applied to all regions, against a
30-random-frame control (two seeds each, about 40 minutes of GPU).** Reasons: it uses the one channel that has worked (LetterSeg's
outputs as labels), its CPU gate is already measured (selection lifts trace precision from 0.40 to 0.57, the level at which tracing
helped in regions 1 and 2), it exploits the strongest fact in the log (the correction is scan-wide, so a few good frames anywhere are
enough), and it does not depend on the handwriting gradient, which section 1.1 shows is uninformative at the weak map.

Alongside it, 15 minutes for **idea 3's anchor-visibility test**, because the plain version of the owner's proposal is being run now and
this test says how to read its result: if collapsed weights do no measurable damage on the source scrolls, a null result from the plain
version says nothing about the idea, and the style-matched version is the one to try. And whatever the plain run shows, compare it with
source loss alone; section 1.1 predicts most of any gain will be there.
