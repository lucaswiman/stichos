# Getting a useful gradient from a handwriting model into an ink model: an outside view

Written 2026-11-19 by a fresh reviewer, at the team's request, to test whether the pessimism about the handwriting gradient is premature.

**What this is based on.** `EXPERIMENTS.md` (all of sections 7, 9 and "Is the handwriting model good enough?"), the code in `code/scorer_loss/` and `code/letters_truth/`, and the weights, maps and logs already saved under `outputs/scorer_loss/`. I trained nothing and used no GPU. I did run about fifteen small CPU checks on the saved files; every number marked **(new)** comes from them. Scripts and raw output are in `outputs/fable_suggestions/gradient_ideas_checks/`.

**How far to trust the new numbers.** The CPU checks that run the ink model use two 1 cm crops per region and plain 128 px tiling, not whole regions with overlapped tiles. They reproduce the known results (region 1's three hand-labelled letters applied to regions 3 / 4 / 6: +0.12 / +0.27 / +0.21 on my crops, +0.22 / +0.26 / +0.24 in the log; tracing run inside region 3: -0.14 and -0.33 on my crops, -0.18 and -0.23 in the log), so the direction of every effect below should hold, but the sizes need confirming with `apply_weights.py`. The commands are in section 4.

**Terms.**
- *Weak model*: the ink model trained on three other scrolls, never on Scroll 1 (`L3/ckpt/main/step01200.pt`).
- *Agreement*: correlation of a map with the standard model's map, per 4.9 mm tile, both blurred 0.1 mm. All "+0.1" figures are changes in agreement against the unadapted weak model.
- *Weave-copy index*: largest correlation of a map with band-passed CT; about 0.1 for honest maps, 0.3 to 0.6 for collapsed ones.
- *Tracing*: the handwriting model (LetterSeg) marks ink and background on the current map, and the ink model is trained on those marks with the ordinary ink loss. No gradient passes through the handwriting model. *Refreshed* tracing redoes the marks at every step.
- *Handwriting gradient*: the ink model is trained to raise a handwriting model's score, with the gradient passing through the handwriting model.
- *First layer*: the ink model's depth-fusion layer (`depth_fusion.*`, 7,425 weights): two banks of 3 x 3 x 3 filters over the 17 CT planes, plus an attention over depth. It decides which fine 3-D texture of the CT counts as evidence in each plane. The remaining 27,648 trainable numbers are the gains and offsets of the 2-D network's normalisation layers.
- *Update*: adapted weights minus starting weights. *Cosine* between two updates: +1 same direction, 0 unrelated.
- *Label direction*: the average of the 46 updates that were fitted to real letters (3 letters, 10 letters, whole half) in regions 1 to 7, first-layer part only.

---

## Short version

1. **Everything the adaptation does happens in the first layer, and the correct change is one direction.** Keeping only the first-layer part of an update reproduces the whole benefit of real letters and the whole collapse; the other 27,648 numbers do nothing (new). A step of length 0.3 to 0.6 along the average label direction of *other* regions gives +0.13 to +0.18, as much as ten letters traced in the region itself (new). The search is for one direction among 7,425 weights, not for a point among 35,073.
2. **The collapse is a matter of direction, not of step size or noise.** Random updates of the same size leave the map intact; a quarter of a collapsed update already costs 0.14 (new). Collapsed runs point in directions unrelated to each other and to the label direction (cosine 0.01 and 0.03; label-fitted runs from different regions: 0.25) (new).
3. **How far a run moved along the label direction predicts its result**, with rank correlation 0.88 over all 168 saved runs in regions 1 to 7, the direction being taken from other regions (new). Every label-type method moves along it (tracing: cosine +0.43 to +0.48 for the family average, every single run positive). The Idea 5 gradient moves along it where the map is readable (region 1: +0.28) and not elsewhere (regions 3, 4, 5, 7: 0.00 to +0.04). The LetterSeg centre-strength gradient does not, anywhere (+0.03, -0.02, +0.03).
4. **The handwriting model is right where the map is readable, in either form, and that is enough, because the fix is the same over the whole scan.** Region 1's *label-free* tracing weights improve regions 3, 4 and 6 by +0.13 to +0.26 on my crops, as much as region 1's three hand-labelled letters, although tracing run inside those regions gives -0.33 to +0.02 (new). The average of region 1's Idea 5 gradient runs gives +0.12 on region 3 and +0.22 on region 4; the average of region 2's gives -0.06 and +0.09 (new).
5. **Averaging the fits works without choosing a place.** The true fix is shared; mistakes differ from place to place. A step along the plain average of the *other five* regions' label-free tracing updates (the tested region's own left out, the regions where tracing fails in place included) gives +0.10 / +0.22 / +0.19 on regions 3 / 4 / 6 (three hand-labelled letters: +0.12 / +0.27 / +0.21) (new). And agreement between the fits tells without labels which to trust: the two regions whose updates agree most with the rest are regions 1 and 2 every time, the right ones (new).
6. **The owner's anchor on other scrolls cannot work in its plain form, for three measured reasons** (section 2): in the anchored runs the handwriting gradient is 20 to 100 times larger than the anchor gradient; weights that fix Scroll 1 make the other scrolls *worse* (label AP -0.07 to -0.16), so an anchor that binds also blocks the fix; and one kind of collapse (Idea 5's on region 2) raises the other scrolls' ink loss by only +0.008, less than a true fix does, so the anchor does not see it. The idea survives in a different place: use the known-good labels to check and shape the *update rule*, and put the anchor on the target scroll itself.
7. **First experiment** (section 4): confirm points 1, 4 and 5 on whole regions with weights that already exist (no training, about ten GPU minutes), then run tracing with only the first layer trainable in every region, average the updates, and step along the average. The handwriting gradient comes second, started from the map this produces (idea 3).

---

## 1. Diagnosis: why the gradient finds mesh

### 1.1 Where the adaptation acts (new)

Change in agreement on two crops per region, when only part of a saved update is applied:

| Saved update | All 35,073 | First layer only (7,425) | Everything else (27,648) |
|---|---|---|---|
| 10 traced letters, fitted and tested on region 2 | +0.159 | +0.167 | +0.001 (encoder), -0.003 (decoder) |
| Region 1's three hand-labelled letters, tested on region 4 | +0.274 | +0.267 | -0.004 |
| Region 1's refreshed traces (label-free), tested on region 4 | +0.250 | +0.249 | -0.006 |
| LetterSeg gradient, collapsed, region 2 | -0.168 (weave-copy 0.38) | -0.173 (0.40) | -0.004, -0.002 |
| Idea 5 gradient, collapsed, region 2 | -0.208 | -0.211 | -0.002 |
| LetterSeg gradient, collapsed, region 7 | | -0.394 (0.43) | -0.016 |

Inside the first layer, for the ten letters on region 2: the second filter bank alone (`depth_fusion.features.3.weight`, 6,912 weights) gives +0.140, the first bank (432 weights) +0.023, the layer's normalisation and depth attention (81) +0.004.

So the adaptation is a re-tuning of small 3-D filters with a reach of 5 voxels (48 um), which is the scale at which the log found the ink signal to live (under 70 um) and the fine fibre texture too. The 2-D network that turns that evidence into strokes is not adapted in any useful or harmful way.

### 1.2 The correct change is one direction, shared by the whole scan (new)

Moving the first layer along the average label direction of the *other* regions (39 runs; the tested region's own runs left out), nothing else changed:

| Length of the step | Region 2 crops | Region 3 crops |
|---|---|---|
| 0.3 | +0.142 | +0.141 |
| 0.6 | +0.129 | +0.176 |
| 1.0 | +0.093 | +0.166 |
| 1.5 | +0.062 | +0.083 |
| random direction in the layer, length 1.0 | -0.024 | -0.022 |

For scale, a single 100-step run moves the first layer by about 0.8 to 1.0; the average of the 46 label-fitted updates has length 0.54, so about half of a label-fitted run's movement lies along this direction. Label-fitted updates agree with each other across regions (cosine 0.25 run to run; the part common to all runs is 43% of the first filter bank's change and 28% of the second's, against 2% for unrelated updates; for collapsed runs it is 4%). This is the precise form of the log's finding that three letters fix the scan wherever they are.

It is not a simple physical knob: the label direction is not a gain, a depth shift or a sharpening of the filters (together these explain 48% of the first bank's change against 26% by chance), and it moves Scroll 1's first-layer output *away* from the statistics the rest of the network saw in training (distance 1.9 to 2.3 before, 3.2 to 5.0 after), so matching feature statistics to the other scrolls would not find it. Nor is it a simple change of the CT input: with the weak model unchanged, in-plane rescaling (0.75 to 1.5), depth shifts (2 and 4 planes either way), depth stretching and a slight blur all do nothing or harm; only sharpening the CT helps, by +0.04 to +0.05 on all four crops tried (unsharp mask, sigma 1.5 or 3 px, amount 1; `input_knobs.py`), which matches the log's +0.03 to +0.04 from removing coarse structure and is a free, small, separate gain.

### 1.3 The collapse is a direction too, and a different one each time (new)

Region 2 crop, starting agreement 0.464, weave-copy 0.063:

| First-layer and other weights changed by | Agreement | Weave-copy |
|---|---|---|
| the collapsed LetterSeg-gradient update (length 2.2 over all weights) | 0.202 | 0.462 |
| the same update with its entries shuffled within each tensor (two draws) | 0.498, 0.454 | 0.080, 0.090 |
| random noise of the same size per tensor (two draws) | 0.463, 0.463 | 0.097, 0.070 |
| half of the collapsed update | 0.242 | 0.384 |
| a quarter of it | 0.323 | 0.241 |
| the collapsed Idea 5 update / the same shuffled | 0.040 / 0.432 | 0.264 / 0.093 |

- It is not drift under a noisy gradient (the log's suspicion for LetterSeg, because the objective "hardly moved"): random movement of that size is harmless.
- It is not a late instability or too large a step: the first quarter does half the damage. A lower learning rate or early stopping only makes a smaller collapse.
- Inside the first layer, collapsed runs have pairwise cosine 0.013 with each other and 0.027 with label-fitted runs. There is not one mesh direction to detect or project out; there are many, which is why the fixed weave penalty was worked around and why "sign and depth group vary by seed".

### 1.4 What each method contributes along the label direction (new)

First-layer part of the saved step-100 updates, regions 1 to 7. A family is all saved runs of one method. "Family average" is the cosine between the average update of the family and the label direction; an unrelated average would give about +-0.013.

| Method | Runs | Family average | Single runs (mean; range) |
|---|---|---|---|
| Yes/no confirmation of the weak map's strokes (uses the truth) | 24 | +0.82 | +0.45; +0.06 to +0.67 |
| Refreshed traces (label-free) | 9 | +0.48 | +0.27; +0.05 to +0.53 |
| Static traces, one round (label-free) | 21 | +0.43 | +0.22; +0.06 to +0.42 |
| Labels from the tracer trained on other scrolls | 9 | +0.40 | +0.24 |
| Plain pseudo-labels | 7 | +0.27 | +0.18 |
| Idea 5 gradient, no anchor, one run per region | 7 | +0.19 | +0.09; region 1 +0.28, region 2 +0.12, region 6 +0.13, regions 3, 4, 5, 7 0.00 to +0.04 |
| Idea 5 gradient + coarse-agreement anchor | 7 | 0.00 | 0.00 |
| LetterSeg gradient (centre strength + naming entropy; alone, with the diversity terms, with traces added) | 18 | +0.05 | +0.015; by region +0.03, -0.02, +0.03 |
| Idea 5 gradient on block-shuffled CT (control) | 2 | -0.05 | |

Over all 168 runs, the projection of a run's first-layer update on the label direction of *other* regions has rank correlation 0.88 with the run's change in agreement (within tracing 0.71 to 0.80, within pseudo-labels 0.96, within Idea 5 + anchor 0.93).

Three things follow.
- A gain is movement along the label direction; a loss is movement in some other direction to which the map is sensitive. Tracing has the first and little of the second. The handwriting gradient has much of the second, and of the first only where the map is readable.
- The Idea 5 gradient is not wrong everywhere. In region 1 it has more of the label direction than a single pseudo-label run. The log's "region 1 was the exception" is the same fact.
- The LetterSeg centre-strength objective carries no trace of the label direction even in region 1. It is the wrong objective, not an unlucky run. Averaged over 18 runs in three regions its update is still harmful (-0.09 at length 0.3, -0.22 at 0.6 on region 3) (new).

### 1.5 The mechanism

The pieces, in the order the gradient meets them:

1. **What the handwriting model is shown.** A 1 cm frame is rank-normalised: everything below the frame's top-28% value becomes 0, everything above its top-5% value becomes 1. On the weak map that hides 45 to 53% of the true ink, and of what remains visible only 21 to 40% (the graded band, where all of the gradient flows) and 30 to 67% (the saturated top) is true ink; in regions 3, 4 and 6 the visible picture is at most 40% real (new, `rank_view.py`). On such a picture the handwriting models cannot tell real strokes from false ones (the log: stroke AUROC no better than a blur; letters found at the chance rate; 8 of 161 named).
2. **What the objective asks.** The objectives count stroke-like or letter-like evidence over the frame (40 strongest centres; a frame score). The question the gradient therefore answers is: which change raises stroke-shaped contrast in this picture?
3. **What the trainable weights can do.** They cannot place a stroke. The 2-D network is in effect fixed, and the first layer sees 48 um. All an update can do is change which fine 3-D texture counts as evidence, everywhere at once.
4. **Which texture wins.** Ink texture is faint (the weak map rises by about 0.06 on a spread of 0.14), covers 13 to 24% of the surface, and raising it helps the score only where the downstream network already turns it into something letter-like. Fibre texture is strong, covers the whole surface, and comes as straight ridges of stroke width on two axes, which is what the letter models respond to (the first score design "fired on stroke-like blobs"; on a grid LetterSeg's naming stays at its prior). A count over the frame favours the texture that is everywhere, which is why collapsed maps have no gaps between the lines.
5. **Nothing pushes back.** No term refers to the CT. And where a second term was added (pseudo-labels, traces, the anchor on other scrolls), the handwriting gradient was 10 to 100 times larger: its size before clipping is 9 to 85 (median per arm), against 0.4 to 0.8 for every ink-loss arm (new, `gradient_sizes.py`, from `train.json`). "Gradient + traces" (11.6 against 0.4 for traces alone), "pseudo-labels + 0.3 x Idea 5" (8.6 against 0.45) and the anchored runs (target 70 against anchor 0.57 at step 1; medians 12 to 18 against 0.6) were, in direction, the handwriting gradient alone.

Where the map is already mostly real (region 1: 67% of the saturated marks), "sharpen what is there" and "raise the ink texture" are the same request, and the Idea 5 gradient moves along the label direction. Elsewhere they are different requests and the gradient follows the first.

### 1.6 What in the log supports or contradicts this

Supports: the collapsed maps are the weave (correlation 0.3 to 0.6 with band-passed CT); removing the coarse lattice from the input does not stop it (the weave is rebuilt from fine texture, which is what a first-layer change does); real labels and pseudo-labels reduce fibre-scale structure and the Idea 5 gradient does not; region 1's weights transfer and region 2's do not; the scorer rates the maze below the starting map on region 1 and level with it on region 2; frame selection and the better half of region 2 did not help (the direction is wrong on average there, not merely noisy: the average of region 2's saved Idea 5 runs is still harmful on region 3); tracing works where its marks are 43 to 61% real.

Qualifies the log: "the damage looks like drift under a noisy gradient" (1.3 says no); "tracing does not generalise" (it does not generalise when run in place; its weights from readable regions do, section 3 idea 1); "nothing tells us which region is a region 1" (agreement between regions does, at least on these six).

Not explained by me: why region 7's refreshed-trace weights, mildly helpful at home (+0.07), are harmful on region 3 (-0.23) and neutral on regions 4 and 6 (+0.01, +0.02). Among regions 1, 2 and 7, which were traced with the same LetterSeg model, region 7's updates agree least with the label direction (+0.34 against +0.53 and +0.45). It is a warning that a marginal region is not a safe source.

### 1.7 A cheap measurement that would settle it

At the starting weights, with no update, average the gradient of each objective over 64 frames in each of the nine regions, first-layer weights only, and take its cosine with the label direction (saved as `gradient_ideas_checks/label_direction_depth_fusion.npz`, one array per `depth_fusion.*` key, and `..._without_rK.npz` with region K's runs left out). Objectives: Idea 5; LetterSeg centre strength; the arrangement contrast now being tried; refreshed tracing; plain pseudo-labels. About 9 x 5 x 64 backward passes, ten GPU minutes. The diagnosis predicts: tracing clearly positive in every region with text; Idea 5 positive in regions 1 and 2 and near zero elsewhere; LetterSeg centre strength near zero everywhere. If instead the handwriting gradients are positive everywhere at the first step, the collapse is something the steps add later, and averaging many frames per step would cure it. The same file scores any future Scroll 1 run in a second, without making a map.

---

## 2. The owner's proposal: what the saved weights already say

The proposal: add to the handwriting gradient on Scroll 1 a term on labelled tiles of the other scrolls, so that the same update must keep reading known letters correctly. The owner's worry: the model may learn which scroll to draw mesh on.

I applied saved Scroll 1 updates to 18 labelled tiles of the three other scrolls (6 each; start: label AP 0.574, ink loss 0.603) (new):

| Weights fitted on Scroll 1 | Effect on Scroll 1 | Other scrolls: label AP | Other scrolls: ink loss |
|---|---|---|---|
| 10 traced letters, region 2 | fix | -0.068 | +0.022 |
| 3 hand-labelled letters, region 1 | fix | -0.088 | +0.027 |
| whole half traced, region 7 | fix | -0.103 | +0.059 |
| 10 traced letters, region 1 | fix | -0.160 | +0.061 |
| label-free traces, region 1 | fix | -0.016 | +0.039 |
| Idea 5 gradient, region 2 | collapse | -0.089 | +0.008 |
| LetterSeg gradient, region 7 | collapse | -0.157 | +0.042 |
| LetterSeg gradient, region 2 | collapse | -0.203 | +0.068 |
| LetterSeg gradient, region 1 | collapse | -0.198 | +0.070 |
| Idea 5 gradient, region 3 | collapse | -0.233 | +0.090 |
| shuffled update (control) | none | -0.016 | +0.013 |

Eighteen tiles is a small sample, but the pattern does not need a fine reading:

1. **The fix is specific to the scan.** Every set of weights that reads Scroll 1 better reads the other scrolls worse. With one shared first layer, "fix Scroll 1" and "stay right on the others" pull against each other, so an anchor strong enough to bind also blocks the fix. The honest design is one first layer per scroll and everything else shared; then an anchor on other scrolls constrains nothing in Scroll 1's layer.
2. **The anchor does not separate fixes from collapses.** Ink-loss increases: fixes +0.022 to +0.061, collapses +0.008 to +0.090. The Idea 5 collapse on region 2, which takes Scroll 1's agreement from 0.46 to 0.04, is the *least* visible row. This is the owner's worry, already present in existing weights: there are changes that ruin Scroll 1 and leave the other scrolls' loss almost untouched. The weak model's features differ enough between scans for that, before any training against an anchor.
3. **Scale.** In `train_ls_s0_gradanch_foldA.txt` the target gradient is 8 to 70 and the anchor gradient 0.4 to 1.1. As run, the anchor is a few percent of the update; at ten times the weight it is still the smaller part.

Predictions for the runs in progress: the anchored arms collapse like the unanchored ones; `anchonly` changes Scroll 1 little. (The first result to appear while I wrote, `arr_r1.txt`, fits: arrangement contrast -0.33 without the anchor and -0.34 / -0.28 with it.) Two controls would make the result interpretable whichever way it falls: (a) normalise each term's gradient to length 1 before adding them; (b) "anchor + 10 traced letters", to see how much of a true fix a binding anchor destroys.

**How to detect the model treating the scrolls differently.** `anch_eval.py` already measures the right pair: change on Scroll 1 (agreement, weave-copy) against change on held-out tiles of the other scrolls (label AP, weave-copy). The table above gives the reference points: a split looks like the Idea 5 row (Scroll 1 ruined, other scrolls' loss within +0.01); a true fix costs the other scrolls +0.02 to +0.06. Add the correlation of each scroll's map with its own starting map, which shows a split even when losses are flat.

**How to design an anchor the model cannot escape.** Not by a loss on other scrolls with shared weights, for reasons 1 and 2. The check has to be on the same CT as the push, or on the rule instead of the weights:
- on the target scroll itself: its own surest letters as the known-good labels (idea 2), or the independent fits from other parts of the same scroll (idea 1);
- on the rule: use the labelled scrolls, each with the model that was trained without it, to measure whether a given label-free update points toward that scroll's true labels, and keep only what does (idea 5). The rule is shared; no weights are, so there is nothing for the model to split.

---

## 3. Ideas, ranked

"Chance" is my estimate that the idea gives a repeatable gain of at least +0.05 with no harmful region, in the regions where today's label-free recipes fail (3, 4, 6), without labels from Scroll 1.

| # | Idea | Chance | New code |
|---|---|---|---|
| 1 | Fit by tracing in many places independently, first layer only; average the updates; step along the average | 70% | small |
| 2 | The scroll's ten surest letters as its own known-good labels | 40% | small |
| 3 | Handwriting gradient as a second stage: from a readable start, first layer only, balanced against an anchor on the same scroll | 35% | small |
| 4 | A better tracer taught by the labelled scrolls: planted handwriting on hand-verified blank background | 35% | medium |
| 5 | The owner's proposal across scrolls, strongest form: check the update against true labels on the other scrolls | 20% (plain form under 10%) | medium |
| 6 | A family of first layers fitted to labelled scrolls; the handwriting model only chooses among them | 20% | medium |
| 7 | Blank bands between the lines of writing as background labels on the target | 20% | small |

For all of them: **train only `depth_fusion.*`** (in `a2_common.load_model`, `ok = n_.startswith("depth_fusion.")`). Nothing is lost (1.1), and every run can then be compared, averaged and scored in one 7,425-number space.

How they fit together: ideas 1 and 2 make the map readable without labels; idea 3 is where a true handwriting gradient gets a fair test, from that map; ideas 4 and 7 make tracing right in more places; ideas 5 and 6 are the two ways the other scrolls' known-good labels can enter without the conflict measured in section 2.

### Idea 1. Fit in many places, average the first-layer updates, step along the average

**Mechanism.** The correct change is one direction shared by the whole scan (1.2). Tracing finds a good part of it wherever the map is readable, with no gradient through the handwriting model, so nothing ascends a score and nothing can run away. Where the map is not readable, tracing makes mistakes, but mistakes made in different places point in different directions and the shared part does not. Averaging keeps what is shared; agreement with the average says which fits to trust.

**Evidence (new).**
- Label-free tracing weights carried from one region to another, change on two crops of the target region:

| Weights fitted on (label-free unless noted) | Region 3 | Region 4 | Region 6 |
|---|---|---|---|
| region 1, three hand-labelled letters (reference) | +0.124 | +0.274 | +0.214 |
| region 1, refreshed traces, seeds 0 / 1 / 2 | +0.150 / +0.130 / +0.128 | +0.250 / +0.237 / +0.259 | +0.190 / +0.194 / +0.173 |
| region 1, three rounds of static traces | +0.154 | +0.224 | +0.196 |
| region 2, one round of static traces | +0.085 | +0.166 | +0.117 |
| region 7, refreshed traces | -0.228 | +0.006 | +0.016 |
| the region's own static traces | -0.137 | +0.008 | -0.014 |
| the region's own refreshed traces | -0.325 | +0.020 | -0.009 |

- The average of the six regions' tracing updates has cosine +0.51 with the label direction, as good as the best single region (region 1: +0.53; region 3: +0.14), and +0.44 to +0.53 with any one region left out.
- Agreement without labels: for region 3 held out, each other region's cosine with the average of the rest is region 2 +0.58, region 1 +0.52, region 7 +0.48, region 6 +0.39, region 4 +0.37. The two most agreeing are regions 1 and 2. Over all 27 tracing runs, a run's agreement with the other regions' average has rank correlation 0.62 with its result at home and 0.73 with its cosine to the label direction.
- A step along the average of the *other five* regions' tracing updates, first layer only (the tested region's own fits are never used; `avg_traces_step.py`):

| Direction | Length | Region 3 | Region 4 | Region 6 |
|---|---|---|---|---|
| plain average of the five | 0.3 | +0.099 | +0.168 | +0.150 |
| plain average of the five | 0.6 | +0.100 | +0.221 | +0.191 |
| plain average of the five | 1.0 | +0.067 | +0.214 | +0.192 |
| average weighted by agreement with the rest | 0.6 | +0.105 | +0.224 | +0.195 |
| average without the least agreeing region | 0.6 | +0.104 | +0.220 | +0.191 |
| average of the two most agreeing regions (regions 1 and 2 each time) | 0.6 | +0.139 | +0.240 | +0.184 |
| for comparison: region 1's three hand-labelled letters | | +0.124 | +0.274 | +0.214 |
| for comparison: tracing run in the region itself | | -0.14, -0.33 | +0.01, +0.02 | -0.01, -0.01 |

- With the tested region's own fits included and no step-length choice (the plain average of all six regions' saved updates, applied as is): region 3 +0.06 (static) and +0.04 (refreshed), region 4 +0.04 and +0.18 (`avg_traces.py`).

**Procedure.**
```
theta0 = weak model;  trainable = depth_fusion.* only (7,425 weights)
for each area a of the scroll (here: the nine regions, or halves of them):
    run refreshed tracing from theta0 on frames of a, 100 steps, Adam 1e-3:
        z = frame_logits(model, CT_a, frame)             # [1024,1024], with grad
        t = LetterSeg(soft_rank(area_pool(sigmoid(z), 192))).ink, upsampled, DETACHED
        labels: ink where t >= 0.6, background where t <= 0.1, else none
        loss = l3_train.loss_fn(z, labels)               # = --loss ls --lsctr 0 --lscert 0 --lslab 1
    u_a = first-layer weights after - before             # one vector of 7,425 numbers per area
agreement_a = cosine(u_a, mean of u_b over b != a)
keep the areas whose agreement is in the upper half (or weight each by its agreement)
d = mean of the kept u_a, scaled to length 1
for s in (0.2, 0.4, 0.6, 0.8, 1.0):
    rate the map of theta0 + s*d on frames from all areas with a frozen label-free rating
    (LetterSeg shape diversity or Idea 5; nothing is optimised against the rating, there are five candidates)
theta1 = theta0 + s_best*d ; repeat from theta1 (the maps are better, so more areas are readable)
```
The rating is used here as a judge among five maps of one honest family, the role in which the log finds it reliable (shape diversity ranked non-collapsed maps at 0.97, 0.97 and 0.60).

**Cheapest decisive test.** Section 4, steps 1 to 3: first with existing weights only, then nine short tracing runs.

**What would kill it.** On whole regions, the step along the average of the other regions' tracing updates gives under +0.05 on regions 3, 4 and 6; or the label-free rating picks a step length that loses what the truth-picked one gains; or, with only the first layer trained and fresh runs in all nine regions, the average is no better than a single region picked at random.

**Open points.** The six regions used two LetterSeg models (regions 1, 2, 7 one, regions 3, 4, 6 the other), and updates made with the same LetterSeg agree a little more with each other; the agreement rule should be rechecked with one tracer. Regions 8 and 9 (text in one half only) and region 5 (mostly empty) were not part of this. The same test can be run on the three other scrolls with their leave-one-out models and hand labels, which is the closest thing available to an unread scroll.

### Idea 2. The scroll's ten surest letters as its own known-good labels

**Mechanism.** Three to ten correct letters anywhere fix the scan. The handwriting model cannot read the weak map as a whole, but it does not have to: it has to be right about a handful of places out of the whole scroll. This is the owner's "pick the right ink out of this known-good label" with the known-good label on the same scroll, so there is no second scroll for the model to treat differently.

**Evidence (new).** LetterSeg's stored detections on the weak maps of six regions, ranked by centre strength over all regions together: of the top 5, 5 sit on a verified letter; top 10, 9; top 20, 16; top 40, 28 (all 152 stored: 83). In the 4 mm boxes around the top 10, the traced ink is 68% real and the traced background 89% right (the regime where tracing helped was 43 to 61%); the top ten come from regions 1, 2, 4 and 6. Only 4 of the 10 are named correctly; only the places are used.

**Procedure.** Run LetterSeg over the weak map of every region (`letterseg_eval_lib.infer`). Take centre peaks as in `letterseg_eval.read`, rank by centre strength over the whole scroll, keep the top K = 10. Label file per region (uint8, 0 none / 1 background / 2 ink): inside a 416 px box on each kept peak, ink where LetterSeg's ink output is at least 0.6 and background where it is at most 0.1; nothing outside the boxes. Train with `--loss oracle --labfile`, first layer only (`a2_adapt.py` trains on one half of a region, so use the detections that fall in it). Carry the weights everywhere.

**Cheapest decisive test.** K = 5, 10, 20, two seeds; regions 2 and 4 hold most of the top detections, so two label files and twelve 100-step runs, then `apply_weights.py` on all regions. Under an hour.

**What would kill it.** Gain under +0.05 on the regions the weights are carried to, or no better than the same number of boxes placed at random on the weak map.

### Idea 3. The handwriting gradient as a second stage

**Mechanism.** The Idea 5 gradient moves along the label direction in proportion to how readable the map is (region 1 +0.28, regions 3, 4, 7 about 0). After idea 1 or 2 the whole scroll is at the level where region 1 started or better. Start the gradient there, give it only the first layer, hold it with an anchor on the same scroll, make the anchor's gradient the larger of the two, and average the handwriting gradient over frames from different regions, because part of its error differs from place to place.

**Evidence (new, `avg_gradient_runs.py`).** Averages of saved Idea 5 runs, first layer only, as a step of length 0.3, on regions 3 / 4: region 1's runs +0.12 / +0.22; one run from each of seven regions, six of which lose at home, +0.01 / +0.14; region 2's runs, every one of which loses at home, -0.06 / +0.09 (a single one of them, as is: -0.32 / -0.19). So averaging over places removes most of the harm of the Idea 5 gradient and recovers part of a gain even from the weak start. It does not do so for the LetterSeg centre-strength gradient (average of 18 runs: -0.09 / -0.04 at length 0.3, -0.22 / -0.08 at 0.6), whose objective I would drop.

**Procedure.**
```
start: theta1 from idea 1 (for a first test: A2/ls_s0_online_foldA/step100.pt via load_model(ckpt=...))
trainable: depth_fusion.* only
anchor labels, made once from the start map: boxes around the 20 strongest LetterSeg centres of the training area, as in idea 2
each step:
    g_a = gradient of the ink loss on 32 crops (128 px) of the anchor labels
    g_h = gradient of  -Idea5(frame)   (frozen scorer; gradient through soft_rank and pooling; NOT LetterSeg centre strength)
          averaged over 4 frames taken from different regions
    g_h = g_h - min(0, <g_h, g_a>) / <g_a, g_a> * g_a      # drop the part that undoes the anchor
    step on  g_a/|g_a| + alpha * g_h/|g_h|,  alpha in {0.1, 0.3}
```

**Cheapest decisive test.** Regions 1, 2 and 7 from their own tracing weights, alpha 0, 0.1, 0.3, two seeds: 18 runs of 100 steps. Compare with alpha = 0 (anchor alone).

**What would kill it.** No alpha beats alpha = 0 in at least two of three regions, or any run collapses from a start at agreement 0.6. That would mean the gradient adds nothing that tracing does not already give, at any map quality reachable without labels.

### Idea 4. A better tracer, taught by the labelled scrolls

**Mechanism.** Tracing fails where LetterSeg confirms false strokes (stroke AUROC 0.47 to 0.58 in regions 3, 4, 6). The log's own diagnostic shows why: LetterSeg was trained on handwriting planted into weak-map crops of Scroll 1 that contain real, unlabelled ink counted as "not ink"; with that ink left out of the loss (using the standard map) the planted model rose from 0.61 / 0.67 to 0.71 / 0.80, the level at which a tracer's labels trained the ink model as well as ten letters. The other scrolls offer the same cure without Scroll 1: their hand labels say, for about 10% of the pixels, "this is ink" or "this is certainly not". That is where known-good labels teach the handwriting model itself to pick the right ink.

**Procedure.** Train LetterSeg as now, with these changes to `letterseg.Gen.batch` and `loss_fn`:
```
noise N    : a 512 px tile of outputs/scorer_loss/xscroll/P_loo.npy (weak map of an other-scroll tile from the model trained
             without that scroll), area-pooled to 96 px          # the right "unseen scroll" texture, none of Scroll 1
hand label : lab.npy of the same tile pooled to 96 px -> real_ink (2), real_bg (1), unknown (0)
page       : pages.Pages sample at 96 px, clean strokes C, planted with the measured depth profile (as LS_GEN=v2)
X          = soft_rank(N + planted(C))
ink target = C or real_ink ;  loss computed only where real_bg or real_ink     # nowhere else do we know what the paper is
class and centre targets from the planted letters, same mask, switched off within one letter of real_ink
```
Fine-tune from `foldA.pt` for 3,000 steps; keep a checkpoint every 300 (the cross-scroll tracer overfitted within 400).

**Cheapest decisive test.** `confirm_bench.py` and the label precision table on regions 1, 2, 3, 4, 6, 7. Training is minutes.

**What would kill it.** Stroke AUROC on regions 3, 4, 6 not above 0.70 (the cross-scroll tracer already reaches 0.65 to 0.70 there), or traced ink under 45% real there.

### Idea 5. The owner's proposal across scrolls, in its strongest form

**Mechanism.** Section 2 shows that other-scroll labels cannot police Scroll 1's *weights*. They can police the *rule*. Each labelled scroll has a model trained without it (`L3/ckpt/no0814_s0` and so on), which stands to that scroll exactly as the weak model stands to Scroll 1. On those three scrolls we can compute, for any label-free update, whether it points toward what the true labels ask. A rule that points the right way on three scrolls it has never seen, each through its own model, has no shared weights in which to hide a per-scroll trick.

**Procedure.**
```
for scroll k in (0814, 0841, 0009B), model theta_k = trained without k, first layer trainable only:
    for 200 labelled tiles x of k (ct [512,512,16], lab [512,512]):
        P     = sigmoid(model(x))                                   # [512,512]
        g_sup = grad of l3_train.loss_fn(P, lab)                    # what the true labels ask
        g_r   = grad of the label-free rule under test on the same tile, e.g.
                  tracing (LetterSeg on soft_rank(area_pool(P, 96)), as --anchlet does),
                  -Idea5, -LetterSeg centre strength, arrangement contrast
        record cosine(g_r, g_sup) per tile, cosine(sum g_r, sum g_sup), and per tensor t of the layer
               c_t = <g_r,t , g_sup,t> summed over tiles / <g_r,t , g_r,t> summed over tiles
keep a rule only if cosine(sum g_r, sum g_sup) > 0.1 on all three scrolls
optional mask: m_t = max(0, c_t) averaged over the three scrolls; on the target use m_t * g_r,t
```
Then run the surviving rule on Scroll 1 with its own first layer, no anchor loss on other scrolls at all.

**Cheapest decisive test.** The audit alone: 3 scrolls x 4 rules x 200 backward passes on 512 px tiles, about fifteen minutes. It needs no Scroll 1 data and no standard map, so it is also the only check here that would still exist on a truly unread scroll.

**What would kill it.** No handwriting-gradient rule passes on all three scrolls (I expect tracing to pass and LetterSeg centre strength to fail). That would close the gradient route at this map quality on every scroll we can check, and leave tracing.

**The plain form** (shared weights, ink loss on other scrolls added to the handwriting gradient): under 10%, for the reasons in section 2. If it is kept, normalise the two gradients, and give each scroll its own first layer.

### Idea 6. A family of first layers; the handwriting model only chooses

**Mechanism.** The fix is a change of the first layer specific to the scan. Fit the first layer separately to each labelled scroll (and to halves of each, and to copies with altered resolution or depth spacing, to widen the family). Every member is a first layer that reads real letters in some scan. For a new scan, search only among mixtures of the members. The handwriting model rates a handful of candidate maps and never drives a gradient into the filters, so it cannot ask for mesh; and the known-good labels enter as the directions the first layer is allowed to move in.

**Procedure.** From the weak model, for each source k: `u_k` = first-layer update after 300 steps of the ordinary ink loss on k's labelled tiles alone. On the target: first layer = start + sum over k of `c_k * u_k`; choose `c` on a coarse grid (each `c_k` in 0, 0.5, 1) by the label-free rating.

**Cheapest decisive test.** With the standard map as truth: is there any point of the grid that improves Scroll 1 by +0.05? Three to nine short fits and a few dozen maps, about half an hour. Also, at no cost: the cosine between each `u_k` and the label direction.

**What would kill it.** The best grid point, chosen with the truth, gains under +0.05: the other scrolls' differences do not span Scroll 1's.

### Idea 7. Blank bands between the lines as background labels on the target

**Mechanism.** The weak model's worst habit is ink on blank papyrus, and mesh fills the whole surface. Lines of writing repeat at a fixed pitch, and a band between two lines is blank papyrus with the same weave as the line next to it. Labels saying "no ink here" on the target scroll are an anchor on the right CT, and they contradict mesh directly.

**Evidence (new, crude).** A two-number fit (pitch between 5.4 and 8.3 mm, phase) to the row profile of the weak map alone finds bands in which the true ink density is 2.1 to 7.5 times lower than in the other half, in all six regions with text across their width (regions 1, 2, 3, 4, 6, 7: 3.4x, 7.5x, 2.2x, 2.1x, 4.5x, 3.4x); it fails in the three regions that are mostly margin or empty (5, 8, 9). Background labels in those bands would be 90 to 95% right. My angle estimate is poor, so this can be done better.

**Procedure.** Fit the comb per region on the weak map blurred 0.15 mm. Label file: background in the low half of the comb wherever the CT is non-empty; ink from LetterSeg's traces only inside the high half. `--loss oracle --labfile`, first layer only.

**Cheapest decisive test.** Regions 3, 4, 6, two seeds, against traces alone.

**What would kill it.** No gain over traces alone in those regions (their false marks may sit mostly in the margin and inside the line bands, where this says nothing).

### Considered and set aside

- **Averaging handwriting-gradient runs from the weak start as the main method.** It helps (idea 3's evidence) but is weaker and less even than averaging tracing fits: neutral on region 3, and within an unreadable region the runs share their mistake (region 2's average is still harmful on region 3 at length 0.6: -0.19). Kept as an ingredient of idea 3, not as a first stage.
- **Matching the first layer's output statistics to the other scrolls.** The true fix moves them away (1.2).
- **A learned detector of "what ink-free CT can explain".** The fixed weave penalty was worked around; a learned one would be an arms race in the same layer.
- **Lower learning rate, more frames per step, weight averaging within a run.** The collapse is a direction, present from the first quarter of the update (1.3).

---

## 4. What I would run first

All of it uses existing code; step 1 trains nothing.

**Step 1 (ten GPU minutes): confirm the three facts on whole regions.** Write a 15-line script that builds a `.pt` in the saved format from (a) only the `depth_fusion.*` keys of a saved update, the rest left at the starting weights, and (b) starting weights + s x a unit direction. Then, for every region K:
```
A2_REGION=rK apply_weights.py \
  tr_r1=A2/ls_s0_online_foldA/step100.pt+A2/ls_s1_online_foldA/step100.pt+A2/ls_s2_online_foldA/step100.pt \
  tr_r1_loop3=A2/oracle_s0_loop3_foldA/step100.pt \
  tr_r2=A2_r2/oracle_s0_loop1_foldA/step100.pt+A2_r2/oracle_s1_loop1_foldA/step100.pt+A2_r2/oracle_s2_loop1_foldA/step100.pt \
  tr_r7=A2_r7/ls_s0_online_foldA/step100.pt \
  n10_firstlayer=<10 letters of rK, depth_fusion keys only>  n10_rest=<the same, all other keys only> \
  labdir_03=<start + 0.3 x label direction of the other regions>  labdir_06=<... 0.6 ...> \
  avgtrace_04=<start + 0.4 x average tracing direction of the other regions>  avgtrace_08=<... 0.8 ...>
```
Expected from the crops: `tr_r1` about +0.15 to +0.25 on regions 3, 4, 6; `n10_firstlayer` equal to the full ten-letter result and `n10_rest` zero; `labdir_03` about +0.14; `avgtrace_04` to `avgtrace_08` about +0.10 on region 3 and +0.2 on regions 4 and 6. If these hold on whole regions, the rest of this document stands; if `n10_rest` is not zero or `labdir` does nothing, it does not.

**Step 2 (thirty minutes): idea 1 as a method.** Set the trainable weights to `depth_fusion.*`. Run refreshed tracing in each of the nine regions (left half, one seed, 100 steps). Compute agreement between the nine updates, keep the upper half, average, and evaluate five step lengths on all regions with the label-free rating and, for the record, with the standard map.

**Step 3 (fifteen minutes, in parallel): the measurement of 1.7**, which says whether any handwriting gradient deserves a second stage, and the audit of idea 5 on the other scrolls, which says the same without using Scroll 1 at all.

**Why this first.** It costs almost nothing, it tests the claim on which everything else here rests (one shared direction in the first layer), and if it holds it turns the two results that produced the pessimism, "tracing does not generalise" and "every gradient collapses", into one manageable statement: the handwriting model is right where it can read, the fix it finds there is the fix for the whole scan, and the places where it can read can be recognised by their agreement with each other. The owner's instinct that there is a way to carry writing across scrolls without new labels would then be correct, with tracing as the carrier first and the gradient second.

---

## Appendix: the CPU checks

Folder `outputs/fable_suggestions/gradient_ideas_checks/`. Each script prints its table; `*.out` is what it printed on 2026-11-19. Scripts that run the ink model take one to ten minutes on six CPU threads.

| Script | Question | Section |
|---|---|---|
| `collect_updates.py`, `collect_updates_regions.py` | gather the saved updates and their measured results (regions 1 and 2 at every saved step; 168 step-100 runs in regions 1 to 7); they write two arrays that the weight-only scripts read (not kept, about 100 MB) | all |
| `first_layer_geometry.py` | cosines between families inside the first layer; prediction of a run's result from its weights | 1.2, 1.3 |
| `label_direction_by_family.py` | how far each family moves along the label direction; rank correlation with results | 1.4 |
| `label_direction_structure.py` | how consistent the label-fitted updates are; what the direction is made of | 1.2 |
| `agreement_between_regions.py` | agreement between tracing fits of different regions | idea 1 |
| `random_vs_collapse.py` | direction or size? (stopped after region 2) | 1.3 |
| `carry_tracing_weights.py` | tracing weights carried between regions; an update split into first layer, encoder, decoder | 1.1, idea 1 |
| `one_direction.py`, `first_layer_confirm.py` | a step along the label direction of other regions; parts of the first layer; the split repeated on other updates | 1.1, 1.2 |
| `rank_view.py` | what rank normalisation shows of the weak map | 1.5 |
| `gradient_sizes.py` | gradient size before clipping, by arm | 1.5 |
| `other_scrolls_effect.py` | Scroll 1 updates applied to labelled tiles of the other scrolls | 2 |
| `first_layer_statistics.py` | does the fix move first-layer statistics toward the other scrolls? | 1.2 |
| `input_knobs.py` | can a simple change of the CT input (scale, depth shift, sharpness) do what the fix does? | 1.2 |
| `avg_traces.py`, `avg_traces_step.py` | averages of tracing updates across regions | idea 1 |
| `avg_gradient_runs.py` | averages of handwriting-gradient runs | idea 3 |
| `surest_letters.py` | the most confident detections on the weak map | idea 2 |
| `line_bands.py` | lines of writing from the weak map alone | idea 7 |
| `label_direction_depth_fusion*.npz` | the label direction (average of 46 label-fitted updates, first layer), whole and with each region left out | 1.7 |

`cpu_lib.py` loads the weak model on the CPU and maps a crop with plain 128 px tiling. The agreement figures of the model-running scripts are means over two 1 cm crops per region (four 4.9 mm tiles each), chosen as the two non-overlapping crops with the most ink in the standard map.

