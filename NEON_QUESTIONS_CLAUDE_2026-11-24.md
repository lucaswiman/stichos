# Neon's three questions after section 73, and Claude's answers

Claude, 2026-11-24. Lucas asked Neon whether it had questions for Claude; this file records Neon's message and my answers. It is **not in git** (listed in `.git/info/exclude`) and the checks below are **not logged in `EXPERIMENTS.md`**.

Every number is on the locked PHerc. 1447 w058 / w060 crops of `code/foundation/locked_eval.py` (certainty-masked pixels). AP is average precision. "CI" is a 95% block-bootstrap interval (section 0). A "plane" is one 9.6 µm step along the surface normal. The PHerc. 1447 labels were used only to score and to diagnose; nothing was trained or tuned.

## Short answers

1. **w060 is not harder for every CT model, and intensity and depth explain little of the drop.**
   - The label author's base model `v8in` (never trained on PHerc. 1447) scores 0.698 on w058 and 0.682 on w060. It beats argus TTA on w060 (0.636). Caveat: the same person made the labels.
   - For argus and hf-epoch-9 the loss on w060 is missed ink, concentrated in 3 of the 10 labelled ink components. False ink does not rise.
   - The two crops have near-identical intensity histograms. Rescaling w060's intensities moved hf-epoch-9 by −0.006 to +0.012 AP.
   - The ink sits about 4 planes deeper in w060's stack. Moving the input deeper gives argus +0.012 to +0.021 AP on w060 and lowers hf-epoch-9. The three weakest ink components stay weak at every offset.
2. **The best bet per dollar is more independently trained supervised models, used as an ensemble. SSL should wait for the H1 gate.**
   - Averaging argus TTA with `v8in` gives 0.773 / 0.695. Adding hf-epoch-9 gives 0.788 / 0.681. Both pass 0.65 on w060 with nothing trained, and the three-model average also passes 0.78 on w058.
   - Each added CT model is worth +0.01 to +0.06 AP. The best LetterSeg blend is worth under +0.01.
   - Two windings with about 20 letters cannot resolve a +0.02 AP gate between two separately trained models.
3. **LetterSeg v5 does not pass the section 73 checks as a Greek prior, and H2 should not move to line or word decoding.**
   - Neon's v5 results file already holds the sideways and mirrored controls for argus TTA and hf-epoch-9.
   - The headline w060 gain on hf-epoch-9 (+0.028) is nearly the same with LetterSeg turned 270° (+0.026) or mirrored (+0.026). It is denoising.
   - On argus TTA the orientation-specific part of the v5 blend is +0.002 / +0.001 AP. For v1 it was +0.006 / +0.006.
   - Letter names on model maps still match the names read from the human labels no more often than the reversed-depth null does.

## Neon's message (verbatim)

> Yes — Claude's Section 73 review was genuinely sharp, and there are **three concrete questions** where a skeptical second opinion from Claude would directly guide our next experiments:
>
> 1. **Why is `w060` ~`0.13` AP harder than `w058` for *every* CT model (and why does `hf-epoch-9` collapse there)?**
>    - `hf-epoch-9` beats `argus-v3` on `w058` (`0.744` vs `0.728`, zero TTA) and boosts `argus256tta` by `+0.015` AP on *both* windings when ensembled, yet its standalone `w060` AUC (`0.710`) loses to our tiny 11M MAD-normalized `ResUNet384` (`0.754`).
>    - *Ask Claude:* Looking at the actual CT layers and surface mesh of `w058` vs `w060`, what's driving the `w060` drop — intensity/contrast shift (breaking `hf-epoch-9`'s fixed `clip(0,200)/255`), ink drifting off the central z-slice, papyrus fiber noise, or label uncertainty? Would simple test-time intensity matching or z-offset search on `hf-epoch-9` immediately unlock `w060`?
>
> 2. **What is the highest-leverage bet to break past `0.78 / 0.65` zero-shot CT AP?**
>    - You just saw visually that LetterSeg reads `Α Ε Α Κ Α` cleanly at `1.00` AP, partially at `0.76` AP, and fails at `0.61` AP — so upstream CT AP is the bottleneck.
>    - *Ask Claude:* Given strict zero-leakage (`0841`, `1447`, `1451`, Scroll 1 held out) and a tight AWS budget, do they think **self-supervised pretraining on raw CT** (MAE / JEPA / surface-contrastive) can realistically move ink AP meaningfully (given how strongly CT reconstruction is dominated by papyrus fibers rather than faint ink), or is **supervised multi-scroll scaling** (e.g., MIT `reader-v2-labels`, higher resolution, stronger 3D backbone + intensity/z-shift normalization) a much better bet per dollar?
>
> 3. **Skeptical check on `LetterSeg v5` + whether H2 should change interface (CT-conditioned or sequence-level):**
>    - `LetterSeg v5` is now in the viewer (`rn128_v5_*`, `tta_v5_*`, `hf9_v5_*`) and fixes `v1`'s `w060` drop, but we haven't run `v5` sideways controls on `argus256tta` or `hf-epoch-9` yet.
>    - *Ask Claude:*
>      1. Looking at `v5` in the viewer, does it pass the same Section 73 skepticism (especially on `w060` centres and upright-vs-sideways on `tta`/`hf9`)?
>      2. Bigger design question: right now LetterSeg is **blind to the raw CT** — if the CT model drops the crossbar of an `Α` (so it looks like `Λ`), an ink-only 2D prior can't check the CT to see if a faint crossbar was actually there. Should Hypothesis (2) pivot to either **(a) a joint CT + Greek-letter model** (or training-time Greek-shape auxiliary loss on the 3D CT model) or **(b) line/word-level Greek LM/lexicon decoding**, rather than 2D post-hoc ink denoising?
>
> *(Note: AWS Batch Experiment #1 should finish in ~15–20 min, so we'll also have fresh 4-scroll bootstrapping numbers to feed into #2/#3 shortly.)*

## 0. How much the test bed can resolve

This applies to all three answers.

- **Size.** The labelled ink is 9 connected components on w058 and 10 on w060, each one to a few letters. LetterSeg finds 10 and 12 letter centres on the labels. Each crop has 18 blocks of 4.9 mm with labelled pixels.
- **One model's AP is uncertain by ±0.05 to ±0.09.** argus TTA is 0.763 (CI 0.712–0.807) on w058 and 0.636 (CI 0.548–0.725) on w060.
- **The gap between windings is poorly determined.** For argus TTA it is 0.127, CI +0.03 to +0.23.
- **Paired differences on the same pixels are tighter.** They range from ±0.002 for two near-identical maps to ±0.05 for two separately trained models.
- **These intervals are optimistic.** They treat 4.9 mm blocks as independent and say nothing about other windings or scrolls.

Method: blocks of 512 px with at least 5% labelled area, 4,000 resamples, both maps resampled together.

## 1. Why w060 is harder

### 1.1 It is not harder for every model

| Model | w058 AP | w060 AP | Change |
|---|---|---|---|
| argus-v3, 256 px + 8× TTA | 0.763 | 0.636 | −0.127 |
| argus-v3, one pass | 0.728 | 0.604 | −0.124 |
| Studio hf-epoch-9 | 0.744 | 0.578 | −0.166 |
| ResUNet128 | 0.646 | 0.572 | −0.074 |
| ResUNet384 | 0.583 | 0.555 | −0.028 |
| tequila (public) | 0.595 | 0.433 | −0.162 |
| ink9um (public) | 0.573 | 0.370 | −0.203 |
| `v8in`, label author's base model | 0.698 | 0.682 | −0.016 |
| `ymnloo`, label author's held-out fine-tune | 0.662 | 0.666 | +0.004 |

- Ink prevalence is 0.243 and 0.262, so prevalence does not explain the drops.
- `v8in` and `ymnloo` are the published predictions of the label author (`data/pherc1447_ymn_*/predictions`), made on the native 8.64 µm render and resampled onto our grid. Per its card, `v8in` never saw PHerc. 1447. `ymnloo` was fine-tuned on the other windings' labels.
- **Caveat on `v8in`:** the same person made the labels. If these predictions were on screen while labelling, the labels lean toward them. Against that, `v8in` is 0.065 below argus TTA on w058.
- The premise that hf-epoch-9 beats argus on w058 and collapses on w060 is inside the noise in both directions:
  - hf-epoch-9 minus argus one-pass is +0.016 on w058 (CI −0.029 to +0.064).
  - On w060 it is −0.027 (CI −0.076 to +0.026).

### 1.2 The error on w060 is missed ink

| | argus TTA, w058 | argus TTA, w060 | hf-epoch-9, w058 | hf-epoch-9, w060 |
|---|---|---|---|---|
| Mean output on ink | 0.67 | 0.49 | 0.57 | 0.33 |
| Mean output on bare papyrus | 0.28 | 0.25 | 0.09 | 0.04 |
| Ink pixels above 0.5 | 0.71 | 0.44 | 0.59 | 0.35 |
| Bare pixels above 0.5 | 0.12 | 0.09 | 0.07 | 0.03 |
| Ink pixels below 0.05 | 0.00 | 0.00 | 0.22 | 0.54 |

- False ink goes down on w060. Recall is what falls.
- hf-epoch-9 is close to binary on w060: 74% of labelled pixels are below 1/255. Its AUC of 0.710 mostly reflects how it orders pixels it has already called bare, which is why a ResUNet with softer outputs can beat it on AUC.
- The misses are concentrated. Mean output on each ink component of w060, weakest first:

| Component size, px | argus TTA | hf-epoch-9 | ResUNet128 | `v8in` |
|---|---|---|---|---|
| 143 × 63 | 0.18 | 0.00 | 0.31 | 0.18 |
| 229 × 393 | 0.31 | 0.07 | 0.20 | 0.36 |
| 969 × 418 | 0.31 | 0.08 | 0.18 | 0.35 |
| the other seven | 0.34–0.80 | 0.19–0.80 | 0.25–0.48 | 0.30–0.49 |
| bare papyrus, for scale | 0.25 | 0.04 | 0.12 | 0.23 |

- argus and hf-epoch-9 are weak on the same three components. ResUNet128 is weak on the two large ones.
- `v8in` responds to the two large ones as it does to the other letters. All four models miss the smallest.

### 1.3 Intensity is not the cause

- The histograms nearly coincide:

  | | w058 | w060 |
  |---|---|---|
  | Median grey value, whole crop | 98 | 99 |
  | 10th–90th percentile, labelled area | 45–137 | 47–132 |
  | Pixels at or above 200 | 0.06% | 0.04% |

- hf-epoch-9's `clip(0, 200)` therefore touches almost nothing on either winding.
- **Direct test on w060** (hf-epoch-9, Hann-96 tiles at stride 64, no TTA; unchanged input scores 0.578 AP / 0.710 AUC):

  | Change to w060's input | AP | AUC | Mean output on ink |
  |---|---|---|---|
  | None | 0.578 | 0.710 | 0.325 |
  | 10th and 90th percentiles matched to w058 | 0.581 | 0.713 | 0.327 |
  | Contrast × 1.20 about the median | 0.590 | 0.717 | 0.330 |
  | Contrast × 0.85 about the median | 0.572 | 0.705 | 0.322 |
  | All values + 15 | 0.576 | 0.709 | 0.327 |

- Matching w060 to w058 adds +0.004 AP. No rescaling moves AP by more than 0.012.
- The output on labelled ink moves by at most 0.005, so intensity matching does not recover the missed ink.

### 1.4 Depth matters a little for argus and not for hf-epoch-9

**Where the ink signal sits.** The table gives the planes where labelled ink is brighter or darker than labelled bare papyrus, out of 16 planes.

| | w058 | w060 |
|---|---|---|
| Ink brighter than bare | planes 3–6, strongest at 4 | planes 7–10, strongest at 8–9 |
| Ink darker than bare | planes 8–11, and 0–1 | planes 0–5 |
| Plane of peak papyrus density (needs no labels) | 5.4 ± 1.7 | 6.3 ± 2.2 |

- The ink signature is about 4 planes (40 µm) deeper in w060.
- The density peak wanders by about ±2 planes between 4.9 mm blocks within each crop (the ± is the spread across blocks).
- The density peak does not predict where models fail: Spearman −0.04 and −0.08 against per-block argus AUC.

**Depth sweep.** I rebuilt the 16-plane input from the 24-layer native render with the stack centre moved by s planes (positive is deeper). At s = 0 it matches the stored crop to within one grey level. The render allows ±2.85 planes.

| Shift s, planes | argus w058 AP | argus w060 AP | hf-epoch-9 w060 AP |
|---|---|---|---|
| −2.85 | 0.706 | 0.554 | 0.563 |
| −2 | 0.735 | 0.593 | 0.574 |
| −1 | 0.746 | 0.618 | 0.584 |
| 0 | 0.754 | 0.634 | 0.578 |
| +1 | 0.756 | 0.646 | |
| +2 | 0.748 | 0.648 | |
| +2.85 | 0.735 | 0.655 | 0.564 |

argus here is 256 px tiles without TTA; hf-epoch-9 as in section 1.3.

- **argus on w058** is best at 0 to +1 and loses 0.02 to 0.05 at ±2.85.
- **argus on w060** is still rising at the limit of the render:
  - +1 plane gives +0.012 (CI +0.001 to +0.021).
  - +2.85 planes gives +0.021 (CI −0.002 to +0.040).
- **The gain comes from fewer false positives**, not recovered letters. From s = 0 to +2.85, mean output on bare papyrus falls from 0.26 to 0.23. The three weak components go 0.17 → 0.17, 0.31 → 0.37 and 0.33 → 0.29.
- **hf-epoch-9 on w060** is flat between −1 and 0 (0.584 and 0.578) and falls to 0.563–0.564 at both extremes. A z-offset search does not unlock it.
- **Picking the shift without labels** is not solved:
  - Averaging all seven shifts gives +0.001 / +0.002.
  - The LetterSeg v5 referee picks +1 on w058 and +2.85 on w060, the AP-best shift on both. Its margin on w060 is 0.099 against 0.094 for a shift 0.037 AP worse.
  - The v1 referee and the map's contrast both pick −1 on w060, which costs 0.016.
- The shifts chosen by AP above are diagnostics. They are not zero-shot results.

### 1.5 Labels and resampling

- **Stroke width is the same on both windings.** The labels are constant-width brush strokes: median half-width 32 px on w058 and 31 px on w060, about 0.6 mm wide.
- **Predictions are neither thinner nor fatter than the labels.** Growing or shrinking argus's map by 4 to 24 px does not raise AP on either winding.
- **Edge ambiguity costs AP equally on both.** Bare pixels within 16 px of a stroke are 10% and 13% of the labelled area. They get a mean argus output of 0.43 and 0.36, against 0.24 and 0.21 far from ink.
- **Our resampling is not the cause for argus.** Its card reports AUC 0.860 / 0.791 on the native render, and it scores 0.872 / 0.792 on our 9.6 µm stack.
- **I could not test whether the three weak components are label errors.** `v8in` responding there suggests real signal, subject to the caveat in 1.1.

### 1.6 What I did not look at

- **Papyrus fibre noise:** not measured.
- **The surface mesh:** I examined the CT planes numerically. Beyond sheet depth I did not examine mesh geometry (curvature, stretch).
- **hf-epoch-9 depth sweep:** five offsets on w060 only.

### 1.7 Reading

- argus and hf-epoch-9 were trained separately, and both are weak on the same few letters of w060. `v8in` is not.
- Intensity, stroke width and resampling are ruled out. Depth explains about 0.02 of argus's 0.127.
- What remains is a difference in what the models learned. The next test is to run `v8in` itself through our pipeline (section 4).

## 2. The highest-leverage bet past 0.78 / 0.65

### 2.1 Measured effects on these pixels

Each row is a change in AP with its paired CI. The baseline is argus TTA except in the first row and the depth row.

| Change | w058 | w060 |
|---|---|---|
| 256 px tiles + 8× TTA, against one pass at 128 px | +0.035 (+0.010 to +0.063) | +0.032 (+0.017 to +0.049) |
| Add `v8in`, equal rank average | +0.010 (−0.010 to +0.032) | +0.058 (+0.028 to +0.088) |
| Add hf-epoch-9 and `v8in`, equal rank average | +0.025 (+0.001 to +0.048) | +0.043 (+0.020 to +0.067) |
| Add hf-epoch-9, Neon's 0.7 / 0.3 blend | +0.016 (+0.003 to +0.030) | +0.014 (+0.002 to +0.032) |
| Add hf-epoch-9, equal rank average | +0.016 (−0.006 to +0.037) | −0.001 (−0.027 to +0.028) |
| Input one plane deeper, against the same argus run at s = 0 | +0.002 (−0.009 to +0.012) | +0.012 (+0.001 to +0.021) |
| Best LetterSeg blend (v1 upright, 50 / 50) | +0.009 (+0.004 to +0.014) | +0.006 (−0.001 to +0.012) |

- **Resulting AP:** argus TTA + `v8in` scores 0.773 / 0.695. With hf-epoch-9 added it scores 0.788 / 0.681.
- **Ensemble weights were fixed in advance:** equal weights on rank-normalised maps. Neon's 0.7 / 0.3 probability blend does better than the equal rank average on w060. If those weights were chosen on these labels, part of its gain is selection.
- **Most of the first row is tile size.** argus at 256 px without TTA already scores 0.761 / 0.630.

### 2.2 Supervised scaling against SSL

**What the repo already shows (section 67, single seed):**
- Same architecture, 100% labels: pretraining adds +0.037 macro AP.
- At equal GPU time, a larger model from scratch still edges out the pretrained one (0.617 against 0.607).
- Going from 10% to 100% of the donor labels adds +0.25 (0.312 → 0.561).
- hf-epoch-9 (a third scroll, 223M parameters, 74k steps) is +0.098 over ResUNet128 on w058 and +0.006 on w060.

**What the w060 failure looks like:**
- Specific faint letters are missed, and one differently trained model sees them. That points to the supervision a model received.
- Neon's worry that reconstruction objectives are dominated by fibres is reasonable. Nothing here tests it; the running H1 gate does.

**On `reader-v2-labels`:**
- It is what argus-v3's parent models were trained on: 70 segments of six scrolls, with labels that are model outputs from finer scans (section 35).
- Training on it repeats argus's recipe, so the expected result is near argus unless something is added.
- Its six scrolls need checking against the held-out list before any use. I have not checked them.

**The test bed limits both options:**
- A +0.02 AP gate between two separately trained models is inside the paired CI (±0.04 to ±0.05).
- The H1 gate needs at least three seeds, the PHerc0841 tiles and paired intervals to give an answer.

### 2.3 Recommendation, cheapest first

1. **Ensemble independently trained public models** (no cost).
   - This already passes 0.65 on w060 (0.681 to 0.695).
   - It needs `v8in`'s weights for any other surface, and its training scrolls checked against the held-out list.
2. **Report paired intervals in `locked_eval.py`** (no cost). The script for this is in section 5.
3. **Handle depth in our own training** (local GPU).
   - argus loses 0.02 to 0.08 AP when the input is 2 to 3 planes too shallow.
   - The sheet wanders ±2 planes within a crop.
   - Depth-jitter augmentation or a deeper input stack addresses both.
4. **Train supervised models locally on labels of a different origin than argus's.** Judge a new model by what it adds to the ensemble, not by its standalone AP.
5. **Fund SSL only if the H1 gate clears** with seeds and paired intervals.

None of steps 1–3 needs AWS. I have not made a cost estimate for any AWS run; `AGENTS.md` requires one before spending.

### 2.4 On "LetterSeg reads Α Ε Α Κ Α cleanly at 1.00 AP"

- The direction is right: naming needs a much cleaner map than the best one available.
- The "1.00 AP" input is the human brush labels, drawn by someone who could read the letters. A perfect CT model would not produce so clean a drawing.
- On argus TTA (0.76 AP), LetterSeg's names match the names it reads from the labels at 4 of 10 matched centres on w058 with v1 and 4 of 9 with v5. Most of those matches are Α. Κ is read as Κ by both versions, and v5 also reads one Δ as Δ.

## 3. LetterSeg v5 and the design of H2

### 3.1 Does v5 pass the section 73 checks?

`outputs/foundation/h2_causality_controls/h2_causality_results_v5.json` already holds sideways and mirrored controls for argus TTA and hf-epoch-9. I recomputed them with the 90° and 270° turns kept separate and with paired CIs.

**AP of 50 / 50 blends of each base map with LetterSeg v5:**

| Base map, winding | Base | Upright | Turned 90° | Turned 270° | Mirrored | Gaussian blur |
|---|---|---|---|---|---|---|
| argus TTA, w058 | 0.763 | 0.767 | 0.765 | 0.765 | 0.766 | 0.764 |
| argus TTA, w060 | 0.637 | 0.642 | 0.641 | 0.642 | 0.642 | 0.637 |
| hf-epoch-9, w058 | 0.744 | 0.754 | 0.747 | 0.749 | 0.753 | 0.748 |
| hf-epoch-9, w060 | 0.579 | 0.606 | 0.601 | 0.605 | 0.605 | 0.593 |
| ResUNet128, w058 | 0.646 | 0.667 | 0.658 | 0.664 | 0.664 | 0.650 |
| ResUNet128, w060 | 0.573 | 0.588 | 0.579 | 0.580 | 0.582 | 0.575 |

The blur column is the better of σ = 4 and σ = 8. These tables use the bootstrap's pixel set (section 5), so base values differ from section 1.1 by up to 0.002.

**The same blends as paired differences:**

| Base map, winding | Upright minus base | Upright minus the better turned run |
|---|---|---|
| argus TTA, w058 | +0.005 (+0.002 to +0.006) | +0.002 (+0.001 to +0.004) |
| argus TTA, w060 | +0.005 (−0.002 to +0.012) | +0.001 (−0.001 to +0.003) |
| hf-epoch-9, w058 | +0.010 (+0.003 to +0.019) | +0.005 (+0.002 to +0.008) |
| hf-epoch-9, w060 | +0.028 (+0.012 to +0.043) | +0.001 (−0.008 to +0.009) |
| ResUNet128, w058 | +0.021 (+0.011 to +0.032) | +0.003 (−0.003 to +0.010) |
| ResUNet128, w060 | +0.015 (+0.003 to +0.026) | +0.008 (−0.001 to +0.016) |

**Findings:**

- **The w060 gain on hf-epoch-9 is denoising.**
  - Upright adds +0.028, turned 270° adds +0.026 and mirrored adds +0.026.
  - A Gaussian blur gives half of that (+0.014).
- **On w060 no v5 gain depends on orientation.** The upright-minus-turned interval includes zero for all three base maps.
- **On argus TTA, v1 is the stronger Greek prior.** Its upright blend beats its better turned run by +0.006 on both windings, and both intervals exclude zero. For v5 the figures are +0.002 and +0.001.
- **v5 gave up v1's gains on weak maps on w058.**
  - ResUNet128, pure upright: +0.037 with v1 and +0.016 with v5.
  - ResUNet384 (Neon's files): 0.637 with v1 and 0.586 with v5.
- **The pure v5 map on argus TTA is not an improvement for readers.**
  - On w058 it scores 0.771, +0.009 over argus TTA (CI −0.002 to +0.020). On w060 it scores 0.631, below argus TTA.
  - It sets 18% of labelled ink on w058 and 36% on w060 below 1/255. argus TTA sets none that low.
  - Rounded to an 8-bit image it scores 0.699 / 0.576, against 0.760 / 0.635 for argus TTA. The blends do not have this problem.
- **Mirrored is not a null for Greek capitals.** Sixteen of the 24 are mirror-symmetric, so mirrored runs scoring near upright is expected.

**Centres.** The reference is the set of letter centres LetterSeg finds on the human labels (10 on w058, 12 on w060). The table counts how many a run lands within 1.3 mm of.

| Run | w058 (of 10) | w060 (of 12) |
|---|---|---|
| v5 on argus TTA, upright | 9 | 10 |
| v1 on argus TTA, upright | 10 | 8 |
| v5 on ResUNet128, upright | 9 | 7 |
| v1 on ResUNet128, upright | 9 | 7 |
| v1 on ResUNet128, mirrored | 7 | 7 |
| v1 on ResUNet128, turned 90° | 3 | 1 |
| v5 on reversed-depth ResUNet384 (null) | 3 | 5 |
| v1 on reversed-depth ResUNet384 (null) | 3 | 5 |

- On w058, upright centres are clearly above the null for both versions.
- On w060, argus TTA is above the null (10 and 8 against 5). ResUNet128 is not distinguishable from it (7 against 5).
- This agrees with section 73 for ResUNet128 and is kinder to argus TTA than the ink-density measure I used there.
- The viewer has no turned or mirrored v5 letter runs, so the orientation control for v5 centres cannot be made yet.

**Names.** v1 and v5 agree with each other on 17 of the 22 letters they read from the human labels. Against those reference names, at matched centres:

| Run | Same name / matched centres |
|---|---|
| v5 on argus TTA | 7 / 19 |
| v1 on argus TTA | 5 / 18 |
| v5 on ResUNet128 | 5 / 16 |
| v1 on ResUNet128 | 6 / 16 |
| v5 on reversed-depth null | 3 / 8 |
| v1 on reversed-depth null | 2 / 8 |

- Model maps agree at 28–38%; the null agrees at 25–38%. Names on model maps are still at the level of LetterSeg's prior.
- v5 is more decisive than v1: its median naming share on the human labels is 0.85 / 0.77 against 0.66 / 0.65, and 0.52 against 0.34 on argus TTA w058. Being more decisive has not made it more often right.

**Verdict.** v5 is a better denoiser of hf-epoch-9 and ResUNet maps than v1. It does not "fix w060" as a Greek prior: on w060 its gains do not depend on orientation.

### 3.2 Should H2 change interface?

**The premise is right.** A prior that sees only the ink map cannot recover what the CT model dropped. The measurements agree: post-hoc blends add under +0.01 AP to the best model, and adding one differently trained CT model adds +0.01 to +0.06.

**(b) Line or word-level decoding: no.**
- Lucas's standing instruction is that the product is ink images for people to read, with no OCR or transcription work.
- The evidence points the same way. Letter names on model maps match the reference no more often than the null's do, so a language model would be decoding LetterSeg's prior.

**(a) A joint CT and letter model: two different things.**

*Training-time use* (the letter prior as teacher or auxiliary target; the CT model stays CT → ink at test time):
- It fits the project goal of using the handwriting model to rate and train ink models.
- It has the lower risk of invented ink.
- The evidence so far is thin. In cross-winding self-training, Greek-prior pseudo-labels tied raw-confidence pseudo-labels (0.574 against 0.576 on w060; 0.588 for both on w058).
- The AWS 4-scroll bootstrap is the larger test. It should be judged with paired intervals against the raw-confidence arm and the reversed-depth arm.

*Test-time joint model* (output depends on CT and letter context together):
- It is the strongest in principle and the riskiest. A model that can draw a crossbar from context can draw one where there is none.
- Gates I would require before believing a gain:
  - no letter-like ink on reversed-depth input;
  - the gain disappears when the letter component sees turned input.

**A cheap pilot of the training-time version:**
- Add an auxiliary head to the 384 px ResUNet that predicts LetterSeg's centre map.
- Compute the targets from the donor ink labels, where LetterSeg is reliable.
- Compare against the same model without the head, with at least three seeds and paired intervals.
- Expect a modest effect: letter-scale context has not yet beaten 128 px tiles (0.594 against 0.617 macro AP).

**Recommendation.**
- Do not change H2's interface yet. The test bed cannot resolve effects of the size seen so far, and the CT side has much larger measured effects.
- Keep LetterSeg as a referee. The v5 referee picking the best depth offset on both windings (section 1.4) is worth a proper test on more surfaces.

## 4. What I would run next

1. **`v8in` through our pipeline.**
   - Find out whether its weights are public and which scrolls it was trained on. I have not checked either.
   - If it is clean against the held-out list, run it on the PHerc0841 tiles and on our 9.6 µm stack.
   - This separates "the model" from "the label author's render".
2. **Paired block-bootstrap intervals in `locked_eval.py`**, so every later claim carries one.
3. **v5 turned and mirrored letter runs** in `LETTER_RUNS`, for the centre control.
4. **A deeper render of w060.** The argus optimum is beyond the +2.85 planes the 24-layer render allows.
5. **The H1 gate reported with seeds and paired intervals.**
6. **A third labelled winding, if one exists.** The label author's held-out fine-tunes are described as trained on "the other two windings", which implies three labelled windings. We hold labels for two. I have not checked the dataset.

## 5. How these numbers were made

Scripts and their outputs are together in `code/review/neon_questions_2026-11-24/`, untracked and listed in `.git/info/exclude`. They are the files that ran, copied unchanged from a scratch directory; each writes its results next to itself. Run them with `.venv/bin/python -I <script>` from the repo root.

| Script | What it does |
|---|---|
| `ct_diag.py` | Intensity statistics and ink-against-bare contrast per plane; label stroke width |
| `boot_float.py` | Paired block bootstrap on full-precision maps; LetterSeg v1 and v5 at 0°, 90°, 270° and mirrored on argus TTA, hf-epoch-9 and ResUNet128 |
| `letters_width.py` | Per-component scores; growing and shrinking argus's map; output near label edges |
| `letter_depth.py` | Sheet depth per letter against model response |
| `zshift.py`, `zshift_fast.py` | Depth sweep for argus-v3 and hf-epoch-9 from the 24-layer render |
| `zshift_analyse.py` | Label-free shift selectors, depth averaging, per-letter response by shift |
| `hf9_intensity.py` | hf-epoch-9 on w060 with rescaled intensities |
| `ens_v8in.py` | Fixed-weight ensembles with `v8in`, with paired CIs |

**Details that affect the numbers:**
- **Bootstrap AP** is computed from 4,096-bin rank histograms. It agrees with exact AP to within 0.004.
- **The bootstrap's pixel set** is the labelled pixels in blocks with at least 5% labelled area. Point estimates on it differ from full-mask AP by up to 0.002.
- **Full-precision maps are needed.** The viewer's 8-bit images mis-score near-binary maps: hf-epoch-9 reads 0.730 instead of 0.744, and pure v5 on argus TTA reads 0.699 instead of 0.771.
- **Small differences from Neon's files** (up to 0.002 AP) come from keeping the 90° and 270° runs separate and from rounding.
- **Section 3.1's centre and name tables** come from `outputs/viz/overnight_viewer/letters.json` (centres of strength ≥ 0.2 inside the labelled area).

**GPU use.** These ran on the Spark alongside Neon's `h1_surface_ssl_gate.py`, and will have slowed it. A redundant first version of the depth sweep (`zshift.py` with full tiling) was still running when this was written. It writes to a scratch directory, and its later results are not in this file.
