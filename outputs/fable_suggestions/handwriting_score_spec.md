# Spec: frame-level "handwriting-ness" score (HS)

Status: design only; nothing here has been run. Numbers marked "measured" I read off `official_ds16.png`, `pred_big_preview_3072.png`, `real_letters.json` and `runs/smoke/results.json`; treat them as rough and re-measure in step 1 of the first experiment.

## 0. Summary and recommendation

- **Core of the score:** letter-classifier evidence (A1) and its orientation tuning (A2), each expressed as a robust z against nulls built from the same frame.
- **Supporting signals:** line periodicity (B1) and a stroke-texture signal (B2) for triage. Both are cheap, and both are weak as evidence.
- **Later:** the sequence/LM signal (C1) only for frames of 10 cm² or more; the learned frame classifier (D1) as the fast triage pass once the eval set exists.
- **What I expect to work best:**
  - *Evidence against hallucination:* A1 against the tile-shuffle null, plus A2. They test letter identity, which the nulls destroy and the texture signals never see.
  - *Triage at 4 to 10 cm²:* B1 first, D1 eventually.
  - *Weakest:* the letter-frequency histogram (A3). A 4 cm² frame holds about 19 letters across 24 classes.
- **Biggest structural problems:**
  - Scale: a 1 cm² frame holds about 1.4 lines and 4 to 5 letters, so layout and sequence signals are undefined there.
  - Negatives: we have almost no trustworthy real negative frames on this machine.
  - Scroll 1 is easy mode: the ink model is in-distribution there, so passing on it is necessary and not sufficient.

## 1. Conventions

### Inputs per frame
- `P`: float32 ink probability in [0,1].
- `M`: boolean validity mask.
- `pitch_um`: source pixel pitch.
- `h_mm`: letter-height prior for the scroll.

### Scale
- Measured on Scroll 1 at 2.4 µm: letter height about 1300 to 1500 px (3.1 to 3.6 mm), line pitch about 2900 px (7 mm), letter advance about 1230 px (3 mm).
- Default `h_mm = 3.3`. On unread scrolls, sweep `h_mm` over {2.2, 3.3, 4.5} and keep the best, applying the same sweep to every null.
- Working resolution: resample by area averaging so the letter height is `H = 64` px. Working pitch is `h_mm / 64`, about 52 µm.
- All parameters below are in units of H.

### Frame sizes (square)

| Area | Side | px at 2.4 µm | px at 9.36 µm | px at working pitch | Approx. content |
|---|---|---|---|---|---|
| 1 cm² | 10.0 mm | 4167 | 1068 | 194 | 1.4 lines, 4–5 letters |
| 4 cm² | 20.0 mm | 8333 | 2137 | 388 | 2.9 lines, ~19 letters |
| 10 cm² | 31.6 mm | 13176 | 3378 | 613 | 4.5 lines, ~47 letters |

- Skip a frame if the valid fraction is below 0.8.
- Scores are comparable only within one frame size.

### Intensity normalisation
This prevents double-counting the ink model's confidence.
- Every signal is computed on rank-binarised maps `B_q` = the top q fraction of valid pixels, for q in {0.10, 0.18, 0.28}, plus a soft map `S = clip((P − t_0.28) / (t_0.05 − t_0.28), 0, 1)`, where `t_q` is the threshold that keeps the top q fraction.
- Report each signal as its median over the three q values.
- Record raw ink fraction (`P > 0.5`) and mean `P` as covariates. They are never inputs to the score.

### Masked pixels
- Fill invalid pixels with 0 for the classifier.
- Exclude them from all means, profiles and histograms.
- Nulls permute or synthesise only valid pixels and reapply `M`.

### Output
One JSON row per frame:
- frame id, source, box, pitch, `h_mm`, valid fraction, covariates;
- every raw signal;
- every (signal, null) z and empirical p;
- `theta_star`, handedness, `HS`.

Suggested code location: `code/handwriting_score/`.

## 2. Signals

### A. Classifier-based
Uses the ResNet-18 from `code/greek_htr/` (25 classes; the last is "not a letter").
- `train.py` is a script, so lift `prep`, the model build and `predict` into an importable module.
- Use the best ablation checkpoint, and record which.

**Detection pass `det(frame, θ, mirror)`**
- Rotate the frame by −θ, and flip if `mirror` is set.
- Slide square windows of side `c·H` for c in {1.0, 1.25, 1.6}, stride `H/4`, each resized to 128 px. No test-time augmentation.
- Per window: `conf = max_k p_k` over the 24 letters, and `cls = argmax`.
- Non-maximum suppression on `conf` over position and scale, radius `0.6·H`. Keep detections with `conf ≥ 0.3`.
- Cost at 4 cm²: about 1,700 crops per (θ, mirror).

**A1, top-10 letter confidence**
- `T10(θ, m)` = mean of the 10 largest detection confidences, padded with zeros if fewer. For 1 cm² frames use the top 4.
- `A1 = max over θ in {0°, 15°, …, 345°} and m in {0, 1} of T10`. The argmax gives `theta_star` and handedness.
- If B1 is defined, restrict θ to `φ* + {0°, 180°}` ± 15°.
- It mirrors the prize criterion (10 letters in 4 cm²) and is insensitive to how much non-letter clutter surrounds them.
- Also log `n50`, the count of detections with `conf ≥ 0.5` per cm².

**A2, orientation tuning** (the built-in null)
- `A2 = (T10(θ*) − median_θ T10) / (1.4826 · MAD_θ T10 + 0.02)` over the 24 angles at the chosen handedness.
- Also log `T10(θ*) − T10(θ* + 180°)` and `T10(θ*) − max T10(θ* ± 90°)`.
- Text has one upright orientation; blobs and fibres give a flat curve.
- Caveats, from `runs/smoke/results.json`: the smoke model has a rot180 letter rate of 0.41 to 0.5 and a mirror letter rate of 0.6, and training uses ±45° rotation augmentation, so tuning is broad.
- If the ablation models are no sharper, A2 is dead until a model with rotation augmentation of ±15° or less is trained. That retrain is worth doing for the scorer.

**A3, class-histogram match** (10 cm² or segment level only; needs 30 or more detections with `conf ≥ 0.5`)
- `q` = normalised sum of letter posteriors over those detections.
- `f` = letter frequencies from `data/greek_htr/perseus_grc/`, normalised as in C1.
- `q*` = `Cᵀ f`, where `C` is the classifier's confusion matrix on degraded validation data (L = 1.0).
- `A3 = −JSD(q + 0.5/24, q*)`.
- Plain entropy is not enough: noise can spread evenly across classes too. I expect this signal to be weak and would not put it in HS v1.

### B. Layout and texture

**B1, line periodicity** (needs frame side of at least 2.8 line pitches, so 4 cm² is marginal and 1 cm² is NaN)
- For φ in 0° to 175° in steps of 5°, refined ±4° in steps of 1°:
  - rotate `S` by −φ;
  - row profile `r(y)` = mean over valid x, for rows with at least 50% valid pixels;
  - subtract a moving mean of length `4H`;
  - compute the normalised autocorrelation `a(τ)`.
- `b(φ) = max over τ in [1.4H, 3.5H] of a(τ)`, minus `a(τ_max / 2)`.
- `B1 = max_φ b`. Outputs `φ*` and `τ*`, the line pitch. The measured prior is `τ* ≈ 2.1·H`.
- The lag band excludes the ink model's tile-stride grid (128 px at 2.4 µm is 0.3 mm) and fibre spacing.
- B1 depends only on the power spectrum, so it cannot tell text from any banded texture.

**B2, stroke texture** (one composite, at each q)
- Skeletonise `B_q` after removing components smaller than `(0.05·H)²`.
- Widths `w_j = 2 · DT` at skeleton pixels, where DT is the distance transform.
- Structure tensor at σ = 0.1·H gives orientation and coherence at skeleton pixels.
- Three factors:
  - *strokeness* `s1 = clip(L_skel · median(w) / A_ink, 0, 1)`. Discs give about 0, strokes about 1.
  - *width consistency* `s2 = exp(−MAD(w) / median(w))`.
  - *orientation diversity* `s3` = entropy of the 12-bin, coherence-weighted orientation histogram, divided by log 12. Fibres give about 0; letters are high.
- `B2 = s1 · s2 · s3`.
- Also log `median(w) / H`. Expected 0.10 to 0.18 for text.
- I dropped separate connected-component size and shape statistics. The blob null matches them by construction, and B2 and D1 subsume the rest.

### C. Sequence and language model (10 cm² and larger; second-stage evidence only)

**C1, n-gram gain**
- Assign A1 detections to line bands using `φ*` and `τ*`, and sort along the line.
- Lattice: the top-3 letters per detection with log posteriors. A gap token is inserted where spacing exceeds 1.6 advances; it resets LM context.
- Language model: character 4-gram with add-0.1 smoothing over 24 letters.
  - Text normalisation: NFD, strip diacritics, iota subscript becomes adscript Ι, σ and ς become Ϲ, uppercase, no spaces.
  - Train on the prose files in `perseus_grc` (I believe the tlg0059 files are Plato, tlg0004 is Diogenes Laertius and tlg0012 is the Iliad; check). Hold out the Iliad and one prose file for a sanity perplexity.
- Beam search of width 32, maximising `Σ log p_emit + 1.0 · log P_LM`.
- `C1` = mean over letters of `log2 P_4gram − log2 P_unigram` on the best path.
- Required null: the same lattice with detection order permuted within lines, 200 draws. Beam search will find Greek-looking strings in any lattice, so raw C1 is meaningless.
- At 70% top-1 accuracy and about 19 letters, I expect no usable separation at 4 cm².

### D. Learned

**D1, frame classifier**
- ResNet-18 on 256 px inputs at `H = 32` (an 8H window, about 7 cm²), output `logit(text)`.
- Positives: scriptio continua lines rendered from HomerComp glyph crops (one writer per frame) using Perseus text. Random H ±25%, line pitch 1.7 to 2.6 H, any rotation, either handedness. Degraded with the existing `degrade()`.
- Negatives, in equal parts:
  - tile-shuffled positives;
  - lines of glyphs each independently rotated and mirrored (layout kept, identity destroyed);
  - blob and fibre noise from `degrade()` and `bg_pool.npz`;
  - IAAFT phase-randomised positives;
  - real non-text crops, once the eval negatives exist. Split these by source so they do not overlap the eval set.
- Risk: it learns `degrade()` artefacts. It is judged only on real frames and never used as evidence.

### E. Optional, classifier-free

**E1, glyph recurrence**
- Text reuses a small alphabet, so letter-sized patches recur.
- Take patches of side `1.25·H` at components whose skeleton length is at least `1.5·H`.
- `E1` = fraction of patches whose best normalised cross-correlation with another patch (±0.15·H shifts) is at least 0.6.
- It is independent of language and hand. Blobs also resemble each other, hence the skeleton-length gate.
- Try it only if A1 fails.

## 3. Nulls and calibration

For signal `s` and null type `n`, with `K = 20` draws (`K = 200` for frames quoted as evidence):
- `z = (s − median_n) / (1.4826 · MAD_n + ε_s)`.
- `p = (1 + #{null ≥ s}) / (K + 1)`.
- `ε_s` is 5% of the 5th-to-95th percentile range of `s` over all eval frames.
- Any search over θ, handedness, `h_mm` or φ is repeated on every null draw. Otherwise the real frame gets a selection bonus.

| Null | Construction | Preserves | Destroys | Use for | Why it matters |
|---|---|---|---|---|---|
| N1 mirror | Flip along the line axis | Everything but handedness | Identity of Ε Ν Ϲ Ρ Κ Γ Β Ζ (about a third of tokens); reading order | C1; A1 restricted to those 8 classes | About two thirds of majuscule tokens are mirror-symmetric, so a small plain-A1 drop is expected and proves nothing |
| N2 rot90 / rot180 | Rotate, evaluate at fixed `θ*` | All texture | Upright identity (rot90 nearly all letters; rot180 all but Η Ι Ν Ξ Ο Φ Χ Ζ Θ) | A1 | Same pixels, wrong orientation. B1 and B2 are invariant by design, so z ≈ 0 there is a correctness check |
| N3a tile shuffle | Permute `H/2` tiles; variant with random 90° rotation per tile | Histogram, stroke width, sub-letter texture | Letters, lines | A1, A2, B1, D1 | The main null: the same strokes, not arranged as letters. Seams add edges, so also run it on null frames to check for bias |
| N3b cell shuffle | Permute letter cells within detected lines | Letters, lines | Order | C1 | Isolates sequence information from glyph information |
| N4 phase-randomised (IAAFT, 10 iterations) | Random Fourier phases, then histogram re-matched | Power spectrum, histogram | All shape | A1, B2, D1; diagnostic for B1 | B1's z against N4 is about 0 by construction. That shows B1 carries only spectral information, and any periodic artefact of the ink model passes it |
| N5 matched blobs | Elliptical Gaussian blobs. Area, aspect and orientation are bootstrapped from the frame's components at q = 0.18; ink fraction within ±5%; blur matched. Positions are (a) uniform or (b) drawn from the frame's row-density profile | Component statistics; (b) also keeps line banding | Strokes, letters | A1, B2, D1; (b) for B1 | Tests "many blobs of the right size", the dominant false positive. N5b is the hard case: blobs on lines |
| N6 empirical bank | Real frames from the same ink model on areas with no text | The model's own texture bias | Nothing synthetic | All signals, as a pooled reference | The only null that captures model artefacts. Reported separately, since it is not same-frame |

- **Calibration check:** run the full pipeline on N3a and N5 draws as if they were real frames. Their z should be centred on 0 with spread near 1. If not, fix the null generator before trusting any z.
- **Unread scrolls:** handedness may be unknown (surface-normal sign, for example `canonical_sign` in `region.json`). Mirror is then a hypothesis, not a null. Take the max over handedness for real and null alike.

## 4. Combining into one number

- For each core signal take `z_min` = minimum z over its applicable same-frame nulls, clipped to [−3, 10]:
  - A1: N2, N3a, N4, N5a.
  - A2: N3a, N5a.
  - B1: N3a, N5a.
  - B2: N4, N5a.
- **HS = 0.5 · mean(z_min of A1, A2) + 0.5 · mean(z_min of B1, B2)**, using whichever are defined at that frame size.
  - There are no fitted parameters. The halves are "letter identity" and "layout and texture".
- Also report `HS_evidence = z_min(A1)` alone. This is the number to quote against hallucination.
- Do not fit weights until there are at least 200 rated frames from at least 3 sources. Then:
  - fit L2 logistic regression with non-negative weights on the z_min values, cross-validated by leaving one source out;
  - adopt it only if its AUROC beats equal weights by more than the block-bootstrap 95% interval.
- **Two-tier compute:** nulls multiply cost by about 60.
  - Tier 1 computes raw A1 at 4 angles, B1 and B2 (later D1) on every frame.
  - Tier 2 computes the full HS on the top 5% by tier 1, plus a random 1% to estimate what tier 1 misses.

## 5. Evaluation

### Sources

| Source | File | Role | Frames |
|---|---|---|---|
| S1 official Scroll 1 | `data/greek_htr/official_ds8.npy` (6325×4550, 19.2 µm; from the TIF in `data/official_pred_20230702185753/`) | Positives, graded | 87×121 mm in total. At half-frame stride: about 300 at 1 cm², 77 at 4 cm², 24 at 10 cm². Non-overlapping, only 24 and 6 for the larger sizes |
| S2 our reproduction | `outputs/pred_20230702185753_big_y3584_x14336_12288.png` (29.5 mm side) | Model-comparison check against the same crop of S1 | 1 at 10 cm², 4 at 4 cm² |
| S3 2 µm overlays | `outputs/llm_labels_hr/regions/*/hr-prob.npy` with `hr-valid.npy` (about 23 regions have it; each about 8 to 14 mm on a side; read-only) | Positives on other scrolls and hands, 1 cm² only | About 23 |
| S4 nulls | N3a, N4, N5a, N5b of the S1 and S3 frames | Negatives | 4 per positive frame |
| S5 real negatives | (a) the `blobblank` boxes in `code/greek_htr/real_letters.json`; (b) S1 frames rated 0 or 1; (c) optional small downloads of public predictions for Scroll 1 segments with no visible text | Negatives | As many as can be found; aim for 50 |

- The `WIDE_*` regions hold only raw slabs (`hr-slab.npy`), with no probabilities. They need a teacher inference run before they can serve as 4 cm² positives on 0814. That is worth doing later.
- Set `h_mm` per scroll for S3 from the labeled letters.

### Labels
- **Rating sheet:** shuffle all frames of one size into a blind contact sheet at fixed physical scale. One person rates each from 0 to 3:
  - 0: nothing;
  - 1: strokes, no letters;
  - 2: some letter-like shapes;
  - 3: legible letters.
- Include 20% null frames as catch trials and 10% duplicates for self-consistency.
- Target: 150 frames at 4 cm² and 150 at 1 cm². At about 6 s each this is roughly 30 minutes.
- **Free weak label:** the count of annotated letter-box centres from `real_letters.json` (`official`: 40 boxes in ds8 coordinates) inside the frame.

### Metrics
Report each per frame size and per signal, as well as for HS.
- AUROC of ratings ≥ 2 against each negative type separately. Do not report only a pooled figure.
- Spearman ρ with the 0 to 3 rating, with a block-bootstrap interval. Blocks are non-overlapping 20 mm cells, because overlapping frames are correlated.
- Separation: the fraction of frames rated ≥ 2 with `z_min ≥ 3`, and the same fraction for frames rated ≤ 1 and for S5.
- Dose-response, which needs no labels: blend each text frame with its own N5a draw, `P_α = max((1 − α)·P, α·null)` for α in {0, 0.25, 0.5, 0.75, 1}. Report the fraction of frames where the score is monotone in α.
- Covariate check: AUROC within ink-fraction terciles. A score that only tracks ink fraction fails here.

## 6. First experiment (about one hour)

Use S1 only, at 4 cm², taking every third pixel of `official_ds8.npy` (57.6 µm).

1. **10 min.** Measure letter height and line pitch on three clear lines; set H. Cut frames at half-frame stride with valid fraction ≥ 0.8 (about 60 to 77). Give each the letter-count weak label and a quick 0 to 3 rating from a contact sheet.
2. **20 min.** Implement B1, B2 and nulls N3a, N4, N5a with K = 10. This is CPU only.
3. **20 min.** Implement A1 with the best available checkpoint at θ in {0°, 90°, 180°, 270°}, on real frames and N3a only.
4. **10 min.** Produce a table of z distributions, AUROC of real against each null, Spearman ρ with the rating, and the calibration check.

| Signal | Promising | Kill |
|---|---|---|
| A1 | AUROC vs N3a ≥ 0.9; median z ≥ 3 on frames rated 3; T10(0°) exceeds T10 at 90° and 180° in ≥ 80% of them | AUROC vs N3a < 0.7, or no orientation preference. Then retrain with narrower rotation augmentation and fine-tune on real crops before retrying |
| B1 | `φ*` within ±5° of horizontal on ≥ 90% of frames rated 3; median z vs N3a ≥ 2; ρ ≥ 0.5 | `φ*` wrong on more than 30% at 4 cm². Then restrict B1 to 10 cm² |
| B2 | AUROC vs N5a ≥ 0.85; ρ ≥ 0.4 | AUROC vs N5a < 0.65, or ρ vanishes within ink-fraction terciles |
| Nulls | z of nulls run as inputs has median within ±0.5 | Otherwise fix the generator first |

Expect B1 against N4 to give z near 0. That is the design working, not a failure.

## 7. Pitfalls

- **Easy-mode positives.** The Scroll 1 ink model was probably trained on labels from this segment. Thresholds from S1 will not transfer to unread scrolls. S3 and the dose-response curve are the only hedges available now.
- **Pitch and scale.**
  - Mixed 2.4, 7.91 and 9.36 µm data, and upsampled predictions whose filename pitch differs from the true pitch. Always carry `pitch_um` explicitly and verify it against a measured line pitch.
  - Hands differ in letter size. The `h_mm` sweep is a multiple comparison and must be repeated on nulls.
- **Edges and masks.**
  - Segment borders create a strong step. Exclude invalid pixels from profiles; never zero-fill for B1.
  - Flattening distortion bends lines near edges. B1 on 10 cm² frames assumes straight lines; fall back to the best of four sub-frames if needed.
- **Ink-model texture.**
  - Tile and stride grids are visible as a fine lattice in `pred_big_preview_3072.png`.
  - Fibre-aligned false positives are periodic and oriented.
  - Blending can leave bands at tile seams.
  - Models with large receptive fields trained on letters can draw letter-like strokes from noise. HS measures how text-like the output is, not whether it is true. Only N6, small-receptive-field models and physical checks (depth profile, agreement across models) address that.
- **Confidence double-counting.** The rank binarisation in section 1 handles this. Still report the partial correlation of HS with ink fraction.
- **Mirror on unread scrolls.** If the side being viewed is uncertain, mirror is not a null.
- **Small n.** There are only about 24 independent 4 cm² frames on S1. Use block bootstraps. Do not tune thresholds and report them on the same frames.
- **Goodhart, if used in training.**
  - Never backpropagate HS or the letter classifier into the ink model. That trains it to paint letters.
  - Use HS only to select regions or checkpoints.
  - Keep a held-out scorer for final evidence: a different seed and a different split of HomerComp writers, never used in any selection loop.
  - Cap pseudo-label selection at one round.
  - Re-run the nulls on the final model's output. A model that has learned the scorer will raise its scores on N6 as well.
