# Neon's overnight gallery, re-scored, and what LetterSeg's letter outputs say

Claude, 2026-11-24. Covers the interactive viewer of Neon's "Overnight Experiments Gallery" (EXPERIMENTS.md sections 71–72) and the checks made while building it. Every number is on the locked PHerc. 1447 w058 / w060 crops of `code/foundation/locked_eval.py` (certainty-masked pixels; ink prevalence 0.243 / 0.262). Tables come from `code/viz/overnight_findings_tables.py`.

## Summary

- The gallery's numbers reproduce. Every overlay re-scored on the same pixels matches Neon's AP to within 0.001.
- The upright Greek prior helps the two donor-only ResUNets on w058 and does not on w060. On w060, upright LetterSeg *lowers* AP for both (ResUNet128 0.572 → 0.563, ResUNet384 0.555 → 0.526). In Neon's own results, upright LetterSeg is within ±0.01 AP of the best generic smoothing on w060 for all five models.
- For argus TTA, most of the "upright beats sideways" gap is the sideways run hurting. Sideways LetterSeg is below the raw map on both windings (0.733 vs 0.763 on w058, 0.608 vs 0.636 on w060), while the upright blend adds 0.009 and 0.006.
- The largest gain in the gallery comes from a second CT model, not the letter prior: 0.7 × argus TTA + 0.3 × hf-epoch-9 gives +0.016 AP on w058 and +0.014 on w060.
- LetterSeg's letter names on model maps are mostly its prior. Its class head is a real output, but on these maps the named letter holds a median 12–18% of the class mass against 10–12% for the runner-up. Names are almost all Α and Ε, and the reversed-depth null gets the same names. Only on the human ink labels does it name letters confidently (median share 0.65–0.66) and with variety.
- Where LetterSeg puts letter *centres* carries some signal on w058 and none on w060 (below). Each run names only 10–16 letters per crop, so these differences are small samples.

## 1. The viewer

Published as a private artifact: https://claude.ai/artifact/Tv66ozvyMNmWfhKCwttrP5. It shows:
- **Flat view:** the 16 CT layers of each locked crop, with any of 20 overlays on top. Two overlays can be swipe-compared, with a ground-truth outline and pixel readout.
- **3D view:** the published tifxyz surfaces of both crops in scroll coordinates, carrying the same overlay.
- **LetterSeg letters:** stroke colouring by named letter, and centre glyphs drawn turned or mirrored the way LetterSeg saw them.

Regenerate with `.venv/bin/python -I code/viz/overnight_viewer.py` (`--build-only`, `--letters-only`, `--serve`). The command and how to add a model are documented in `AGENTS.md`.

**Prior art from people on the project:**
- The official data browser streams Zarr volumes, 3D ink and surface predictions into Neuroglancer.
- VC3D (desktop) has an overlay selector for published surface predictions.
- Johannes Rudolph's Segment Browser shows every released segment's layers with open-source ink results, using OpenSeadragon.
- Paul Geiger's ScrollSleuth does in-browser volume rendering of cropped segment volumes.
- Yao Hsiao's three.js segment and volume viewers, and wj-wt-ftt, which compares 3D ink predictions with the volume.

None of these can run inside an artifact, which cannot fetch from outside hosts. The viewer therefore ships two crops (~34 MB of images) and borrows their ideas:
- flattened layers with ink overlays (Segment Browser)
- the map draped on the real surface (segment viewer)
- colour maps and thresholds applied on the GPU (Neuroglancer)

At whole-segment scale the project's own route is better: extra Zarr layers in Neuroglancer, or OpenSeadragon tiles.

## 2. Overlays on the locked pixels

| Overlay | w058 AP | w058 AUC | w060 AP | w060 AUC |
|---|---|---|---|---|
| argus-v3, one pass | 0.728 | 0.856 | 0.604 | 0.760 |
| argus-v3, 256 px + 8× TTA | 0.762 | 0.872 | 0.636 | 0.792 |
| Studio hf-epoch-9 | 0.744 | 0.852 | 0.578 | 0.710 |
| ResUNet128, 2 donor scrolls | 0.646 | 0.800 | 0.572 | 0.748 |
| ResUNet384, 2 donor scrolls | 0.583 | 0.809 | 0.555 | 0.748 |
| ResUNet128 + Gaussian blur σ = 8 | 0.650 | 0.803 | 0.574 | 0.748 |
| ResUNet128 + LetterSeg upright | 0.683 | 0.835 | 0.563 | 0.746 |
| ResUNet128 + LetterSeg sideways 90° | 0.652 | 0.812 | 0.538 | 0.725 |
| ResUNet128 + LetterSeg mirrored | 0.673 | 0.834 | 0.554 | 0.749 |
| ResUNet384 + LetterSeg upright | 0.637 | 0.830 | 0.526 | 0.747 |
| ½ argus TTA + ½ LetterSeg upright | 0.772 | 0.876 | 0.642 | 0.795 |
| ½ argus TTA + ½ LetterSeg sideways | 0.766 | 0.873 | 0.636 | 0.792 |
| 0.7 argus TTA + 0.3 hf-epoch-9 | 0.778 | 0.877 | 0.650 | 0.792 |
| Self-training, raw-confidence pseudo-labels | 0.588 | 0.809 | 0.576 | 0.760 |
| Self-training, Greek-prior pseudo-labels | 0.588 | 0.811 | 0.574 | 0.755 |
| argus-v3, reversed depth | 0.218 | 0.468 | 0.257 | 0.496 |
| ResUNet384 reversed + LetterSeg upright | 0.243 | 0.518 | 0.250 | 0.487 |
| Self-training on reversed depth | 0.218 | 0.469 | 0.248 | 0.487 |

The LetterSeg maps were recomputed, because `h2_causality_controls.py` did not save them. Sideways here is the 90° view only, while Neon averaged 90° and 270° (0.652 vs 0.659 on w058). The self-training maps are Neon's saved outputs; each winding's model was adapted on the other winding's unlabelled CT.

## 3. The Greek prior on the second winding

Neon's own results for w060 (`h2_causality_results.json`):

| Model | raw | best generic smoothing | upright (best of pure / 50% blend) | upright minus best generic | sideways |
|---|---|---|---|---|---|
| argus256tta | 0.636 | 0.636 | 0.642 | +0.005 | 0.608 |
| argus-v3 | 0.603 | 0.604 | 0.608 | +0.004 | 0.567 |
| hf-epoch-9 seamless | 0.578 | 0.592 | 0.593 | +0.001 | 0.580 |
| ResUNet128 (scratch_scaled_100pct) | 0.572 | 0.574 | 0.575 | +0.001 | 0.542 |
| ResUNet384 (scratch) | 0.555 | 0.555 | 0.548 | −0.007 | 0.500 |

On w058 the ResUNet gains are real against every control:
- ResUNet128: upright 0.683, against sideways 0.659, mirrored 0.674, best blur 0.654.
- ResUNet384: upright 0.637, against 0.586 / 0.599 / 0.585.

On w060 they disappear. "Upright beats sideways in 9 of 10 pairs" holds, but on w060, and for argus on both windings, sideways LetterSeg is below the raw map. That comparison mostly shows a wrong orientation damaging the map; it does not show the upright prior adding to it.

The claim that survives two windings:
- Upright LetterSeg does no harm to argus TTA and adds under 0.01 AP.
- It helps weak maps on one of the two windings.
- Testing it needs more labelled windings than two.

## 4. What LetterSeg's letter outputs say

LetterSeg (`code/letters_truth/letterseg.py`) has three outputs: ink strokes; a class map over 24 Greek letters plus "none" at 1/4 resolution; and a letter-centre heat map. It never emits a list of letters. Its docstring defines a letter as "a centre peak + its class + the ink pixels around it".

The viewer builds that list as follows:
- **Centres:** peaks of the centre map, keeping only peaks with no stronger peak within 2.7 mm (Neon's 71-cell window).
- **Names:** each centre is named by the letter with the largest share of class probability × LetterSeg ink within 1.6 mm, the rule of Neon's orientation score.
- **Turned or mirrored runs:** outputs are mapped back to the original frame.

The table counts centres with strength ≥ 0.2 inside the labelled area:
- **ink:** mean ground-truth ink share in a 2.5 mm box (about one letter) around each centre.
- **share:** the named letter's share of the class mass; an even split over 24 letters gives 0.042.

| LetterSeg run | Winding | n | ink | median share | median runner-up | most frequent names |
|---|---|---|---|---|---|---|
| ResUNet128, upright | w058 | 12 | 0.442 | 0.18 | 0.11 | Ε 6, Α 6 |
| ResUNet128, upright | w060 | 13 | 0.340 | 0.14 | 0.11 | Ε 9, Ν 1, Ο 1 |
| ResUNet128, turned 90° | w058 | 13 | 0.361 | 0.15 | 0.10 | Ε 4, Ι 4, Ν 3 |
| ResUNet128, turned 90° | w060 | 11 | 0.355 | 0.13 | 0.10 | Ι 3, Ε 3, Τ 2 |
| ResUNet128, mirrored | w058 | 13 | 0.393 | 0.16 | 0.12 | Α 7, Ο 2, Ν 2 |
| ResUNet128, mirrored | w060 | 11 | 0.372 | 0.14 | 0.11 | Ε 8, Α 2, Ι 1 |
| ResUNet384, upright | w058 | 12 | 0.438 | 0.18 | 0.12 | Α 7, Ε 3, Ϲ 1 |
| ResUNet384, upright | w060 | 13 | 0.413 | 0.15 | 0.11 | Α 4, Ε 4, Ο 2 |
| argus-v3 TTA, upright | w058 | 12 | 0.442 | 0.34 | 0.15 | Α 5, Ε 3, Κ 1 |
| argus-v3 TTA, upright | w060 | 10 | 0.465 | 0.21 | 0.12 | Α 3, Ε 2, Τ 2 |
| Reversed-depth ResUNet384 (null) | w058 | 15 | 0.273 | 0.14 | 0.10 | Ε 9, Ι 2, Ν 2 |
| Reversed-depth ResUNet384 (null) | w060 | 12 | 0.327 | 0.12 | 0.11 | Α 5, Ε 4, Τ 2 |
| Ground-truth ink (reference) | w058 | 10 | 0.495 | 0.66 | 0.15 | Α 3, Ε 2, Δ 2 |
| Ground-truth ink (reference) | w060 | 12 | 0.432 | 0.65 | 0.16 | Ο 4, Α 2, Ϲ 2 |

**Centres.**
- On w058, upright runs put centres on more real ink (0.44) than sideways (0.36), mirrored (0.39) or reversed depth (0.27). The human-ink reference reaches 0.50; prevalence is 0.24.
- On w060 the ResUNet128 upright run is no better than its controls (0.34 vs 0.36 / 0.37). argus TTA is highest (0.47).
- With 10–16 centres per cell, differences under about 0.05 are not meaningful.

**Names.**
- On model maps, the winning letter barely beats the runner-up, and the names are nearly all Α and Ε, two of the most common Greek letters.
- The reversed-depth null, which has no ink, is named the same way with the same margins.
- argus TTA on w058 is somewhat more decisive (median 0.34).
- Fed the human ink labels, LetterSeg names letters with a 0.65 median share and a spread of letters.
- So the names on model maps reflect LetterSeg's prior and cannot be read as recognised letters. No letter-level ground truth exists on PHerc. 1447 to check them; its labels mark ink, not letters.

This matches LetterSeg's earlier evaluations:
- **Held-out synthetic pages** (`outputs/letterseg/foldA_train.json`): it names 13% of letters correctly at their true centres at the ink strength of the weak model's map (0.10–0.15; chance 4%), and 43% on clean strokes.
- **Scroll 1, 161 verified letters** (`outputs/letterseg/eval_foldA.md`): it identified 11 unaided on the weak model's map (22 when told where each letter is), against 97 on the standard model's map.

## 5. Consequences

- **Citing H2:** the prior's effect is model- and winding-dependent and under 0.01 AP on the best model. More labelled windings are needed before calling it causal.
- **LetterSeg as a referee or prior:** use its ink output and centre placement, not its letter names, on maps of this quality. A naming-based score would mostly reward Α and Ε.
- **The viewer** currently draws every glyph with the same weight. It should fade or hide glyphs by naming share so the prior does not look like a reading.
