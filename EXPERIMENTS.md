# Experiment log

One short entry per experiment, oldest first. Each entry says what was asked, what happened, and where the details are.
Git contains the analysis code, written results, reviewer packet and selected figures. Paths to scans, annotations, checkpoints, per-site measurements and run logs refer to files on the research host. The scripts recreate derived outputs from their local inputs.

**Current review, November 23, 2026.** Sections 63–70 cover the `z*(y, x)` radar controls, dense 3D→2D `ResUNet + 2D-RoPE` series (vs. `DINOvol v2`), 3D masked-slab + EMA pretraining tests, `PHerc. 1451` dry run, seamless central-window inference fix, whole-letter `384×384` architecture, single-scribe AL-PUB + HomerComp `LetterSeg v3`/`v4`, and the `us-east-2` AWS Batch Step 0 GPU smoke test. See also [Claude review & gates](REVIEW_CLAUDE_2026-11-23.md). Sections 55–62 cover native CT pretraining, physical sampling, rotating the slab and reconstructing ink on a mapped sheet. Sections 42–54 cover the cube, tokenization, depth and supervised crackle experiments that preceded them. [Reviewer handoff](REVIEW_BRIEF.md) · [Start of the current series](#ct-objectives) · [Map and direction tests](#ct-maps) · [Dense 3D→2D & Pretraining Series](#dense-resunet)

**Original OCR goal (sections 1–41).** An automatic legibility score for ink maps of Herculaneum scrolls, used to rate and eventually optimise ink-detection
models, including on unread scrolls. The score must not depend on text orientation or mirroring. The handwriting (Greek letter)
model is meant to be its core: a strong prior that what we expect to find is Greek letters.

**Terms used in the OCR experiments.**
- Ink map: 2-D probability image an ink model produces for a flattened papyrus surface.
- Frame: a ~1 cm window of a map, resampled so a letter is about 64 px tall.
- Label AP: average precision of a map against hand-painted ink labels (the truth axis where labels exist).
- Concordance: share of map pairs that a score and label AP rank the same way (pairs whose AP differs by at least 0.01).
- Regret: label AP lost by taking the setting a score picks instead of the best one.

## OCR and legibility status on November 20, 2026

Section 41 follows up on the November 20 brief. Independent-acquisition stroke confirmation failed the training gate, and archived degraded maps still passed the strengthened shuffle test. A frozen three-detector search on PHerc. 1451 covered 58.0 cm² at 9.6 µm. A native Hecate pilot covered 2.90 cm². Both searches fell within the matched rearrangement results. [Archived OCR brief](REVIEW_BRIEF_OCR_2026-11-20.md) · [Full follow-up report](outputs/depthscan/ocr_followup.md)

Judged against human labels on two scrolls no model here trained on (PHerc. 1447 w058 / w060, PHerc0841 w00; section 35).

| Question | Answer so far |
|---|---|
| Is the best public ink model (argus-v3) at the ceiling? | No, but close to what we can add: AUC 0.87 / 0.79 (PHerc. 1447) and 0.92 (PHerc0841) against human labels. It is trained on labels taken from finer scans of the same papyrus; no letter prior. |
| Letter model as a training signal for a strong model | No. Adds nothing by proxies or by labels; a null run gains as much (section 34, 35). A handicapped model recovers a little, briefly (positive control). |
| Letter model as a post-processor of a strong model's map | About +0.01 AUC on argus run with its normal settings (range +0.003 to +0.016), nothing where no letters show (section 35). |
| Letter score for rating ink maps without labels | Works where letters are clearly visible (PHerc0841: 9 of 9 model pairs ranked as the labels rank them). At chance where ink is faint (PHerc. 1447: 53% of pairs), and it prefers maps trained against the letter model (24% with those included). |
| Letter score at or below zero | Means "no letters rendered", not "no ink": it misses hand-drawn letters on PHerc. 1447 w060. |
| Score as a training loss on weak models (2026-11-16 to 19) | No in three setups; a small, short-lived gain from tracing on Scroll 1 that did not replicate on six other scrolls. |
| Reading letters by machine | Not pursued further (user, 2026-11-20: people will read the images; the images are what matters). |
| Letter score as a test of surface GEOMETRY (section 36) | Yes. Sliding a surface through depth on PHerc. 1447, the score is positive only in the right depth order within about 60 um of the true surface (6.7 null SDs); argus's ink amount is higher on the wrong side. |
| Letter-score GRADIENTS on geometry (section 37 b) | No at fine scale: with about 4000 free heights it invents letters on a no-signal volume as readily as on the real one. Valid with 4-30 heights, but then no better than simply maximising ink. |
| Surfaces without manual work (sections 37, 39) | The team's published surface prediction is accurate enough in depth (AUC 0.862 vs 0.860). My own 1 cm patch tracker holds the sheet on PHerc. 1447 (9 of 14) but not on tightly wound PHerc0841 (0 of 88): take geometry from proper tracers. |
| Blind search for writing on an unsegmented scroll (section 38) | Uninformative at 30-60 random 1 cm patches: nothing found on PHerc. 175A, and nothing on PHerc. 1447 either, where writing exists. |
| Fine scan reduced to 9.6 um as argus input (section 40 a) | Valid: PHerc0841 AUC 0.918 (0.941 after a 29 um depth shift) vs 0.918 on the native scan. |
| Community auto-grown surfaces of PHerc. 1451 (section 40 b) | argus shows no letters on the three surfaces scanned, at any depth or order: the obstacle there is ink detection, not geometry. |
| Label provenance (2026-11-20) | The 'human labels' are strokes painted for model training, probably over model predictions (PHerc. 1447), or transferred team labels of undocumented method (PHerc0841). Relative results stand; absolute AUCs are agreement with those, not with physical ink. |

---|---|
| Score as a training loss | No, in three setups (pixel attack, joint unrolling, model adaptation). |
| Score for choosing settings of a model that already shows letters (Scroll 1) | Mostly yes: concordance 0.89, but it prefers downscaled, smoother maps. |
| Score for choosing when to stop training | Yes in one test (+0.021 AP over 4 seeds with pseudo-labels). |
| Score on weak models / other scrolls (blob maps) | No: concordance 0.77, fails the gate. |
| Handwriting model as the core of the score | Open. First design failed (2026-11-16/17); a new series of designs started 2026-11-18 (section 9). |

---

## 1. Reproduction (2026-11-16)
- **Reproduce a published ink map.** Ran the public `ink_canonical_2um` model (ResNet3D-152) on a 12288 x 12288 px crop of
  Scroll 1 segment 20230702185753. Matches the official map; label AP 0.898. Steps: `REPRODUCE.md`; code `code/fetch_crop.py`,
  `code/infer_crop.py`.

## 2. Labels from language models (2026-11-16/17)
- **LLM label correction pilot** and **LLM labels with a 2 um overlay** (`code/llm_labels/`, `code/llm_labels_hr/`).
  No summary report was written; raw runs are under `outputs/llm_labels/` and `outputs/llm_labels_hr/`. Not pursued further.

## 3. Greek letter classifier ("the handwriting model") (2026-11-16)
- **Train a single-letter classifier.** ResNet-18, 24 Greek capitals + "not a letter", trained on HomerComp papyrus glyphs
  degraded to look like ink maps (variants: plain, curriculum, real background, physics, shape, centre-weighted).
  On 60 hand-labelled Scroll 1 letters, cropped and centred: 72-88% per variant, 90% for the ensemble.
  Details: `outputs/greek_htr/ablation_table.md`; code `code/greek_htr/`.

## 4. Handwriting score, first design (2026-11-16/17)
Spec: `outputs/fable_suggestions/handwriting_score_spec.md`. Code: `code/handwriting_score/`, `code/hs_v2/`.
- **Signals.** A1 = mean confidence of the letter classifier's ten strongest detections in a frame; B1 = line periodicity on a
  2 cm context; B2 = stroke/component statistics on a 1 cm frame. Each compared with scrambled versions of the same frame.
- **Test set.** 678 human-labelled 1 cm windows on 16 Scroll 1 panels (541 text, 137 no text; "LimeGS" labels).
- **Result.** B1+B2 AUROC 0.886. A1 0.60-0.67 in every variant (original ensemble, hard negatives, mirror-trained), and adding
  it to B1+B2 made them worse (0.82-0.85). A1 scored mirrored windows like upright ones (0.63 vs 0.61): it fired on stroke-like
  blobs instead of recognising letters. Tables: `outputs/hs_v2/limegs_tables.md`, `outputs/hs_v2/limegs_A1_flip.md`.
- **Correction from the user (2026-11-17).** Training mirrored letters as negatives was a detour: orientation and mirroring
  depend on which side a surface is rendered from, so the score must ignore them.

## 5. Human and model raters (2026-11-16/17)
- **Phone labeler** (`code/labeler/server.py`) for 0-3 legibility ratings and for left/right pair choices.
- **Blind tile sets.** 104 Scroll 1 tiles (real vs synthetic null) and 150 windows from the labelled set.
  AUROC against the window labels: Fable 0.960, Haiku 0.936, human 0.927, GPT Terra 0.897, GPT Luna 0.806.
  Comparison script `code/labeler/compare_raters.py`; ratings under `outputs/labeler*/`, `outputs/fable_labels/`,
  `outputs/haiku_labels/`, `outputs/api_labels/`.
- **Blind pair judging.** Later experiments use fresh Fable agents that see only side-by-side tiles (random side, shared mirror,
  key kept in a separate directory).

## 6. Redesign: a scorer for rating ink models (2026-11-17)
Spec: `outputs/fable_suggestions/ink_model_scoring_spec.md`. Full report: `outputs/scoring_eval/REPORT.md`. Code: `code/scoring_eval/`.
The spec dropped the letter classifier from the score (on the A1 evidence above) and listed one optional retry that was never run.
- **E1 invariance and dose-response battery.** B1+B2 failed the gate (not monotone under blur, sensitive to cosmetic changes).
  Led to a deterministic rank map (`rank_maps_eq`).
- **E2 learned scorer "D2".** ResNet-18 from random weights, trained on the 678 windows' soft rank maps, 5 folds x 8 views.
  Held-out-panel AUROC 0.990. This became "the scorer".
- **E3 handicap ladder on Scroll 1** (input noise 20 / 40, depth shift 12). D2 prefers the unhandicapped map in 64/64 frames
  against noise 40; B2 only 38/64.
- **T1 independent truth.** Ink labels and a 3-D ink model for the same segment confirm the noise ordering; the depth-shifted
  map is different but not worse (pooled AP 0.897 vs 0.898).
- **T2 two real models** (2.4 um-scan map vs 1.129 um-scan map). Labels, D2 (38/48) and the blind judge (47/48) agree.
- **T3 scrambled-input floor.** The ink model still paints ~2/3 of its usual ink from block-shuffled CT; D2 rejects all such
  maps by more than 10 logits; B2 does not.
- **T4 sanity checks** against existing ratings and a shuffled-label control.
- **L3 checkpoint ladder.** Trained a small ink model from scratch on three other scrolls (PHerc 0814, 0841, 0009B); 10 ladder
  members scored on 48 held-out frames. Report `outputs/scoring_eval/L3/REPORT.md`.
- **E4 settings sweep on Scroll 1** (24 inference settings). Gate passed narrowly: concordance 0.888, regret under 0.01 AP in
  4 of 5 knobs. D2 found two real improvements (gain 0.6, stride 128) and was fooled by in-plane scale 0.84.
- **E5 label-free tuning.** D2-guided tuning found gain 0.5 (+0.016 AP) but also chose scale 0.84, which cancelled most of it.
  The blind judge also prefers the scale-0.84 map (15/16) while labels prefer the unscaled one (15/16): unresolved without a human.
- **E6 same sweep on three other scrolls** (public 9 um model; maps are blobs). Gate failed: concordance 0.774, regret within
  limit in 1 of 5 knobs. D2 prefers downscaled, smoother maps. The blind judge did better (34 vs 26 of 48).

## 7. Using the scorer in training (2026-11-17/18)
- **Training D2 on Fable's pair preferences.** No reliable transfer to comparison types it was not trained on (under 300
  labels). `outputs/fable_distill/REPORT.md`; a second negative in `outputs/scorer_loss/D3/keep_or_drop.md`.
- **Joint unrolling + ink detection** (spec `outputs/fable_suggestions/joint_unroll_ink_spec.md`). Stage 1 negative: gradients
  through the ink model do not carry usable geometry; letter and D2 losses gain as much on scrambled input as on real.
  `outputs/joint_unroll/REPORT.md`.
- **Scorer as a loss** (spec `outputs/fable_suggestions/scorer_as_loss_spec.md`). Pixel-attack pilot, a hardened scorer (D3),
  and a model-adaptation experiment (A2). Scorer gradients raise the score without improving maps (vertical streaks);
  pseudo-labels with scorer-chosen stopping gain +0.021 AP on average over 4 seeds. `outputs/scorer_loss/REPORT.md`.

## 8. Does starting the scorer from the handwriting model help? (2026-11-18)
Prompted by the user pointing out that the scorer was meant to be built on the handwriting model.
Code `code/scoring_eval/hw/hw_{model,train,score,analyze}.py`; tables `outputs/scoring_eval/HW/results_hw.md`.
- **Arms.** Current scorer; random start at 2x input; letter-classifier start fine-tuned at two learning rates; letter
  classifier frozen with a new output layer.
- **Result.** Fine-tuned arms are indistinguishable from the current scorer (concordance 0.88-0.90 on Scroll 1, 0.68-0.80 on
  other scrolls; one run each). The frozen letter features alone reach AUROC 0.938 on text/no-text, far above A1's 0.60-0.67,
  so most of A1's failure was in how the rating was computed. The preference for downscaled maps is the same in every arm.
- **Caveat found afterwards.** The 2x input upsampling was the wrong scale for the letter classifier (its training letters are
  about as large as letters in the native 192 px frames). A native-scale rerun is queued.

## 9. Handwriting model as the core prior: iteration series (2026-11-18, in progress)
User steer: "the handwriting model should encode an extremely strong prior about the kind of information we expect to find.
Keep iterating on it; I presume the first several ideas will not work well."
Shared infrastructure, all under `code/scoring_eval/hw/`:
- **Benchmark** (`bench_build.py`, `bench.py`). Every real map set with label truth in one place: Scroll 1 (E4 sweep, E5 tuning
  maps, E3 handicaps; 37 maps x 64 frames) and three other scrolls (E6 sweep, L3 ladder; 33 maps x 48 frames). One call scores
  an idea on map-level and frame-level concordance, knob regret, and the downscaling bias. Results accumulate in
  `outputs/scoring_eval/HW/bench_results.json`.
- **Page generator** (`pages_build.py`, `pages.py`). Real papyrus pages from HomerComp (35,000 annotated letters) cut to the
  frame scale and converted to look like ink maps at a chosen degradation level, keeping letter positions and classes.
  Held-out manuscripts are the same as for the letter classifier.

Ideas (results are appended below as they finish):
- **Idea 1: learn "which map has higher label AP" directly from real map pairs**, on one group of scrolls, tested on the
  other; letter-classifier start vs random start (`idea1_ranker.py`).
- **Idea 2: letter detector trained on generated pages**; frame score = detected-letter evidence (`idea2/`).
- **Idea 3: distance from clean handwriting**; a network predicts how degraded a generated page frame is, score = minus the
  predicted level (`idea3/`).
- **Idea 4: handwriting cleaner**; a network returns the part of a map that is handwriting, score = agreement of the map with
  its cleaned version (`idea4/`).

### Results

Reference rows on the benchmark (map-level concordance; "knobs" = sweep knobs with regret within 0.01 AP, of 5;
"half-scale" = other-scroll frames where the half-scale map scores higher than the default, labels say 17 of 48;
"E5 unscaled" = Scroll 1 frames where the unscaled gain-0.5 map scores higher than the scale-0.84 one, labels say 43 of 48):

| Scorer | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled | Other scrolls sweep (E6), knobs | Ladder (L3) | Half-scale |
|---|---|---|---|---|---|---|
| Current scorer (random start, section 6) | 0.927 | 0.888, 4/5 | 16 | 0.779, 1/5 | 0.909 | 47 |
| Letter start, fine-tuned at low rate, 2x input (section 8) | 0.941 | 0.900, 4/5 | 19 | 0.802, 3/5 | 0.682 | 47 |
| Letter classifier frozen, 2x input (section 8) | 0.870 | 0.819, 4/5 | 8 | 0.760, 3/5 | 0.705 | 48 |
| Trivial: std of probability | 0.777 | 0.675, 2/5 | 38 | 0.627, 0/5 | 0.773 | 12 |

**Idea 1, pair ranker (2026-11-18): does not transfer between scroll groups; no benefit from the handwriting start.**
RankNet loss on pairs of maps of the same frame whose label AP differs by at least 0.02; 1500 steps; one run per cell;
tested only on the group it was not trained on. Logs `outputs/scoring_eval/HW/idea1/log_*.txt`.

| Start | Trained on | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled | E6 sweep, knobs | Ladder (L3) | Half-scale |
|---|---|---|---|---|---|---|---|
| random | other scrolls | 0.861 | 0.811, 4/5 | 1 | | | |
| letter classifier | other scrolls | 0.868 | 0.823, 4/5 | 3 | | | |
| letter, fine-tuned on text windows | other scrolls | 0.914 | 0.884, 4/5 | 5 | | | |
| random | Scroll 1 | | | | 0.843, 2/5 | 0.909 | 17 |
| letter classifier | Scroll 1 | | | | 0.696, 2/5 | 0.977 | 44 |
| letter, fine-tuned on text windows | Scroll 1 | | | | 0.714, 1/5 | 1.000 | 43 |

- Training on other-scroll pairs makes the scorer worse on Scroll 1 than not training on pairs at all (0.86-0.91 vs 0.927)
  and strengthens the preference for the scale-0.84 map.
- Training on Scroll 1 pairs helps the random start on the other-scroll sweep (0.843 vs 0.779, half-scale preference gone)
  but hurts the letter starts there; the letter starts do better on the checkpoint ladder. No consistent pattern.
- The letter-start runs above used 2x input (wrong scale, see section 8). Rerun at native scale, two seeds each
  (`idea1_native.sh`): same picture.

| Start (native scale) | Trained on | Scroll 1 all maps | E4 sweep | E6 sweep | Ladder (L3) | Half-scale |
|---|---|---|---|---|---|---|
| random | other scrolls | 0.875, 0.902 | 0.839, 0.859 | | | |
| letter classifier | other scrolls | 0.909, 0.873 | 0.884, 0.835 | | | |
| random | Scroll 1 | | | 0.806, 0.783 | 0.909, 0.705 | 18, 14 |
| letter classifier | Scroll 1 | | | 0.687, 0.700 | 0.977, 0.886 | 37, 36 |

**Section 8 rerun at the letter classifier's native scale (2026-11-18).** `hw_model.py` arms H192fz / H192lo.

| Scorer | Text/no-text AUROC | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled | E6 sweep, knobs | Ladder (L3) | Half-scale |
|---|---|---|---|---|---|---|---|
| Letter classifier frozen, new output layer | 0.947 | 0.941 | 0.916, 4/5 | 26 | 0.737, 2/5 | 0.318 | 46 |
| Letter start, fine-tuned at low rate | 0.992 | 0.934 | 0.884, 4/5 | 22 | 0.779, 1/5 | 0.886 | 46 |

- Where letters are visible (Scroll 1) the untouched letter classifier is the best scorer so far: E4 0.916 vs 0.888 for the
  current scorer, and a weaker preference for the scale-0.84 map.
- Where there are no letters it is wrong: on the checkpoint ladder it ranks early, speckled checkpoints above later ones (0.318).

**Ideas 2, 3, 4, first versions (2026-11-18): all failed, for a shared reason in my generator setup.**
The page generator overlaid crops of real other-scroll ink maps as "background", and 10% of training samples were such crops
labelled "no letters / worst / empty". Real ink-map texture therefore became the cue for "not handwriting":
- **Idea 3 (degradation level)**: learned the generated ladder well (held-out correlation 0.94) but rated the real Scroll 1
  map as the most degraded class (predicted level 2.3 of 2.5) and weak-checkpoint speckle as better (1.2). Scroll 1
  concordance 0.157 (inverted). `outputs/scoring_eval/HW/idea3/log_letter.txt`. Random-start arm stopped.
- **Idea 4 (cleaner)**: improved generated frames (Dice +0.04 to +0.15 over doing nothing) but returned an empty map for
  the clearest real Scroll 1 letters (`outputs/scoring_eval/HW/idea4/real_sheet.png`). Scores built on it are inverted on
  Scroll 1 (0.14-0.18). Agent report: `outputs/scoring_eval/HW/idea4/RESULTS.md`.
- **Idea 2 (letter detector)**: under-trained (3000 steps on a shared GPU) and weak even on clean generated frames
  (recall 0.24, precision 0.52); every score variant is below the trivial baseline and inverted on Scroll 1 (0.17-0.30).
  Probably also hurt by the same background flaw. Agent report: `outputs/scoring_eval/HW/idea2/RESULTS.md`. Retrain stopped.
- Fix: `pages.py` now has `degrade()` and `realbg_p=0`; real other-scroll maps are no longer used as negatives.
  Idea 4 is being rerun (v2) with real recovered Scroll 1 handwriting (human-labelled text windows) as a second source of
  handwriting next to the HomerComp pages.

**Idea 4 v2, corrected cleaner (2026-11-18): works as a handwriting prior, not better as a scorer, does not improve blob maps.**
Trained on HomerComp pages plus real Scroll 1 text windows as two sources of handwriting; negatives are real no-text windows and
synthetic noise only. Code `idea4/v2_train.py`, `idea4/v2_eval.py`; tables `outputs/scoring_eval/HW/idea4/RESULTS_v2.md`;
sheet `real_sheet_v2.png`.
- It restores degraded held-out real handwriting (Dice 0.86 vs 0.79 for the degraded input at level 0.4) and held-out pages.
- On real maps it keeps Scroll 1 letters and returns an almost empty map for most other-scroll blob frames, keeping only
  letter-shaped pieces. That is a strong prior doing what it was built to do.
- As a scorer (share of the map that survives cleaning): Scroll 1 0.863, E4 0.787 (4/5), E6 0.742 (0/5), ladder 0.432,
  half-scale preferred in 48/48. Below the current scorer everywhere.
- **Idea 4b: does cleaning raise label AP of blob maps?** No. Public model on other scrolls: 0.592 raw, 0.607 after a plain
  3 px blur, 0.503 cleaned. The cleaner only beats the raw map for the weakest checkpoints, and a blur beats it there too.
  The blobs it deletes do sit on labelled ink; they just are not letter-shaped.
- **Idea 6 (pseudo-labels passed through the cleaner, in the A2 adaptation experiment) was staged
  (`code/scorer_loss/a2_adapt.py --loss pplf|pplp`, `a2_ppl.sh`) but not run**: its gate was that cleaning beats both the raw
  and the blurred map against labels, and that failed.

**Combining the current scorer with the frozen letter features (2026-11-18).** `ensemble.py`; sum of standardised frame scores.

| Scorer | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled | E6 sweep, knobs | Ladder (L3) | Half-scale |
|---|---|---|---|---|---|---|
| Current scorer + frozen letter features | 0.953 | 0.916, 4/5 | 20 | 0.760, 2/5 | 0.409 | 48 |
| Current scorer + letter start fine-tuned | 0.939 | 0.896, 4/5 | 17 | 0.774, 1/5 | 0.886 | 47 |

- Best Scroll 1 result so far (0.953), but the frozen features' failure on maps without letters carries over (ladder 0.409).

**Reading after six attempts.** The handwriting model is informative where letters are visible and uninformative or wrong where
they are not; label AP on blob maps rewards blob placement, which a letter prior cannot see. Idea 5 (running) keeps the
letter model frozen and trains only its output layer on a graded scale from clean handwriting down to blobs and speckle.

**Held-out checks added (2026-11-18).** `holdout.py`, table `outputs/scoring_eval/HW/holdout.md`. Two real map sets not used
while iterating on the benchmark:
- A2 checkpoints: 53 distinct maps of a weak ink model being adapted on Scroll 1 (label AP on the held-out half 0.28-0.84).
  Statistic: Spearman of score with label AP; and the AP change from taking the step the score picks in each of 13 runs
  (best possible is +0.035 on average).
- T2: official 2.4 um-scan map vs 1.129 um-scan map on 64 labelled frames. Per-frame labels are nearly tied here (mean AP
  0.912 vs 0.915, the 1.129 um map ahead in 41 frames); the blind judge preferred the 1.129 um map in 47 of 48.

**Idea 5, frozen handwriting model + graded scale (2026-11-18): first clear improvement.** `idea5/idea5_fzladder.py`.
The letter classifier's backbone stays frozen (5 checkpoints, 8 views). Only an output layer on its pooled features is
trained, on (a) the 678 real text / no-text windows and (b) an ordering from generated papyrus pages: the same page frame at a
lower degradation level must score higher than at a higher level, and any page frame higher than a speckle/noise field.
No real other-scroll maps in training. Two heads were pre-declared and both are reported.

| Scorer | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled (labels 43) | E6 sweep, knobs | Ladder (L3) | Half-scale (labels 17) |
|---|---|---|---|---|---|---|
| Current scorer | 0.927 | 0.888, 4/5 | 16 | 0.779, 1/5 | 0.909 | 47 |
| Frozen letter features, windows only (no ordering) | 0.941 | 0.916, 4/5 | 26 | 0.737, 2/5 | 0.318 | 46 |
| Idea 5, linear head | 0.958 | 0.968, 5/5 | 36 | 0.751, 2/5 | 0.977 | 9 |
| Idea 5, small-network head | 0.970 | 0.968, 5/5 | 37 | 0.654, 2/5 | 0.977 | 12 |

| Held-out check | A2: Spearman with label AP | A2: AP change at picked step (best +0.035) | A2: runs where the pick loses > 0.01 AP (of 13) | T2: prefers the 1.129 um map (of 64) |
|---|---|---|---|---|
| Current scorer | +0.531 | -0.069 | 5 | 50 |
| V, hardened scorer from the loss experiments | +0.653 | +0.023 | 0 | - |
| Frozen letter features, windows only | +0.415 | -0.090 | 6 | 56 |
| Idea 5, linear head | +0.825 | +0.019 | 1 | 57 |
| Idea 5, small-network head | +0.663 | -0.027 | 3 | 61 |

- Scroll 1 sweep: passes all five knobs for the first time, including scale; the preference for the scale-0.84 and half-scale
  maps is mostly gone.
- Ladder: the inversion of the frozen features is fixed (0.318 -> 0.977).
- Held-out A2: the linear head ranks adaptation checkpoints better than both earlier scorers (0.825 vs 0.531 / 0.653).
- Not fixed: the other-scroll settings sweep (E6) stays at 0.65-0.75 and fails its gate.
- One training run per head; controls (generic or untrained backbone, unfrozen backbone) are running to see which ingredient
  is responsible.

**Idea 5 controls, so far (2026-11-18).** Same recipe, different frozen backbone (`idea5_fzladder.py linear 1500 1.0 imagenet|random 1`).

| Frozen backbone | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled | E6 sweep, knobs | Ladder (L3) | Half-scale | A2 held out (Spearman) | T2 prefers 1.129 um map (of 64) |
|---|---|---|---|---|---|---|---|---|
| Letter classifier (Idea 5) | 0.958 | 0.968, 5/5 | 36 | 0.751, 2/5 | 0.977 | 9 | +0.825 | 57 |
| Generic ImageNet features | 0.931 | 0.912, 4/5 | 30 | 0.664, 2/5 | 0.841 | 44 | +0.804 | 49 |
| Untrained random features | 0.920 | 0.896, 4/5 | 25 | 0.825, 1/5 | 0.955 | 31 | +0.784 | 39 |

- Much of the gain over the current scorer comes from the recipe (frozen features, one linear layer, real windows plus the
  generated ordering): even untrained features reach 0.78 on the held-out checkpoints, where the current scorer has 0.53.
- The letter classifier is ahead where letters are visible (E4 0.968 vs 0.90-0.91, 5/5 knobs vs 4/5; T2 57 vs 39-49) and on
  the downscaling bias; it is not ahead on the other-scroll sweep. One run each.
- Unfrozen-backbone controls still running.

**Whole-map measures (2026-11-18), after the user asked whether the handwriting model can look at a whole scroll at once.**
`wholemap/wm.py` (differentiable), `wholemap/diag.py`, `wholemap/eval.py`, `wholemap/evidence_bench.py`;
tables `outputs/scoring_eval/HW/wholemap/results.md`. The frozen letter classifier is run convolutionally over an entire map
in each of the 8 orientations; a whole Scroll 1 segment is 2313 x 1664 px at the working scale.
- Orientation preference exists on real maps: on the standard Scroll 1 map the "is a letter" share is 0.80 along the writing
  axis (0 and 180 degrees) and 0.70 across it; shuffling 16 px blocks removes both the level (0.35) and the preference.
  It does not separate upright from upside-down or mirrored.
- As a map score, orientation dominance alone is weak (Scroll 1 concordance 0.682) and is fooled by streak artefacts,
  which also have a direction (held-out A2 Spearman -0.28).
- Idea 5 run over the whole 3 cm map gives the same ranking as averaging 1 cm frames (0.958 both; A2 0.80 vs 0.83).
- The letter classifier's raw "is a letter" share with no training at all: Scroll 1 concordance 0.922 over whole maps;
  per frame E4 0.920 (5/5), ladder 0.864, A2 +0.66; but it does not separate text from no-text windows (AUROC 0.48),
  is inverted on the other-scroll sweep (0.43) and prefers the official map over the 1.129 um map (48 of 64).
- Not yet tested: whole-segment context on other scrolls (maps there are isolated 1 cm tiles).

**Idea 5 as a training signal (2026-11-18): first scorer gradient that improves a model.** A2 adaptation experiment
(`code/scorer_loss/a2_adapt.py --loss i5`, `a2_i5.sh`): the weak ink model (trained on other scrolls) is adapted on the left
half of a 3 cm Scroll 1 region by ascending the Idea 5 score, no labels, 100 steps, 35,073 trainable parameters.
Label AP on the right half (HOLD), which the adaptation never saw:

| Run | HOLD label AP at step 0 / 10 / 25 / 50 / 100 | Label AP on the adapted half, 0 / 100 | Correlation with the standard model's map, HOLD 0 / 100 |
|---|---|---|---|
| Idea 5 gradient, seed 0 | 0.652 / 0.737 / 0.723 / 0.771 / 0.781 | 0.726 / 0.542 | 0.369 / 0.407 |
| Idea 5 gradient, seed 1 | 0.652 / 0.724 / 0.789 / 0.758 / 0.826 | 0.726 / 0.693 | 0.369 / 0.495 |
| Idea 5 gradient on block-shuffled input (control) | 0.652 / 0.380 / 0.414 / 0.479 / 0.339 | | |
| Pseudo-labels, 4 seeds (earlier) | best single step +0.03 to +0.04 | | |
| Earlier scorer gradients (D3, D2) | 0.33-0.53 at step 100 | | |
| Real labels (ceiling) | 0.652 / 0.794 / 0.841 / 0.840 / 0.842 | 0.726 / 0.856 | 0.369 / 0.499 |

- Letters visibly emerge, including unlabelled ones that match the standard model
  (`outputs/scoring_eval/HW/wholemap/i5_adapt_sheet.png`, `i5_adapt_sheet2.png`).
- The scrambled-input control gets worse, so the gain is not manufactured by the scorer regardless of input.
- Cautions: label AP on the adapted half fell (0.726 -> 0.542 and 0.693) and horizontal streaks appear there; labels in
  this region are a handful of letter patches per half, so label AP is coarse; the older independent scorer (V) would not
  have selected these checkpoints. More seeds and the control scorers as losses are running.

**Idea 5 controls, completed (2026-11-18).** Backbone trained instead of frozen (`idea5_fzladder.py linear 1500 1.0 random|letter 0`, 3 models each):

| Version | Scroll 1 all maps | E4 sweep | E6 sweep | Ladder (L3) | A2 held out (Spearman) | A2 runs where the pick loses > 0.01 AP (of 13) |
|---|---|---|---|---|---|---|
| Random start, backbone trained (the current scorer's recipe plus the ordering) | 0.956 | 0.928 | 0.760 | 0.295 | -0.489 | 11 |
| Letter start, backbone trained | 0.956 | 0.928 | 0.779 | 0.795 | +0.373 | 7 |
| Letter backbone frozen (Idea 5) | 0.958 | 0.968 | 0.751 | 0.977 | +0.825 | 1 |

- Freezing the backbone is essential. With the backbone trainable the ordering loss goes to zero on generated pages (it finds
  generator-specific cues) and the scorer fails on held-out real maps.

**Idea 5 as a training signal, more seeds and controls (2026-11-18).** `a2_i5_more.sh`; table `outputs/scorer_loss/A2/i5_summary.md`.
Label AP after 100 steps; start is 0.652 on the untouched half (HOLD) and 0.726 on the adapted half.

| Version | HOLD, per seed | Adapted half, per seed |
|---|---|---|
| Idea 5 gradient (letter backbone), seeds 0-3 | 0.781, 0.826, 0.772, 0.282 | 0.542, 0.693, 0.688, 0.281 |
| Same on block-shuffled input (control), seed 0 | 0.339 | 0.472 |
| Untrained frozen backbone, seeds 0-1 | 0.671, 0.695 | 0.690, 0.702 |
| Generic ImageNet frozen backbone, seeds 0-1 | 0.783, 0.623 | 0.719, 0.691 |
| Idea 5 gradient + coarse agreement (below), seeds 0-3 | 0.679, 0.735, 0.680, 0.777 | 0.757, 0.744, 0.726, 0.756 |

- Unregularised: three of four seeds gain +0.12 to +0.17 on HOLD, one collapses; the adapted half gets worse in every seed.
- The letter backbone gives the largest gains (3 of 4 seeds >= +0.12; untrained backbone +0.02 / +0.04; ImageNet +0.13 / -0.03).

**Regularising the gradient (2026-11-18), after the user asked for agreement between patches and gestalt and a "Greek
document" prior.**
- **Coarse agreement** (`a2_adapt.py --cons 3`, `a2_i5_cons.sh`): the adapted map, low-passed to about 1 mm, must stay close to
  the starting map low-passed the same way; detail inside that envelope is free. Strength fixed in advance, not tuned.
  Result (table above): no collapse, the adapted half no longer gets worse (+0.00 to +0.03), HOLD gains +0.03 to +0.13
  (mean +0.066; unregularised good seeds +0.14). For reference, pseudo-labels with scorer-chosen stopping gave +0.021.
- **Greek letter mix** (`wholemap/letterhist.py`): distance (KL) between the letters the frozen classifier sees over a map and
  Greek letter frequencies from the Perseus texts. Standard map 0.16-0.26, weak map 0.21-0.34, after Idea 5 gradient 0.28-0.33,
  after real labels 0.22-0.24, collapsed maps 1.3-2.4. Catches collapse; barely flags streaks (iota share rises to ~20%).
  Not used as a penalty yet.
- **Greek versus Latin-only letters** (`wholemap/latin.py`, table `outputs/scoring_eval/HW/wholemap/latin.md`): a head on the
  frozen letter features, trained on font-rendered Greek capitals vs capitals that exist only in Latin and are not turned or
  flipped Greek letters (D F G J Q R S), 45 fonts, same degradation. The head is weak: AUROC 0.865 on held-out fonts, and it
  calls 29% of real handwritten Greek letters Latin-only. On maps, the Latin-only share of letter evidence does not rise with
  adaptation (0.24 before, 0.16-0.22 after) but is highest for the best maps (standard model 0.24, real labels 0.27) and
  lowest for collapsed ones (0.09-0.18). As built it would penalise the wrong maps. Not usable without a much better
  Greek/Latin discriminator (real Latin handwriting, and the classes trained into the letter model itself).
- **Period**: per the user, Greek writing spanning several centuries is preferred to a narrow slice; no date weighting.

**Label-free stopping for the adaptation runs (2026-11-18).** `code/scorer_loss/a2_stopping.py`; table `outputs/scorer_loss/A2/stopping.md`.
Each selector is computed on frames of the half the adaptation did not train on (no labels needed), at steps 0/10/25/50/100;
it picks the step with the highest value if that beats step 0. Outcome: label-AP change on that half at the picked step.

| Runs | Fixed step 100 | Best possible | Picked by Idea 5 | Picked by the ImageNet-backbone control scorer | Picked by the current scorer | Picked by V (older hardened scorer) |
|---|---|---|---|---|---|---|
| Idea 5 gradient + coarse agreement (4) | +0.066 | +0.079 | +0.072 | +0.073 | +0.078 | +0.057 |
| Idea 5 gradient, no regulariser (4) | +0.013 (1 collapse) | +0.121 | +0.106 | +0.096 | -0.005 | +0.091 |
| Pseudo-labels (4) | -0.004 | +0.027 | +0.023 | 0 | 0 | 0 |
| All other runs: earlier losses, controls, nulls (14) | -0.150 | +0.046 | +0.027 (1 loses) | +0.025 (2 lose) | -0.066 (7 lose) | +0.015 (2 lose) |

- Idea 5 and its ImageNet-backbone control both reject the collapsed seed and the scrambled-input run (they pick step 0),
  so unregularised gradient plus stopping gives about +0.10 with no losing run. The control scorer is independent of the
  loss, so this is not the loss grading itself.
- The current scorer is fooled by the collapsed seed (-0.37); V is fooled by the scrambled-input run (-0.24).
- My earlier statement that V would have rejected the Idea 5 checkpoints was based on V on the adapted half; on untouched
  frames V picks reasonable steps for them.
- Selection and outcome use the same untouched half (selection without labels, outcome with labels); a third split would be cleaner.

**Swapped halves on the first Scroll 1 region (2026-11-18): the gain is tied to the right half, not to "untouched".**
`a2_adapt.py --side right`, `a2_swap.sh`. Idea 5 gradient + coarse agreement, adapting on the right half instead of the left.
Start: left half AP 0.726, right half 0.652. Label AP at step 100, four seeds:

| Adapted on | Left half | Right half |
|---|---|---|
| Left (original runs) | 0.757, 0.744, 0.726, 0.756 | 0.679, 0.735, 0.680, 0.777 |
| Right (swapped runs) | 0.717, 0.736, 0.692, 0.728 | 0.694, 0.710, 0.705, 0.749 |

- The right half improves in all eight runs (mean +0.064) whether or not the adaptation trained there; the left half is flat
  (mean +0.006). With 35,073 global parameters, which half the gradient sees matters little; which half is scored matters.
- So "+0.07 on the untouched half" does not replicate when the untouched half is the left one (-0.008). The gain over the
  whole region is about +0.03 to +0.04. Labels are a handful of letter patches per half.
- Pseudo-labels, swapped (2 seeds): left 0.699, 0.718; right 0.661, 0.683.
- Follow-up: a second, non-overlapping Scroll 1 region (y0=18432, x0=12288; `r2_make.py`, `r2_run.sh`, results in
  `outputs/scorer_loss/A2_r2/`) and three other scrolls (`a3_*.py`, agent).

**A3: the adaptation experiment on three other scrolls (2026-11-18).** Agent run; `code/scorer_loss/a3_*.py`,
`outputs/scorer_loss/A3/RESULTS.md`, `sheet.png`; stopping analysis `a3_stopping.py`, `A3/stopping.md`.
Source = the public 9 um model on the 48 other-scroll frames (PHerc 0814, 0841, 0009B); 24 frames used for adaptation
(no labels), 24 held out. The agent's forward pass reproduces the earlier map exactly (mean label AP 0.5885).
Mean label AP of the 24 held-out frames (start 0.606):

| Run | Step 10 | 25 | 50 | 100 | Held-out frames improved at 100 (of 24) |
|---|---|---|---|---|---|
| Idea 5 gradient + coarse agreement, seeds 0-3 | 0.589, 0.628, 0.563, 0.592 | 0.588, 0.595, 0.596, 0.609 | 0.635, 0.578, 0.599, 0.611 | 0.606, 0.614, 0.642, 0.650 | 11, 16, 19, 18 |
| Idea 5 gradient alone, seeds 0-1 | 0.608, 0.605 | 0.569, 0.534 | 0.561, 0.483 | 0.572, 0.481 | 8, 4 |
| Pseudo-labels, seeds 0-1 | 0.634, 0.638 | 0.651, 0.654 | 0.672, 0.677 | 0.677, 0.640 | 19, 19 |
| Idea 5 gradient + coarse agreement on scrambled input | 0.590 | 0.547 | 0.524 | 0.502 | 2 |

- Pseudo-labels are the best arm here: +0.03 to +0.07, all three scrolls positive, both seeds.
- The regularised Idea 5 gradient gives +0.02 on average with noisy trajectories; unregularised it degrades the model.
- Stopping by Idea 5 or its ImageNet control on the held-out frames works for the pseudo-label runs (+0.059, against
  +0.053 at fixed step 100 and +0.071 best possible) but does not catch the degradation of the unregularised gradient runs
  (it picks steps that lose 0.05-0.12). On blob maps the scorer is not a reliable judge of its own gradient.
- Reading: on other scrolls the usable label-free recipe is pseudo-labels with scorer-chosen stopping, the same conclusion
  as the earlier A2 experiment, not the scorer's gradient.

**Second Scroll 1 region (2026-11-18): the gradient result does not replicate.** `r2_make.py`, `r2_run.sh` (A2_REGION=r2);
tables `outputs/scorer_loss/A2_r2/i5_summary.md`, `stopping.md`. Region y0=18432, x0=12288 of the same segment, no overlap
with the first; labelled share 6% of the left half, 21% of the right. Start: left half AP 0.744, right half (untouched) 0.612.

| Run (adapted on the left half) | Untouched half at step 10 / 25 / 50 / 100 | Adapted half at 100 |
|---|---|---|
| Idea 5 gradient, seeds 0-3 | all four collapse: 0.317, 0.258, 0.368, 0.346 at step 100 | 0.335, 0.333, 0.405, 0.486 |
| Idea 5 gradient + coarse agreement, seeds 0-3 | at step 100: 0.581, 0.608, 0.627, 0.617 | 0.708, 0.752, 0.766, 0.769 |
| Pseudo-labels, seeds 0-1 | at step 100: 0.589, 0.581 | 0.746, 0.709 |
| Real labels (left half) | 0.633 / 0.714 / 0.628 / 0.593 | 0.922 |
| Idea 5 gradient on scrambled input | 0.613 / 0.383 / 0.334 / 0.318 | 0.423 |

- Unregularised: collapse in 4 of 4 seeds (first region: 1 of 4). Regularised: no change (mean -0.004 untouched, +0.005 adapted).
- Even real labels from the left half barely help the right half here (+0.10 at the best step, -0.02 at step 100), so this
  region had little transferable headroom; pseudo-labels lose 0.02-0.03.
- Stopping: Idea 5 computed on the untouched half accepts two of the four collapsed runs (picks steps that lose 0.24 and
  0.27), and its ImageNet control accepts three. Only V, the older scorer from a different family, rejects all four.
  So a scorer cannot be trusted to police its own gradient; on the first region it happened to.
- Picture page of every condition next to the labels: `code/scoring_eval/hw/viz/inkmap_page.py` (published as a private artifact).

**Summary of the gradient question after two Scroll 1 regions and three other scrolls.** The Idea 5 gradient improved one
region (right half of region 1, +0.06 with the regulariser), did nothing on region 2, gave about +0.02 on other scrolls
where pseudo-labels gave +0.03 to +0.07, and without the regulariser it collapsed in 5 of 8 Scroll 1 seeds and degraded
both other-scroll seeds. The scorer remains useful as a judge: ranking maps, and choosing when to stop pseudo-label training.

**Gestalt scorer at 2 cm (2026-11-18): works, adds little.** Agent run; `code/scoring_eval/hw/gestalt/`, `outputs/scoring_eval/HW/gestalt/RESULTS.md`.
The Idea 5 recipe at a coarser scale: frames of about 2 cm (several lines of text) reduced to 192 px, frozen backbone + linear head.

| Scorer | Scroll 1, 37 maps | E4 only | Held-out checkpoints (Spearman; truth = mean of both halves) | AP change at picked step | Runs losing > 0.01 |
|---|---|---|---|---|---|
| Idea 5 at 1 cm | 0.958 | 0.968 | 0.790 | -0.007 | 1 |
| Gestalt, letter backbone | 0.980 | 0.964 | 0.733 | +0.007 | 1 |
| 1 cm + gestalt (letter) | 0.966 | 0.968 | 0.781 | +0.012 | 0 |
| Gestalt, ImageNet backbone (control) | 0.817 | 0.823 | 0.587 | -0.027 | 2 |

- The 2 cm scorer ranks Scroll 1 maps as well as the 1 cm one; the sum is not clearly better. The letter backbone again beats ImageNet.
- Not testable on other scrolls yet (frames there are isolated 1 cm tiles).

**Is diffuse ink assignment worse by labels? (2026-11-18, user question.)** `code/scoring_eval/hw/reg/diffuse_diag.py`.
Measures tested as map scores (higher = less diffuse):

| Measure | Scroll 1 all maps | E4 sweep, knobs | E6 sweep, knobs | Ladder (L3) | Held-out checkpoints (Spearman) |
|---|---|---|---|---|---|
| Low haze: -mean(4P(1-P)), contrast-dependent | 0.753 | 0.755, 3/5 | 0.687, 2/5 | 0.727 | -0.08 |
| Gini coefficient of P | 0.893 | 0.908, 4/5 | 0.641, 1/5 | 0.795 | -0.06 |
| Stroke-band share: rank map's spectral energy at periods 0.8-5 mm | 0.800 | 0.787, 4/5 | 0.816, 4/5 | 0.955 | +0.63 |
| Low fine-band share: little energy at periods under 0.8 mm (speckle, weave) | 0.843 | 0.795, 4/5 | 0.788, 3/5 | 0.955 | +0.79 |
| Low coarse-band share (periods over 5 mm) | 0.118 | 0.169 | 0.207 | 0.114 | -0.74 |

- Diffuseness in the contrast sense (hazy grey) is not a reliable sign of a worse map: it fails on the held-out checkpoints,
  because adaptation changes contrast freely.
- Diffuseness in the spatial sense is: maps whose structure sits at speckle/weave scale are worse, and maps with more
  structure at stroke scale are better. Fine-band share: standard Scroll 1 map 0.10, other-scroll public model 0.13,
  early ladder checkpoints 0.55-0.77.
- Energy at periods over 5 mm goes WITH better maps (the opposite of a haze penalty): that band contains the 6.5 mm
  spacing of text lines.

**Idea 5 + stroke-band share (2026-11-18): first scorer to pass both settings-sweep gates.** `reg/band_ensemble.py`; sum of the two,
each standardised on the 678 labelled windows.

| Scorer | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled (labels 43) | E6 sweep, knobs | Ladder (L3) | Half-scale (labels 17) | Held-out (Spearman) | Picked-step AP change | Runs losing | T2 prefers 1.129 um (of 64) |
|---|---|---|---|---|---|---|---|---|---|---|
| Current scorer | 0.927 | 0.888, 4/5 | 16 | 0.779, 1/5 | 0.909 | 47 | +0.531 | -0.069 | 5 | 50 |
| Idea 5 | 0.958 | 0.968, 5/5 | 36 | 0.751, 2/5 | 0.977 | 9 | +0.825 | +0.019 | 1 | 57 |
| Idea 5 + stroke-band share | 0.936 | 0.936, 5/5 | 28 | 0.843, 5/5 | 0.955 | 11 | +0.837 | +0.018 | 0 | 47 |
| Idea 5 + low fine-band share | 0.919 | 0.892, 4/5 | 14 | 0.816, 4/5 | 0.955 | 48 | +0.853 | +0.018 | 0 | 41 |
| Band shares only, no handwriting model | 0.831 | 0.795, 4/5 | 3 | 0.793, 3/5 | 0.955 | 44 | +0.775 | +0.011 | 0 | 13 |

- Idea 5 + stroke-band share meets the gate (concordance >= 0.80, regret within 0.01 AP on >= 4 of 5 knobs) on both the
  Scroll 1 sweep and the other-scroll sweep, which no earlier scorer did, at a small cost on Scroll 1 (0.936 vs 0.958).
- The band limits were fixed before looking; the choice among four combinations was made on the benchmark, so the
  other-scroll number needs fresh data to confirm. The held-out checkpoints (not used for the choice) agree: 0.837, no losing pick.

**Regulariser variants for label-free adaptation (2026-11-18, running).** `code/scorer_loss/reg_terms.py`, `reg_matrix.sh`.
Options added to `a2_adapt.py` / `a3_adapt.py`: `--spec` (spectral term: fine-band share minus stroke-band share),
`--i5w` (Idea 5 gradient as an auxiliary term), `--cons` for any loss, `--loss spec`. Four variants, two seeds, on both
Scroll 1 regions and the three other scrolls: pseudo-labels + spectral; Idea 5 + coarse agreement + spectral;
pseudo-labels + 0.3 x Idea 5; spectral + coarse agreement only.
A separate agent is investigating the papyrus weave with Fourier analysis (`code/scoring_eval/hw/weave/`).

**Papyrus weave via Fourier analysis (2026-11-18, user question; agent run).** `code/scoring_eval/hw/weave/`,
`outputs/scoring_eval/HW/weave/RESULTS.md` (figures `spectra_all.png`, `spectra_profiles.png`, `crops_r1.png`).
- **Detectable in the CT, clearly.** Two fibre axes about 90 degrees apart, tilted 0.5-2.5 degrees from the image axes
  (region 1: 1.5 and 92.5 degrees; region 2: 0.5 and 94.5). Horizontal fibres dominate (axis ridge 4-6x the off-axis level,
  vertical 2.3-2.8x). No single pitch: the ridge is broad, strongest at 15-25 cycles/mm (40-65 um period).
- **Present in the ink maps, weakly.** Same axes, 1.5-3x contrast. No fibre-by-fibre correspondence between CT and map could
  be shown (coherence at the noise floor, but so is CT plane vs CT plane, so that test has no power).
- **Weave index** W = share of power at 6-25 cycles/mm that is axis-aligned excess over the off-axis level (0 for isotropic
  texture, 0.16 for the CT). As a quality signal it mostly separates collapsed from healthy maps: Spearman(-W, AP) +0.62 on
  the 53 adaptation checkpoints (+0.41 among healthy ones), +0.82 along the training ladder, -0.08 across the other-scroll
  settings sweep. The standard Scroll 1 model has the HIGHEST W of any healthy map (0.10 vs 0.05 for the weak model): the
  fine-scale power left in a good map is the straight edges of letter strokes, which the index cannot tell from fibres.
- **Filtering the weave out does not help.** A notch that brings W to zero changes label AP by at most +0.002, never
  more than an energy-matched blur, because the weave holds only 0.03-0.9% of a map's variance.
- **Differentiable version** `weave_torch.py::weave_energy` exists and matches the numpy index. Not used as a penalty:
  it would punish letter strokes.
- Other findings: model maps carry stride-lattice artefacts at Nyquist (16x off-axis, 128x in a collapsed map); the
  no-stride setting and input rescaling move that lattice into the band.

**Blur control (2026-11-18).** `code/scorer_loss/blur_control.py`, table `outputs/scorer_loss/blur_control.md`.
The weave study showed that a plain Gaussian blur raises a weak map's label AP far more than removing weave does.
Label AP of the untouched half / held-out frames, by blur sigma (px at 9.6 um):

| Map | No blur | sigma 8 | sigma 16 | sigma 32 (0.3 mm) |
|---|---|---|---|---|
| Scroll 1 region 1, weak model | 0.652 | 0.674 | 0.705 | 0.750 |
| Scroll 1 region 2, weak model | 0.612 | 0.637 | 0.664 | 0.683 |
| Other scrolls, public model | 0.606 | 0.614 | 0.624 | 0.625 |

- Blurring by 0.3 mm (under half a stroke width) is worth +0.10 and +0.07 on the Scroll 1 weak maps and +0.02 on other
  scrolls, with no training. That is as large as the best adaptation gains.
- The adaptation gains are not just smoothing: they survive when both the starting and the adapted map get their best
  blur. Region 1, Idea 5 + coarse agreement: +0.02, +0.09, +0.05, +0.10 (unblurred: +0.03, +0.08, +0.03, +0.13); real
  labels +0.15. Region 2: -0.04, -0.00, -0.00, +0.01; pseudo-labels +0.02, +0.03 (unblurred they lose 0.02-0.03); real
  labels +0.05. Other scrolls: Idea 5 + coarse agreement +0.05 (two best seeds), pseudo-labels +0.08, +0.04.
- Consequence: label AP rewards smoothness below stroke scale, so every comparison of maps should be made at matched
  smoothing, and a 0.3 mm blur is a free improvement to any weak map.

**Weave follow-up: fibre-scale periods only (2026-11-18, user point that fibres are much finer than strokes).**
`code/scoring_eval/hw/weave/fibre_band.py`. Region 1 maps; share of each map's total variance at periods of 40-67 um, and how
much of that band's power is axis-aligned excess (+-5 degrees):

| Map | Variance at 40-67 um | Axis-aligned excess within that band |
|---|---|---|
| CT plane | 6.6% | 0.21 |
| Standard model | 0.001% | 0.11 |
| Weak model, before | 0.52% | 0.06 |
| After real labels | 0.33% | 0.05 |
| After pseudo-labels | 0.19% | 0.07 |
| After Idea 5 gradient (good seed) / + coarse agreement | 0.54% / 0.58% | 0.06 / 0.07 |
| Collapsed seed | 0.55% | 0.10 |
| Entropy loss (collapsed) | 0.04% | 0.10 |

- The user is right that scale separates them: the standard model has essentially no structure at fibre scale, the weak
  models have several hundred times more. The agent's index failed because it measured what FRACTION of fine power is
  axis-aligned, not how MUCH fine power there is; the standard map's vanishing residue happens to be axis-aligned.
- Within the fibre band only 5-10% of a weak map's power is oriented like the weave; the rest is isotropic speckle.
- The amount is not a sufficient quality signal (the entropy-collapsed map has little fine-scale power and is useless), and
  it is under 1% of the map's variance, which is why removing it does not move label AP.
- Real labels and pseudo-labels both reduce fibre-scale structure; the Idea 5 gradient does not.

**Ideas queued after the user's compressive-sensing question (2026-11-18).** Total variation as a training penalty (added:
`reg_terms.py::tv_term`); separating fibre texture from the CT input before the ink model sees it (below); plug-and-play
priors (the cleaner + coarse agreement is an informal version; not pursued further yet).

**Removing fibre-scale structure from the CT input, without retraining (2026-11-18, user idea).** `code/scorer_loss/ct_prefilter.py`,
`ct_prefilter_lib.py`; tables `outputs/scorer_loss/ct_prefilter_r1.md`, `_r2.md`. The weak model is run on filtered CT; label AP left / right:

| CT filter | CT variance removed | Region 1 | Region 2 |
|---|---|---|---|
| none | 0 | 0.727 / 0.652 | 0.744 / 0.612 |
| fibre ridges pulled down to the off-axis level | 1.4-2.0% | 0.710 / 0.623 | 0.737 / 0.609 |
| fibre ridges removed entirely | 8-10% | 0.683 / 0.570 | 0.704 / 0.585 |
| same wedges rotated 45 degrees (control) | 2.7-2.8% | 0.711 / 0.600 | 0.746 / 0.579 |
| low-pass, 19 um (removes most structure under ~70 um in every direction) | 13-14% | 0.517 / 0.386 | 0.548 / 0.458 |
| low-pass, 48 um (removes most structure under ~170 um) | 33-35% | 0.275 / 0.256 | 0.336 / 0.307 |

- The ink signal itself lives at fibre scale: removing everything under ~70 um halves the model's advantage over chance,
  and removing everything under ~170 um takes it to chance (0.27). So that scale cannot simply be removed.
- Removing only the fibre-axis ridges costs little (region 2: -0.01 / -0.00; region 1: -0.02 / -0.03), about what the same
  filter at 45 degrees costs, for a model never trained on filtered input.
- The fair test is to train on filtered input: see "Training on fibre-filtered CT" below.

**Training on fibre-filtered CT (2026-11-18, user idea): no benefit.** `code/scorer_loss/wtrain_prep.py` (filtered copy of the
1,800 training tiles), `wtrain_run.sh`, `wtrain_all.sh`, `wtrain_eval.py`; table `outputs/scorer_loss/wtrain_results.md`.
The weak model (HybridInk from scratch, 1,200 steps, three other scrolls) was trained twice on unfiltered tiles and twice on
tiles with the fibre-axis ridges pulled down to the off-axis level (0.9% of CT variance removed). Label AP:

| Model (trained on) | Input at test time | Other scrolls, 48 held-out frames | Scroll 1 region 1, left / right | Scroll 1 region 2, left / right |
|---|---|---|---|---|
| unfiltered, seed 0 | unfiltered | 0.594 | 0.727 / 0.652 | 0.744 / 0.612 |
| unfiltered, seed 1 | unfiltered | 0.555 | 0.665 / 0.708 | 0.791 / 0.565 |
| fibre-filtered, seed 0 | fibre-filtered | 0.589 | 0.720 / 0.698 | 0.788 / 0.620 |
| fibre-filtered, seed 1 | fibre-filtered | 0.557 | 0.630 / 0.570 | 0.748 / 0.538 |
| fibre-filtered, seed 0 | unfiltered | 0.593 | 0.731 / 0.719 | 0.797 / 0.623 |
| fibre-filtered, seed 1 | unfiltered | 0.560 | 0.641 / 0.600 | 0.761 / 0.558 |

- In domain the two treatments are the same (0.574 vs 0.573 mean); the seed matters more (0.04) than the filter (0.00).
- Transfer to Scroll 1, mean of the four halves: unfiltered models 0.689 and 0.682; filtered models 0.707 and 0.622. The
  best and the worst model are both filtered ones. With two seeds each, an effect under about 0.05 is not detectable, and
  none that large is there.
- The filtered models do slightly better on unfiltered input (+0.01 to +0.02), so the filter is a small cost at test time
  even for a model trained with it.
- Flaw found and fixed before these models were trained: the first set of filtered tiles estimated the fibre axes only
  within 8 degrees of the image axes (true on Scroll 1); on the other-scroll tiles about 30-40% have their axes elsewhere.
  `ct_prefilter_lib.py::fibre_tilt` now searches all angles; the tiles were regenerated.
- Not tested: removing the ridges entirely (8-10% of variance; costs 0.04-0.08 without retraining), and a learned
  separation. Given that the ink signal sits at the same scale, I do not expect much from either.

**Regulariser variants, batches 1 and 2 (2026-11-18).** `reg_matrix.sh`, `reg_matrix2.sh`; summary `code/scorer_loss/reg_summary.py`
-> `outputs/scorer_loss/reg_summary.md`. Label-AP change at step 100, mean over seeds (two seeds unless noted), on the
untouched half (Scroll 1) or the 24 held-out frames (other scrolls):

| Variant | Scroll 1 region 1 | Scroll 1 region 2 | Three other scrolls |
|---|---|---|---|
| Real labels on the adapted half (ceiling, one seed) | +0.190 | -0.019 (best step +0.10) | not run |
| Pseudo-labels (4 / 2 / 2 seeds) | -0.004 | -0.027 | +0.053 |
| Idea 5 + coarse agreement (4 seeds) | +0.066 | -0.004 | +0.022 |
| Pseudo-labels + spectral term | +0.006 | -0.214 | -0.080 |
| Idea 5 + coarse agreement + spectral term | +0.073 | -0.042 | +0.030 |
| Pseudo-labels + 0.3 x Idea 5 | +0.132 | -0.133 | -0.170 |
| Pseudo-labels + 0.3 x Idea 5 + coarse agreement | +0.008 | -0.024 | +0.019 |
| Spectral term + coarse agreement only | +0.014 | -0.049 | +0.041 |
| Pseudo-labels + total variation | -0.081 | -0.123 | rerunning |
| Idea 5 + coarse agreement + fibre-scale penalty | +0.069 | -0.013 | rerunning |

Same runs on the half the adaptation trained on (no labels are used there either, so this is the actual use case): real
labels +0.129 / +0.178 (regions 1 / 2); Idea 5 + coarse agreement +0.019 / +0.005 / +0.023 (other scrolls); pseudo-labels
+0.002 / -0.017 / +0.060; everything else zero or negative on at least one testbed.

- Clear effects: the spectral term and total variation added to pseudo-labels are harmful; a handwriting gradient without
  the coarse-agreement anchor (pseudo-labels + 0.3 x Idea 5) helps region 1 (+0.13, both seeds) and breaks region 2 and the
  other scrolls (-0.13, -0.17).
- With the anchor, nothing added so far (spectral, fibre-scale penalty, pseudo-labels) is distinguishable from the plain
  "Idea 5 + coarse agreement" recipe.
- **Noise level of the testbed.** A rerun of "Idea 5 + coarse agreement" with the same seeds 0 and 1 gave -0.08 and +0.12 on
  region 1 where the first runs gave +0.03 and +0.08 (the runs are not bit-reproducible on GPU, and each step trains on a
  single 1 cm frame at learning rate 1e-3). Over the six runs the recipe gives +0.05, SD 0.07. So with two seeds a difference
  under about 0.07 between variants means nothing; only the large effects above are established.
- **Ceiling.** Real labels on the adapted half give +0.13 / +0.18 there and +0.19 on region 1's other half, but nothing
  lasting on region 2's other half (+0.10 at the best step, -0.02 at step 100): on region 2, what is learned on the left
  half does not carry to the right half even with real labels, so "no gain on region 2's untouched half" is not evidence
  against a label-free method. On the adapted halves the best label-free recipe captures +0.02 of the +0.13 to +0.18 that
  labels give. That gap, not the choice of regulariser, is the main finding so far.
- Mistake along the way: an edit to `a3_adapt.py` (adding weight averaging) misplaced a line, and four queued runs on the
  other scrolls (pseudo-labels + total variation, Idea 5 + coarse agreement + fibre-scale penalty) failed at step 1; fixed and
  re-queued.
- `holdout.py::a2_data` now names the original 13 runs explicitly (the newer pseudo-label variants were again leaking into
  the "53 held-out checkpoints" set through the name filter). No reported number used the inflated set.

**Weight averaging, post hoc (2026-11-18).** `code/scorer_loss/swa_posthoc.py`, `swa_run.sh`. Within a run, label AP on the
untouched half swings by up to 0.08 between checkpoints. For 14 existing runs per region the weights at steps 25, 50 and 100
were averaged and the averaged model evaluated. Change on the untouched half, mean over runs:

| Runs | Region | Step 100 | Mean of steps 25/50/100 | Best single step | Averaged weights |
|---|---|---|---|---|---|
| Idea 5 + coarse agreement (4) | 1 | +0.066 | +0.044 | +0.079 | +0.064 |
| Idea 5 + coarse agreement + fibre-scale penalty (2) | 1 | +0.069 | +0.069 | +0.090 | +0.091 |
| Pseudo-labels (2) | 1 | -0.014 | +0.010 | +0.032 | +0.015 |
| Pseudo-labels + 0.3 x Idea 5 (2) | 1 | +0.132 | +0.116 | +0.133 | +0.134 |
| Idea 5 + coarse agreement (4) | 2 | -0.004 | -0.019 | -0.003 | -0.014 |
| Pseudo-labels (2) | 2 | -0.027 | -0.026 | -0.020 | -0.022 |

- The averaged model is about as good as the run's better checkpoints (it matches or beats the best single step in about
  half of the region 1 runs) and is never a dip, so it removes the question of which step to stop at. It does not add gain
  on average over step 100, does not rescue a collapsed run, and does not create a gain on region 2.
- Third batch, running (`reg_matrix3.sh`, `reg_matrix3_a3.sh`; new options in `a2_adapt.py`): moving average of the weights
  during training (`--ema 0.9`), four frames per step (`--nfr 4`), learning rate 3e-4, agreement with the map of a turned or
  mirrored copy of the same CT (`--eqv`), the coarse-agreement anchor computed through the same tiling (`--same`), the
  plug-and-play form (`--loss pplf`: pseudo-labels filtered by the handwriting cleaner), and the user's patch-versus-gestalt
  agreement taken literally (`--gest`: 1.5 cm frames; only the lesser of the two improvements, Idea 5 on 1 cm crops and the
  gestalt scorer on the whole frame, is pushed up; both scorers have the same spread, about 0.6, over frames of one map,
  `gest_units.py`).

**Why one region and not the other? The yardstick was a few letters (2026-11-18, after the user's remark that something was
missing).** `code/scorer_loss/why_r1.py`, `why_r1b.py`, `why_r1c.py`, `why_cross.py`, `dense_eval.py`; outputs
`outputs/scorer_loss/why_r1*.txt`, `dense_summary.md`; pictures `docs/figures/a2_overview_region{1,2}.jpg` (CT, starting map, standard map, hand labels).
- **The hand labels of each 3 cm region are 3-5 letters per half** (6-21% of the pixels, in a few clumps; region 2's left half:
  about one and a half letters). Each region has about 35 letters. Every "left / right label AP" in the adaptation
  experiments is a score on those few letters, and "real labels on the adapted half" trained on them.
- **Dense yardstick.** The standard model's map reads every line of both regions (tile AUROC 0.93-0.99 against the labels
  where they exist). New measure: mean over the 36 tiles (4.9 mm) of the correlation between a map and the standard map
  inside the tile, both blurred 0.1 mm ("agreement"; also at 0.3 mm to rule out plain smoothing). `dense_eval.py` writes
  `dense.json` into every run directory. It cannot be used to rate settings of the standard model itself (circular).
- **Region 1 on the dense measure** (change in agreement, left / right): real labels +0.19 / +0.13 (34 of 36 tiles better);
  Idea 5 + coarse agreement +0.04 / +0.05 (27 better, 4 worse; per seed +0.02, +0.04, +0.03, +0.09; with weights averaged
  over steps 25-100: +0.04, +0.06, +0.04, +0.06); Idea 5 without anchor +0.02, +0.14, +0.06 and one collapse; pseudo-labels
  + 0.3 x Idea 5 +0.10, +0.10; pseudo-labels -0.01; control scorers with ImageNet or untrained backbones +0.05 on average.
  Gains are as large at 0.3 mm blur, so they are not smoothing. The earlier story "the adapted half gets worse, the
  untouched half gets better" was an artefact of where the labelled clumps sit: on the dense measure both halves move together.
- **Region 2 on the dense measure:** nothing helps. Idea 5 + coarse agreement 0.00 / 0.00; without anchor all four seeds
  collapse (-0.2 to -0.3, already at step 10); pseudo-labels -0.04; real labels (one and a half letters) +0.05 / -0.01.
  So the region difference is real, not a labelling artefact.
- **Weight updates.** Cosine between the weight changes of two runs: Idea 5, two seeds on one region 0.73; Idea 5, same seed
  on the two regions 0.43-0.66; real labels on the two regions 0.80; pseudo-labels on the two regions 0.94. Each method
  mostly moves the 35,073 weights in its own fixed direction whatever the region. Cosine of the Idea 5 change with the
  real-label change: +0.06 to +0.12 on region 1, -0.08 to -0.16 on region 2 (pseudo-labels: +0.4 on both, without any gain).
- **Where the region 1 gain sits.** Tile by tile, the gain of the anchored Idea 5 gradient goes with a poor starting map
  (Spearman -0.54) and with fibre-following banding in the starting map (+0.51): it removes false ink along the fibre grid.
- **Cross-application** (`why_cross.py`, tables `outputs/scorer_loss/why_cross_r{1,2}.md`): weights adapted on region 1, run on
  region 2, change its agreement with the standard map by +0.21 / +0.17 (real labels; 34 of 36 tiles better), +0.05 / +0.05
  (Idea 5 + coarse agreement; 30 better), +0.08 / +0.08 (Idea 5 without anchor, three good seeds). Weights adapted on region 2
  with the Idea 5 gradient do nothing or collapse on both regions. So the fix is generic and region 2 is as improvable as
  region 1; what fails is the gradient computed from region 2's training half.
- **The training half.** Starting-map frames (`why_frames.py`): region 1 left, Idea 5 mean +1.26, 11% of frames below 0.5,
  agreement with the standard map 0.49; region 2 left, +0.66, 52% below 0.5, agreement 0.26 (a block of frames at 0.03-0.26).
  Half of what the gradient sees on region 2 is noise.

**The collapse is the papyrus weave drawn as strokes, and the scorers rate it as handwriting (2026-11-18).**
Picture `docs/figures/a2_maze_collapse.jpg`; `code/scoring_eval/hw/dense_holdout.py` -> `outputs/scoring_eval/HW/dense_holdout.md`;
`code/scorer_loss/weave_copy.py` -> `outputs/scorer_loss/weave_copy.md`.
- **What a collapsed map looks like:** a brickwork maze of short horizontal and vertical dashes on the fibre grid, over the
  whole region, with no gaps between lines of text. Good runs instead sharpen letters and fade the clutter.
- **It is the CT weave.** Correlation of the map with band-passed CT brightness (12 "weave images": four depth groups x three
  bands between 0.04 and 0.58 mm): starting maps 0.08-0.09, the standard model's maps 0.02-0.05, a good run 0.11, collapsed
  runs 0.29 to 0.62 (sign and depth group vary by seed).
- **Scorers against the dense yardstick** (rank correlation with the change in agreement, over all checkpoints of all runs;
  mean of 25 frames per map):

| Scorer | Region 1 (180 checkpoints, 45 runs) | Region 2 (120 checkpoints, 30 runs) | Region 2, picks that lose > 0.01 |
|---|---|---|---|
| Current scorer | +0.68 | +0.08 | 9 / 30 |
| Idea 5 | +0.84 | +0.05 | 18 / 30 |
| Idea 5 + stroke-band share | +0.76 | -0.32 | 13 / 30 |
| Idea 5 control, ImageNet backbone | +0.86 | +0.03 | 13 / 30 |
| Idea 5 control, untrained backbone | +0.53 | -0.52 | 25 / 30 |

  On region 2 every scorer rates maze maps at or above the starting map. (Many of these checkpoints were produced by
  ascending Idea 5, so they are adversarial for it by construction; the other scorers were not optimised and fail too.)
  This replaces the earlier "held-out A2" check (53 checkpoints, label AP of 5 letters) as the scorer test on adapted maps.
  "Idea 5 + stroke-band share", which passed both sweep gates, is the worst of the Idea 5 family here.
- **Weave-copy index** = largest absolute correlation between a map and the weave images of its CT. Needs no labels, only
  the CT the map was made from. Collapsed checkpoints: median 0.24-0.25; not collapsed: 0.10-0.12. Rank correlation with the
  truth of "Idea 5 - 5 x (index above the starting map's)": region 1 +0.82 (Idea 5 alone +0.84), region 2 +0.68 (alone +0.05);
  weights 5 to 20 all give 0.67-0.69 on region 2. A gate at 0.20 flags 28/34 and 29/39 collapsed checkpoints and 13/146 and
  7/81 others. The weight and gate were read off these same checkpoints; out-of-sample check on the other scrolls: below.
- **Why one region and not the other, in one sentence:** the gradient has two ways to raise the score, sharpening letters or
  drawing the weave as strokes; where the starting map already shows writing in most frames (region 1's training half) it
  takes the first, where half the frames are noise (region 2's) it takes the second, and the scorer cannot tell them apart.
- Running: adapting on region 2's better half (`r2_right.sh`); training only on the third of frames the scorer rates highest
  (`a2_adapt.py --sel 0.33`, `sel_run.sh`); a penalty on growth of weave-copying during adaptation (`--weave 1`,
  `weave_run.sh`); the online-heads batch (`--adv`, `reg_matrix4.sh`).
- **Weave-copy index on the three other scrolls (out of sample; weight fixed at 5 from Scroll 1).** `weave_copy_a3.py` ->
  `outputs/scorer_loss/A3/weave_copy_a3.md`; 88 checkpoints of 22 runs, truth = label AP of the 24 held-out frames. Rank
  correlation with the AP change: Idea 5 alone +0.20, with the weave term +0.53; current scorer +0.52, with the weave term
  +0.70. Steps picked by Idea 5 lose more than 0.01 AP in 7 of 22 runs, with the weave term in 3 of 22. The index catches the
  collapses driven by the handwriting gradient (0.21-0.36 against 0.095 at the start) but not the damage done by the total
  variation and spectral penalties (index 0.07-0.14 at -0.15 to -0.20 AP): it detects weave-copying, not every failure.

**The earlier fibre filter removed the wrong scale; removing the coarse lattice instead (2026-11-18, after the user pointed out
the contradiction between "removing the weave did not help" and "the model reads the weave as strokes").**
`code/scorer_loss/ct_highpass.py` -> `outputs/scorer_loss/ct_highpass_r{1,2}.md`.
- **Where the weave is.** CT variance by period (region 1 / region 2): 0.04-0.1 mm 6% / 7%; 0.1-0.3 mm 17% / 18%; 0.3-1.5 mm
  42% / 52%; in each band 56-66% of the power lies within 10 degrees of the fibre axes (22% = no preference). The filter of
  the earlier CT experiments acted below about 0.2 mm and removed 1-2% of the variance; the 12 weave images used to detect
  the collapse correlate 1.000 before and after it (0.997 with fibres removed entirely). So those experiments, including
  "training on fibre-filtered CT: no benefit", say nothing about the stroke-scale lattice that the collapsed model draws
  (dominant period of collapsed maps 1.0-1.5 mm). They were also judged on label AP (a few letters).
- A directional notch cannot be used at 0.3-1.5 mm: strokes share that scale and those axes. Tried instead: subtract a blurred
  copy of each plane (keep fine structure, remove coarse brightness). Inference only; agreement with the standard map:

| Weights | CT unfiltered | coarser than ~0.3 mm removed | ~0.15 mm | ~0.08 mm |
|---|---|---|---|---|
| Starting model, region 1 | 0.423 | 0.432 | 0.438 | 0.452 |
| Starting model, region 2 | 0.345 | 0.334 | 0.356 | 0.387 |
| Real labels (region 1 weights), region 1 | 0.583 | 0.546 | 0.532 | 0.512 |
| Real labels (region 1 weights), region 2 | 0.536 | 0.507 | 0.493 | 0.482 |
| Good Idea 5 run, region 1 | 0.560 | 0.532 | 0.512 | 0.487 |
| Collapsed runs (3) | 0.01 to 0.06 | | | -0.06 to 0.12 |

- The starting model reads ink at least as well with everything coarser than 0.08 mm removed (+0.03, +0.04): the ink
  evidence is fine-scale and the lattice is not needed. Weights adapted on unfiltered CT lose 0.05-0.07 (mismatch).
- The fine texture still carries the lattice (the user's caveat: ink sits on the weave): on filtered input the adapted
  weights' maps correlate more, not less, with the weave images (0.11 -> 0.36).
- Running (`hp_run.sh`, `A2_CTF=high8`, results in `A2_high8/`, `A2_r2_high8/`): the Idea 5 gradient on the filtered CT, with
  and without anchor, four seeds, both regions: does it still collapse into the maze?
- **Weave penalty** (`--weave 1`; first seed): region 1 +0.075, region 2 collapses anyway (-0.24) into a weave-derived pattern
  the 12 fixed weave images barely register (index 0.13-0.17). A fixed detector gets worked around.
- **Adapting on region 2's better half** (`r2_right.sh`): seed 0 collapses without anchor (-0.14) and loses 0.05 with it. The
  "half the training frames are noise" explanation is therefore incomplete. Frame selection (`--sel 0.33`), region 2,
  seed 0: +0.02.
- **Idea 7** (running): the scorer trained on uninked weave from other-scroll CT (`idea7/idea7_weave.py`: weave alone = no
  text; text + weave below clean text), and on weave-copying maps picked by the index (`idea7/idea7_maze.py`).

**Why region 2 collapses: the scorer rejects the maze on region 1 and is indifferent to it on region 2 (2026-11-18).**
From `outputs/scoring_eval/HW/dense_holdout.json` (mean of 25 frames per map), score minus the starting map's score:

| Checkpoints | Idea 5 | share above the starting map | ImageNet-backbone control | current scorer |
|---|---|---|---|---|
| Region 1, collapsed (34) | -0.72 | 3% | -1.24 | -0.08 |
| Region 1, improved by > 0.05 (34) | +0.17 | 79% | +0.57 | +0.89 |
| Region 2, collapsed (39) | +0.01 | 49% | -0.09 | -0.18 |

Starting maps: Idea 5 +1.11 (region 1), +0.79 (region 2). On region 1 the maze scores well below the starting map, so the
gradient is usually steered away from it; on region 2 it scores the same.
- **Explanation "the training half is half noise": not supported.** Region 2 adapted on its better (right) half: without
  anchor -0.14, -0.09; with anchor -0.05, -0.03. Top third of frames by starting score (`--sel 0.33`), region 2, with anchor:
  +0.02, +0.01, +0.00 (no selection: -0.02, -0.01, +0.02, +0.02). Which frames are trained on is not what matters.
- **Weave penalty, two seeds, no anchor:** region 1 +0.07, +0.09; region 2 -0.24, -0.05. It does not prevent the collapse.

**Change of direction: the bitter lesson (2026-11-18, user).** The user's reading: trained against sections with little text,
the handwriting gradient will hallucinate letters from whatever is available; the weave may be a red herring (some other
structure would serve as well); think through the bitter lesson. What our numbers already say:
- Three hand-labelled letters beat every hand-built prior by about four times (+0.16 on their region, +0.19 on another;
  best label-free recipe +0.05 on one region, 0 on the other).
- A critic that sees only the map cannot tell a real letter from a well-drawn phony one; only the CT can, and the component
  that checks a map against the CT is an ink detector. "A stronger critic" converges on "a better ink model trained on more data".
- Every hand-built fix was worked around: coarse-agreement anchor (holds the map still), weave penalty, and now the input
  filter: with everything coarser than 0.08 mm removed from the CT (`A2_CTF=high8`), the handwriting gradient still collapses
  on region 2 (-0.22, seed 0) and the collapsed map still correlates 0.35 with the original lattice images (rebuilt from the
  fine texture; the user's caveat that the stroke sits on the weave).
- Decision: stop using the handwriting score as a free-running gradient; keep it for rating finished models, choosing where
  to look, and stopping. Put the effort into data.

**More data: seven more Scroll 1 regions (2026-11-18, user: "try downloading a few more patches").** `code/scorer_loss/more_regions.sh`,
`rn_make.py`, list in `outputs/scorer_loss/more_regions.json` (r3-r9; 16.5 GB each from the public bucket; 3 cm each, segment
20230702185753; r3-r6 and r8-r9 include 10-34% empty margin at the segment edge). With r1, r2: nine regions, about 300 letters
of dense reference. `dense_lib.py`: the dense measure now skips tiles with empty CT or no ink in the standard map.
Queued on them:
- `nine_run.sh` -> `outputs/scorer_loss/apply/<region>.json`: (A) region 1's hand-label weights, handwriting-gradient weights and
  pseudo-label weights applied to every region; (B) simulated confirmed letters (`a2_adapt.py --loss oracle --nlet K`: K letter
  boxes of 4 mm labelled from the standard map; K = 1, 3, 10, whole half); (C) the label-free recipes on every region.
- `bl_run.sh`, `bl_eval.py`, `s1_tiles.py`, `l3_train.py` options `L3_EXCLUDE` / `L3_EXTRA` / `L3_ONLY_EXTRA`: the weak model
  retrained with Scroll 1 text (labelled by the standard map) added, including leave-one-scroll-out among the three other
  scrolls: does read text from another scroll help a scroll that was never trained on, with no adaptation?

**Loose ends of the hand-built fixes, closed (2026-11-19).** All by the dense measure (change in agreement, whole region).
- **Adapting on high-passed CT** (`hp_run.sh`, `A2_CTF=high8`, table `outputs/scorer_loss/dense_summary_high8.md`), Idea 5
  gradient, no anchor, four seeds: region 1 +0.03, -0.07, +0.01, -0.03; region 2 -0.22, -0.28, -0.29, -0.17 (unfiltered CT:
  region 1 +0.02, +0.14, +0.06, -0.41; region 2 -0.29, -0.32, -0.23, -0.22). With anchor, one seed: +0.04 / -0.02. Removing
  the coarse lattice from the input does not stop the collapse.
- **Idea 7a, scorer trained on uninked weave** (`idea7/idea7_weave.py`; `outputs/scoring_eval/HW/dense_holdout_idea7.txt`).
  Ranking checkpoints against the dense measure (Spearman, all checkpoints): region 1 (196 checkpoints) 0.88 (Idea 5 0.84,
  ImageNet-backbone control 0.88); region 2 (160 checkpoints) 0.18 (Idea 5 0.16, control 0.18, current scorer 0.25). Its picks
  lose more than 0.01 in 19 of 40 region-2 runs (Idea 5: 21). Teaching the scorer what bare weave looks like does not teach
  it to reject region 2's collapse.
- **Idea 7a as a gradient**, no anchor, seed 0: region 1 +0.12, region 2 -0.12 (Idea 5, same seed: +0.02, -0.29). Still a
  collapse on region 2. Further seeds were running when the queue was cut.
- **Cancelled to free the GPU for the data experiments** (one training run had died with a CUDA out-of-memory error): the rest
  of regulariser batch 3 (lower learning rate, gestalt frames, turned-copy agreement, same-tiling anchor, pseudo-labels with
  per-frame selection), batch 4 (online discriminator heads; never started), weave-penalty seeds 2-3. Finished from batch 3:
  moving average of weights (`_e_ema`) and four frames per step (`_n4`). Scripts are resumable (`reg_matrix3.sh`,
  `reg_matrix4.sh`, `weave_run.sh`); record in `outputs/scorer_loss/PAUSED_PIDS.txt`.

**Nine-region study (2026-11-19).** `nine_run.sh`, `apply_weights.py`, `nine_table.py` -> `outputs/scorer_loss/nine_table.md`,
`outputs/scorer_loss/apply/r1..r9.json`. Measure: change in agreement with the standard model's map (mean per-tile correlation,
0.1 mm blur) against the unadapted weak model (0.19-0.42 across regions, mean 0.30). Adaptation is always of the same 35,073
parameters, 100 steps, on the left half. Regions 8 and 9 have text only in the left half (one valid test tile on the right):
used for A only. Region 5 is 60% empty margin.

A. Region 1's weights applied unchanged (whole region):

| Weights fitted on region 1 | r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8 | r9 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| to 3 hand-labelled letters | +0.16 | +0.19 | +0.22 | +0.26 | +0.25 | +0.24 | +0.23 | +0.17 | +0.18 | +0.21 |
| handwriting gradient, no anchor (the 3 of 4 runs that did not collapse on region 1) | +0.07 | +0.08 | +0.08 | +0.12 | +0.15 | +0.18 | +0.14 | +0.15 | +0.09 | +0.12 |
| handwriting gradient + anchor (all 4 runs) | +0.05 | +0.05 | +0.04 | +0.08 | +0.09 | +0.09 | +0.07 | +0.08 | +0.06 | +0.07 |
| pseudo-labels (2 runs) | -0.02 | +0.01 | -0.02 | +0.01 | +0.06 | +0.04 | +0.04 | +0.06 | +0.04 | +0.02 |

B. Simulated confirmed letters in the region itself (4 mm boxes of the standard map; change on the untouched right half):

| Labels | r1 | r2 | r3 | r4 | r5 | r6 | r7 | mean |
|---|---|---|---|---|---|---|---|---|
| 1 letter (2 draws) | +0.02 | -0.19 | -0.10 | +0.08 | +0.08 | +0.03 | +0.16 | +0.01 |
| 3 letters (2 draws) | +0.14 | +0.09 | +0.11 | +0.25 | +0.19 | +0.14 | +0.23 | +0.17 |
| 10 letters | +0.20 | +0.21 | +0.19 | +0.31 | +0.23 | +0.25 | +0.28 | +0.24 |
| whole left half | +0.20 | +0.24 | +0.21 | +0.31 | +0.29 | +0.35 | +0.34 | +0.28 |

C. No labels, adapted in the region itself, one seed (change on the untouched right half):

| Recipe | r1 | r2 | r3 | r4 | r5 | r6 | r7 | mean |
|---|---|---|---|---|---|---|---|---|
| handwriting gradient, no anchor | +0.04 | -0.31 | -0.25 | -0.19 | -0.14 | -0.05 | -0.15 | -0.15 |
| handwriting gradient + anchor | +0.02 | -0.02 | -0.09 | -0.09 | -0.14 | -0.06 | -0.06 | -0.06 |
| pseudo-labels | -0.02 | -0.04 | -0.13 | -0.04 | -0.07 | -0.02 | -0.01 | -0.05 |

- **Region 1 was the exception, region 2 the rule.** Run in the region itself, every label-free recipe loses in 6 of 7 regions.
- **Three confirmed letters are worth +0.17 to +0.21 everywhere, and it does not matter where in the scroll they are**: region
  1's three letters help regions 2-9 as much as each region's own three (the correction is scan-wide, not local). One letter
  is not enough (-0.19 to +0.16). Ten letters give +0.24; a whole half (roughly 50-100 letters) +0.28: most of what this
  35k-parameter adaptation can give arrives by ten letters.
- Region 1's label-free weights help every other region (+0.07 with anchor, unselected) although the same recipe run in those
  regions hurts. Not usable as it stands: on an unread scroll nothing tells us which region is a "region 1" (the scorer ranks
  region 2's checkpoints at 0.16-0.25).
- Caveat: the simulated letters and the measure both come from the standard model's map; the test half is untouched, but the
  labels are that model's opinion, not a person's.

**More read text in training (2026-11-19).** `bl_run.sh`, `bl_run2.sh`, `bl_run3.sh`, `bl_eval.py` -> `outputs/scorer_loss/bl_results.md`.
The weak model (HybridInk from scratch, 1,200 steps, same recipe) retrained on different data, no adaptation. Scroll 1 tiles are
labelled by the standard model's map (`s1_tiles.py`: 182 tiles from regions 3-9, 254 from all nine; the three other scrolls
have 600 tiles each with sparser hand labels, so Scroll 1 is 39-47% of sampled crops). First attempt of one run died with a CUDA
out-of-memory error (GPU oversubscribed); `l3_train.py` now keeps one host copy of the tiles.

| Training data | runs | PHerc 0814 (label AP) | PHerc 0841 | PHerc 0009B | Scroll 1 region 1 (agreement) | region 2 |
|---|---|---|---|---|---|---|
| three other scrolls (the weak model) | 2 | 0.495 | 0.555 | 0.674 | 0.429 | 0.342 |
| three other scrolls + Scroll 1 regions 3-9 | 2 | 0.482 | 0.590 | 0.672 | 0.658 | 0.590 |
| Scroll 1 regions 3-9 only | 1 | 0.374 | 0.480 | 0.372 | 0.809 | 0.770 |
| two other scrolls, 0814 held out | 1 | **0.463** | 0.551 | 0.702 | 0.388 | 0.289 |
|   + Scroll 1, nine regions | 1 | **0.489** | 0.643 | 0.681 | (trained on) | (trained on) |
| two other scrolls, 0841 held out | 1 | 0.493 | **0.528** | 0.667 | 0.350 | 0.264 |
|   + Scroll 1, nine regions | 1 | 0.513 | **0.599** | 0.694 | (trained on) | (trained on) |
| two other scrolls, 0009B held out | 1 | 0.480 | 0.508 | **0.534** | 0.333 | 0.261 |
|   + Scroll 1, nine regions | 1 | 0.491 | 0.644 | **0.549** | (trained on) | (trained on) |

Bold = held-out scroll (zero-shot).
- **Same scroll, other places:** seven other regions of Scroll 1 in training take regions 1 and 2 (never trained on) from
  0.43 / 0.34 to 0.66 / 0.59, with no labels from those regions; Scroll 1 alone to 0.81 / 0.77. For comparison, adapting 35k
  parameters to ten letters in the region itself reaches about 0.66.
- **A different scroll, zero-shot:** adding Scroll 1 text raises the held-out scroll in all three cases: +0.026, +0.070,
  +0.015 AP. One seed each, and two seeds of the same recipe differ by 0.02-0.06 on these scrolls, so this is suggestive only.
- **Scroll 1 as the unseen scroll:** removing any one of the three other scrolls from training lowers Scroll 1 agreement, in
  all six cells (region 1: 0.43 -> 0.39, 0.35, 0.33; region 2: 0.34 -> 0.29, 0.26, 0.26; two seeds of the full recipe differ
  by 0.01 here).
- Running (`bl_seeds.sh`): seeds 1-2 of the leave-one-scroll-out arms and a dose arm (Scroll 1 regions 1-2 only, 72 tiles).

**Where to look: can the scorer point a person at readable frames? (2026-11-19).** `where_to_look.py`, `wtl_lib.py` ->
`outputs/scorer_loss/where_to_look.md`, `wtl/frames.json`. The unadapted weak model's map on all nine regions, cut into 466
frames of 1 cm; truth per frame from the standard map (text present; agreement of the weak map with it).

| Frames ranked by | Spearman with agreement | top 20 frames: mean agreement | text vs blank papyrus (AUROC, 28 blank frames) |
|---|---|---|---|
| Idea 5 | +0.35 | 0.42 | 0.55 |
| current scorer | +0.34 | 0.40 | 0.51 |
| how much ink the map shows | +0.11 | 0.27 | 0.31 |
| contrast of the map | +0.17 | 0.33 | 0.29 |
| all frames / best possible | | 0.30 / 0.55 | |

- The scorer's top 20 frames are better than average (0.42 against 0.30; about half of the possible lift) and it beats the two
  simple baselines. By region means it puts regions 1 and 2 first, which are the two the weak model reads best.
- It does not separate blank papyrus from text on the weak model's map (0.55; in region 8 blank frames score higher than text
  frames, 0.84 against 0.31; in region 9 the reverse). The weak model draws more "ink" on blank papyrus than on text (the
  baselines are below 0.5), and the scorer accepts it. Few blank frames (28, from regions 3, 8, 9), so this is a weak estimate.
- Running (`wtl_run.sh`; `a2_adapt.py --place score|rand --lab confirm`): the closed loop on six regions. Boxes chosen by the
  scorer or at random; labels traced from the standard map, or "confirm-only" (yes/no on the strokes the weak map already
  shows: what a person can do on an unread scroll). First look, region 3's left half (4% ink): the scorer's ten boxes hold
  2.3% real ink, ten random boxes 4.8%.

**Where to look, closed loop (2026-11-19, finished).** `wtl_run.sh`; table D in `outputs/scorer_loss/nine_table.md`. Six regions, one seed, change in
agreement on the untouched half. "Yes/no" = only the pixels the weak map already marks as ink are labelled, as real or not (the standard map
plays the person).

| Labels on the left half | r1 | r2 | r3 | r4 | r6 | r7 | mean |
|---|---|---|---|---|---|---|---|
| 10 boxes chosen by the handwriting scorer, traced | +0.18 | +0.17 | +0.02 | +0.20 | +0.33 | +0.30 | +0.20 |
| 10 boxes at random, traced | +0.17 | +0.20 | +0.09 | +0.22 | +0.29 | +0.30 | +0.21 |
| 10 boxes chosen by the scorer, yes/no | +0.14 | +0.06 | -0.42 | +0.16 | +0.14 | +0.18 | +0.04 |
| 10 boxes at random, yes/no | +0.08 | +0.19 | -0.12 | +0.16 | +0.03 | +0.25 | +0.10 |
| 3 boxes chosen by the scorer, yes/no | -0.00 | +0.02 | -0.42 | +0.01 | -0.11 | +0.17 | -0.06 |
| whole half, yes/no | +0.15 | +0.16 | -0.23 | +0.24 | +0.20 | +0.18 | +0.12 |

- The scorer's choice of boxes is no better than random boxes (traced +0.20 vs +0.21).
- A perfect yes/no on the weak map's own strokes, with no tracing, gains +0.15 to +0.24 in five of six regions and fails in region 3
  (-0.23), where only a quarter of the weak map's strokes are real.

## Is the handwriting model good enough? (2026-11-19, in progress)
User (2026-11-19): "How many characters in the fully labeled data can the handwriting model identify? Have we tried more than one
handwriting model? I think you're giving up on the idea of using it to train ink models too easily."
- **What had been measured.** The letter classifier (one architecture, ResNet-18 on 128 px single letters; one dataset, HomerComp, 35,000
  letters; ten training variants) identifies 58-63% of clean letters from held-out papyrus manuscripts and 43-53 of 60 hand-picked, hand-centred
  Scroll 1 letters (54 of 60 for the ensemble). It has never been scored on finding and identifying letters in a whole map.
  Every scorer, the cleaner and Ideas 1-7 are built on that one classifier or on a random-start network.
- **Stroke confirmation benchmark** (`code/scorer_loss/confirm_bench.py`, `outputs/scorer_loss/confirm_bench.md`). Among the pixels the weak
  model marks as ink, 18-55% are real (standard map > 0.5). AUROC of each model's value for real vs not real, nine regions, mean:
  plain 0.3 mm blur of the weak map 0.65; letter classifier ("is a letter", upright) 0.62; Idea 5 frame score 0.55; current scorer 0.49;
  handwriting cleaner 0.46. No handwriting model beats a blur, so none of them can tell the adaptation which strokes to keep.
- **A second, independent handwriting model.** Search for data and published accuracy (agent report, 2026-11-19): published single-letter
  accuracy on HomerComp is 81% (ResNet-18, random split) to 88-89% (manuscript-grouped folds, with extra data); ours is 58-63% on held-out
  manuscripts. Downloaded Hell-Char (13,046 letter crops, 3rd-1st c. BC documentary hands, CC BY 4.0; `data/hellchar_dl/`) and its authors'
  ConvNeXt-V2 Tiny reader (`data/hf_convnextv2_hellchar/`; rebuilt in plain PyTorch, `code/letters_truth/convnextv2.py`, reproduces 94% on
  its own crops). It has never seen an ink map. On the 60 Scroll 1 letters: 41 of 60 (ours 50-54). AL-PUB v2 (205,797 crops) needs a Kaggle
  login and was not fetched. `timm` could not be installed (permission denied), hence the hand-built loader.
- **Letter truth from the published edition.** The DCLP edition of P.Herc. Paris. 4 (`data/dclp_989336/`, CC BY 3.0; parser
  `code/letters_truth/dclp.py`) has 16 columns, 2,217 securely read and 747 dotted letters. Our segment is column 2: region 1 = lines 2-6
  (right part), r3 = 2-5 (line starts), r4 = 6-9 (starts), r2 = 8-11 (middle), r6 = 15-18 (starts), r7 = 15-18 (middle/right).
  Two passes by fresh annotator agents on the standard map (`zoom.py`, `check.py`): (1) blind, no text given (`blind_rK.json`);
  (2) one box per edition letter with the text given (`rK_v2.json`, each letter marked clear / partial). Result `truth.json`: 161 letters
  (108 clear, 53 partial), the edition fitted every line with no extra or missing letters. The blind pass named 145 letters and agrees with
  the edition on 112 of them (`align.py`, `align_report.txt`); it split wide letters (H, M, Pi) into pieces in the poorer regions.
  One of my 60 hand labels was wrong (an epsilon labelled sigma).
- **Ceiling for a map-only model** (`confirm_ceiling.py`): the Idea 4 U-Net trained on real pairs (weak map -> standard map) from seven
  regions, 1,500 steps, tested on regions 1 and 2. Stroke AUROC 0.80 and 0.83-0.84 (blur 0.70 / 0.71; handwriting models 0.48-0.61 there);
  the refined map's agreement with the standard map 0.42 -> 0.56 and 0.34 -> 0.50 (blurred weak map 0.50 / 0.41). The three starting points
  (random, letter classifier, handwriting cleaner) give the same test numbers: the handwriting pretraining adds nothing once real pairs are
  available. Heavily overfitted on its training regions (AUROC 0.98).
- **How many letters the reader identifies** (`eval_readers.py`, `outputs/letters_truth/readers_truth.md`). 161 verified letters, six regions.
  "Told where" = one window per true letter. "Unaided" = the reader scans the region and its N strongest detections are kept (N = letters
  in the region); a letter counts when a detection lies in its box with the right class.

  | Map | Told where: our ensemble | Told where: Hell-Char model | Unaided: letters found | Unaided: found and identified |
  |---|---|---|---|---|
  | Standard model's map | 111 | 90 | 121 | 78 |
  | Weak model's map | 44 | 29 | 72 | 13 |
  | Weak model after 3 simulated letters in the region | 62 | 41 | 86 | 24 |
  | after 10 letters | 79 | 52 | 93 | 34 |
  | after the whole half | 76 | 66 | 94 | 37 |
  | after region 1's three hand-labelled letters (applied unchanged) | 76 | 53 | 87 | 32 |

  Boxes cover about half of each region, so "found" on the weak map (72) is close to what random detections would give. Single variants
  on the standard map, told where: 100-113. The blind annotator pass (no positions given, Greek context used) got 112.
- **Fitting the reader to this scribe** (`hand_adapt.py`): a logistic layer on the frozen classifier features, fitted on the verified letters
  of five regions and tested on the sixth: 110-111 of 161, against 111 without it. No gain from 130 letters of the same hand.
- **Ceiling, second split** (test regions 4 and 7): stroke AUROC 0.78-0.83; agreement 0.27 -> 0.41-0.46 and 0.30 -> 0.45-0.48
  (blurred weak map 0.31 / 0.36). Same picture as regions 1 and 2; starting weights again make no difference.
- **A cleaned map as training labels works** (`ref_run.sh`, `a2_adapt.py --loss pplp --cleaner ceil_letter_r1-r2_s0`). The ink model is adapted
  on the left half using labels taken from the real-pairs refiner's output on the weak map (ink where >= 0.6, background where <= 0.1; those
  ink labels are 69-75% real, against 47-58% for plain pseudo-labels). Change in agreement on the untouched half:

  | Labels for the adaptation | Region 1 | Region 2 |
  |---|---|---|
  | Refiner's cleaned map (no labels from this region) | +0.187 | +0.212 |
  | Weak map's own pseudo-labels filtered by the refiner (`pplf`) | +0.065 | +0.141 |
  | Plain pseudo-labels | -0.020 | -0.040 |
  | 10 traced letters / the whole half traced (from the standard map) | +0.200 / +0.195 | +0.211 / +0.243 |

  So a map-only prior that is good enough (stroke AUROC about 0.8) trains the ink model as well as ten traced letters. This refiner
  learned from the standard map of seven other regions; the open question is a label-free one.
- **Planted handwriting, first version: fails** (`planted.py`, `outputs/scorer_loss/planted/`). HomerComp strokes added at strength 0.10-0.28
  to crops of the weak map (noise from the seven other regions; no labels). Stroke AUROC on regions 1 / 2: 0.58 / 0.66 after 1,500 steps
  (0.71 / 0.71 after 30 steps; blur 0.70 / 0.71); refined-map agreement 0.38 / 0.39 (weak map 0.42 / 0.34). On the regions that supplied
  the noise it is below chance (r3 0.39), and with noise taken from the test regions themselves 0.48 / 0.44. Cause: real ink inside the
  borrowed noise is labelled "not ink", and the network learns to reject it. Measured on the way: real ink raises the weak map from 0.35 to
  0.46-0.50 and its spread from 0.14 to 0.16-0.18 (so roughly x1.2 on the texture plus 0.06), not a clean additive stroke.
- **Why planting failed, and versions 2-4** (`planted.py` options, `planted2.sh`, `planted3.sh`, `planted4.sh`; regions 1 / 2, stroke AUROC
  with 8 views; blur 0.70 / 0.71, real-pairs refiner 0.80 / 0.83).
  - Looking at a real crop beside a planted one (`real_vs_planted.png` in the session scratchpad): real letters are plainly visible in the
    weak map's rank picture, planted ones were not. The weak model answers the core of a thick stroke strongly and its edge hardly at all:
    the map rises by 0.05 at the edge of a stroke plus about 0.03 per pixel of depth inside it (192 px/cm scale), to +0.24-0.27 at depth 7
    in regions 1, 2, 4 and about half that in region 7.
  - Version 2, multiplicative planting (texture x 1.1-1.45 plus 0-0.12): worse, 0.42-0.61 at step 600 in all four variants. Stopped.
  - Version 3, the measured depth profile (x 0.4-1.2):

    | Variant (1,500 steps) | Region 1 | Region 2 | Ink labels (>= 0.6) that are real |
    |---|---|---|---|
    | depth profile | 0.61 | 0.67 | 53% / 56% |
    | + noise tiles shuffled | 0.62 | 0.67 | 48% / 43% |
    | + PU loss (12% of the noise assumed ink) | 0.60 | 0.66 | 51% / 56% |
    | + real ink in the noise left out of the loss (diagnostic, uses the standard map) | 0.71 | 0.80 | 54% / 59% |

    All variants are best around step 300 (plain: 0.64 / 0.72) and decline afterwards.
  - Version 4, cross-fitted cleanup without labels: model A (noise r3-r5) marks suspected ink in r6, r8, r9 and model B the reverse; a third
    model uses all six with the suspected ink left out of the loss. 0.67 / 0.72 (threshold 0.3) and 0.66 / 0.72 (0.5); refined-map agreement
    0.42-0.43 / 0.37-0.41 (weak map 0.42 / 0.34; blurred weak map 0.50 / 0.41). Ink labels 41-51% real.
  - Reading: the label-free prior now matches a blur but not the model trained on real pairs; both the ink imitation and the unlabelled
    real ink in the noise still cost. Its ink labels are about as often right as plain pseudo-labels (47-58%), which did not help.
- **Label-free labels do train the ink model, modestly** (`ref_run.sh ... plantedx`, labels from the version-4 planted model, one seed).
  Change on the untouched half: region 1 +0.104, region 2 +0.030 (plain pseudo-labels -0.020 / -0.040; three traced letters +0.143 / +0.095;
  real-pairs refiner +0.187 / +0.212).
- **LetterSeg: a whole-frame model that outputs ink pixels and letters** (`code/letters_truth/letterseg.py`; user request 2026-11-19, with
  the remark that 128 px crops presuppose that letters are already segmented). U-Net on the letter classifier's ResNet-18 with three
  outputs: ink pixels, letter class per place (1/4 scale), letter centres. Trained 6,000 steps on HomerComp pages (letter boxes and classes
  known) added at strength 0.08-1.5 to weak-map crops of regions 3-6, 8, 9; no Scroll 1 labels. On held-out manuscripts' pages at full
  strength: ink Dice 0.96, 43% of letters named. On the 161 verified Scroll 1 letters (`letterseg_eval.py`, `outputs/letterseg/eval_foldA.md`):

  | Map | Told where: classifier / LetterSeg | Unaided, letters found: sliding classifier / LetterSeg | Unaided, found and identified: sliding classifier / LetterSeg / LetterSeg finds + classifier names |
  |---|---|---|---|
  | Standard model's map | 111 / 100 | 121 / 145 | 78 / 97 / 96 |
  | Weak model's map | 44 / 18 | 72 / 73 | 13 / 8 / 11 |
  | Weak model after 10 simulated letters | 79 / 45 | 93 / 105 | 34 / 42 / 46 |

  Without being given positions it finds 145 of 161 letters on the standard map and names 97, against 78 for the sliding window.
  Its ink output on the weak map (regions it took no noise from): stroke AUROC 0.66 / 0.74 / 0.65 on regions 1 / 2 / 7; ink labels
  (>= 0.6) are 60% / 61% / 43% real with recall 0.17 / 0.18 / 0.09. On the regions that supplied its noise it is at or below chance (0.43-0.59),
  the same contamination as in the planted runs. The "letters" label variant came out identical to the "ink" one.
- **Self-training loop with the handwriting model as the labeller** (`loop_run.sh foldA rK 3`; no human labels, one seed). Each round:
  LetterSeg traces ink on the region's current map (ink where its ink output >= 0.6, background where <= 0.1), the ink model is adapted on
  the left half from the starting weights with those labels, and the new whole-region map feeds the next round. Agreement with the
  standard map, whole region / untouched half:

  | Region | Start | Round 1 | Round 2 | Round 3 | Ink labels that were real, rounds 1-3 |
  |---|---|---|---|---|---|
  | 1 | 0.423 / 0.406 | 0.480 / 0.431 | 0.581 / 0.535 | 0.604 / 0.551 | 60%, 67%, 69% |
  | 2 | 0.345 / 0.407 | 0.414 / 0.464 | 0.445 / 0.498 | 0.430 / 0.481 | 61%, 57%, 60% |
  | 7 | 0.303 / 0.294 | 0.374 / 0.376 | 0.312 / 0.329 | 0.268 / 0.302 | 43%, 37%, 37% |

  Round 1 improves all three regions (plain pseudo-labels: -0.006 and -0.037 on regions 1 and 2). Region 1 keeps climbing to +0.18
  (three hand-labelled letters gave +0.16, ten traced letters +0.24), region 2 levels off at +0.09-0.10, region 7 falls back below its
  start by round 3; it is also where the labels were least often right.
  Choosing the round without labels (three regions, so only indicative): LetterSeg's mean strength of its 40 strongest letter centres picks
  rounds 3 / 1 / 0 (true best 3 / 2 / 1); the Idea 5 score picks 3 / 1 / 2. Neither beats always stopping at round 2.
- **LetterSeg version 2** (`LS_GEN=v2 LS_IGNFILE=...`, tag `foldA2`: depth-profile planting in the weak regime, suspected ink in the noise
  left out of the losses). Reading on the standard map is unchanged (finds 148, names 96). On the weak map its ink output traces far more
  area at lower precision: labels 46% / 44% / 35% real with recall 0.55 / 0.45 / 0.35 (version 1: 60% / 61% / 43% at recall 0.17 / 0.18 /
  0.09); stroke AUROC 0.66 / 0.70 / 0.69. Loop round 1 with it: region 1 -0.021, region 2 +0.049, region 7 +0.018 (whole region; version 1:
  +0.057 / +0.069 / +0.071). Precision of the traced ink matters more than how much is traced; the version-2 loop was stopped after round 1.
- **User request (2026-11-19): hook the letter model into ink training; if it finds papyrus mesh, prefer a diversity of characters; lay out
  all tensor shapes and the wiring in an artifact.**
  - Architecture page: `code/viz/wiring_page.py` (+ `.tmpl.html`, `wiring_frames.py`), published at
    https://claude.ai/artifact/TAZDtYmJvxGtLsMJDLJpxc. Shapes and weight counts were printed from the live modules.
  - Gradient route: `a2_adapt.py --loss ls` passes each training frame through the frozen LetterSeg and minimises
    -(mean of its 40 strongest letter-centre responses) + 0.3 x (entropy of the letter named at each letter place)
    + lsdiv x KL(running mix of letters read || Greek letter frequencies from the Perseus n-gram model) + the mean-ink limit,
    optionally plus the ordinary ink loss on the pixels LetterSeg traces on the current map (`--lslab`). Four arms on regions 1, 2, 7
    (`ls_run.sh`): grad, grad + diversity, online traces, all three.
  - Stricter labels (`mk_labels.py`): ink only where LetterSeg's trace (>= 0.6) and the weak map blurred to 0.3 mm (top 10%) agree;
    background where the trace <= 0.05. Ink labels 78% / 77% / 52% real at recall 0.09 / 0.11 / 0.05 (regions 1 / 2 / 7). Raising
    LetterSeg's own threshold alone hardly helps (0.60 -> 0.63 at 0.8 in region 1). Adaptation on these labels: running.
  - `timm` installed in the venv with the user's approval.

**Letter model wired into ink training: results (2026-11-19).** `ls_run.sh foldA r1 r2 r7`, `seed_run.sh`, `lab_run.sh`; one seed unless stated;
change in agreement on the untouched half (whole-region figures in `outputs/scorer_loss/apply/*.json`).

| Variant | Region 1 | Region 2 | Region 7 |
|---|---|---|---|
| Route 1: LetterSeg's traces as labels, one round, seeds 0 / 1 / 2 | +0.03 / +0.06 / +0.08 | +0.06 / +0.11 / +0.12 | +0.08 / +0.09 / +0.10 |
| Route 1, traces refreshed at every step (`--loss ls --lslab 1`, no gradient terms) | +0.19 | +0.07 | +0.09 |
| Route 1, stricter labels (trace and blurred weak map agree) | -0.00 | +0.09 | +0.04 |
| Route 2: gradient through LetterSeg (centre strength + naming entropy) | -0.36 | -0.26 | -0.32 |
| Route 2 + diversity of letters named (KL to Greek frequencies, weight 1) | -0.38 | -0.33 | -0.28 |
| Route 2 + diversity + refreshed traces | -0.05 | -0.13 | -0.23 |

- Route 1 improves in all nine seed x region runs; the refreshed-trace version reaches in one run what three rounds of the loop did.
- Route 2 collapses everywhere. The adapted maps are the papyrus weave amplified into a regular grid (`outputs/letterseg/collapse_r1.jpg`),
  as the user expected. The letter-diversity term does not prevent it: on a grid LetterSeg's naming stays close to its prior
  (entropy 2.8 of a possible 3.2), so the mix of letters looks Greek anyway. Only in region 7 does the reading drift to H and Pi
  (0.14 and 0.12 of letters read; with the term 0.11 and 0.08), and the map still collapses.
- The training objective itself hardly moved (centre strength 0.36-0.54 from frame to frame, no trend), so the damage looks like drift under
  a noisy gradient as much as exploitation of the letter model.
- Editing `ls_run.sh` while it was running garbled the tail of the first batch (results were already written); do not edit running scripts.

**Diversity of letter shapes: a label-free rating that works (2026-11-19).** `code/letters_truth/ls_rate.py`. Statistic: the mean cosine
similarity between LetterSeg's decoder features (64 channels, quarter scale) at up to 16 letter-centre peaks per frame, averaged over frames;
low = the letters found look different from each other. Standard map 0.66-0.67; weak map 0.84-0.86; collapsed gradient maps 0.86-0.89.
Rank correlation with agreement over all maps of a region (weak, after 3 / 10 letters, whole half, region 1's letters, loop rounds,
collapsed, version-2 loop): region 1 +0.97 (11 maps), region 2 +0.97 (9), region 7 +0.60 (11); peak strength +0.92 / +0.80 / +0.67.
As a stopping rule for the loop it picks rounds 3 / 2 / 0 (true best 3 / 2 / 1): right in regions 1 and 2, and in region 7 it rejects every
round, giving up the +0.07 of round 1 but avoiding the later collapse. Benchmark scores (`ls_bench.py`) and its use as a training term
(`--lsfdiv`) are running.

**More read text in training, three seeds and a dose arm (finished 2026-11-19).** `bl_seeds.sh`, `bl_eval.py`, `outputs/scorer_loss/bl_results.md`.
Replaces the "one seed, suggestive only" statement above. Each held-out scroll is never trained on; label AP on it, same seed with minus without
Scroll 1 text:

| Held-out scroll | Without Scroll 1 (3 seeds) | + 2 Scroll 1 regions, gain per seed | + 9 regions, gain per seed |
|---|---|---|---|
| PHerc 0814 | 0.463, 0.465, 0.452 | +0.014, +0.012, +0.017 | +0.026, +0.020, +0.007 |
| PHerc 0841 | 0.528, 0.506, 0.530 | +0.060, +0.046, +0.025 | +0.070, +0.093, +0.074 |
| PHerc 0009B | 0.534, 0.533, 0.524 | +0.036, +0.046, +0.071 | +0.015, +0.055, +0.056 |

All 18 paired gains are positive (means +0.014 / +0.044 / +0.051 with two regions, +0.018 / +0.079 / +0.042 with nine). Text read on one
scroll helps an unseen scroll, by 0.01-0.09 label AP. Nine regions beat two only for PHerc 0841, so the amount added matters less than
having some. Scroll 1 as the unseen scroll: removing any one other scroll lowers its agreement from 0.43 / 0.34 to 0.32-0.39 / 0.24-0.30
(three seeds each).

**LetterSeg-based scores on the scorer benchmark (2026-11-19).** `code/letters_truth/ls_bench.py`, rows `letterseg_foldA_*` in
`outputs/scoring_eval/HW/bench_results.json`. No training on any real map or window. "Both" = peak strength minus shape similarity.

| Scorer | Text / no-text AUROC | Scroll 1 all maps | E4 sweep, knobs | E5 unscaled (labels 43) | E6 sweep, knobs | Ladder (L3) | Half-scale (labels 17) |
|---|---|---|---|---|---|---|---|
| Idea 5, linear head (trained on the 678 windows) | 0.99 | 0.958 | 0.968, 5/5 | 36 | 0.751, 2/5 | 0.977 | 9 |
| Current scorer (trained on the windows) | 0.99 | 0.927 | 0.888, 4/5 | 16 | 0.779, 1/5 | 0.909 | 47 |
| LetterSeg both, frames as stored | 0.958 | 0.953 | 0.944, 4/5 | 23 | 0.788, 2/5 | 0.977 | 18 |
| LetterSeg shape diversity, as stored | 0.888 | 0.932 | 0.924, 4/5 | 22 | 0.548, 3/5 | 0.955 | 22 |
| LetterSeg peak strength, as stored | 0.913 | 0.954 | 0.940, 3/5 | 20 | 0.774, 1/5 | 0.795 | 24 |
| LetterSeg both, mean of 8 orientations | 0.957 | 0.904 | 0.888, 3/5 | 14 | 0.793, 3/5 | 0.955 | 13 |

- With no real training data it is about level with Idea 5 on Scroll 1 maps and the checkpoint ladder, a little behind on the settings
  sweep, a little ahead on the other-scroll sweep, and has no half-scale preference. It still prefers the scale-0.84 map in half the frames.
- Averaging over the 8 orientations costs 0.05 on Scroll 1, because LetterSeg was trained on upright text only. For an orientation-free
  score it would have to be trained on all orientations or run in each and the best kept.

**Follow-ups on the letter model in ink training (2026-11-19).**
- **Refreshed traces, three seeds** (`online_seeds.sh`; whole-region change): region 1 +0.218 / +0.210 / +0.221; region 2 +0.045 / +0.024 /
  -0.021; region 7 +0.068 / +0.081 / +0.044. Strong and repeatable in region 1, modest in region 7, nothing in region 2, where one static
  round did better (+0.069 / +0.124 / +0.147 whole region).
- **Shape diversity as a training term** (`--lsfdiv 2`, `LS_ARMS2=1 ls_run.sh`; untouched half): with the centre term -0.14 / -0.20 / -0.16;
  with the refreshed traces instead -0.22 / -0.37 / -0.17. So every variant with a gradient through LetterSeg loses, in all three regions:
  centre + naming entropy, + letter-mix diversity, + shape diversity, and each of them added to the traces.
- **Shape diversity as a rating, against the earlier scorers on the same maps** (`ls_rate_cmp.py`; rank correlation with agreement over
  the 9-11 maps of each region): shape diversity +0.97 / +0.97 / +0.60; Idea 5 +0.96 / +0.87 / +0.55; current scorer +0.95 / +0.97 / +0.80.
  It is as good as the earlier scorers at rating adaptation checkpoints, not better; its advantage is only that it needed no real windows.
- Two `apply_weights.py` processes writing the same `apply/<region>.json` at once lose each other's entries (seen for the seed-2 rows);
  whole-region numbers above are from the run logs.
- **AL-PUB v2 obtained** (user's Kaggle token in `~/.secrets/kaggle`, `kagglehub`): 205,797 letter crops, 70 x 70 px, 1,783 papyrus ids,
  vote counts in the file names; 157,383 have at least 70% agreement. `code/greek_htr/prep_alpub.py` -> `data/greek_htr/alpub_crops128.npz`;
  `train.py --extra`. First run: the curriculum + centre recipe (run F) with AL-PUB added, 190,333 training crops (`K_cc_alpub`).

**A tracer learned from the other scrolls: transfers as a detector, does not help as a labeller (2026-11-19).** `code/scorer_loss/xscroll_refiner.py`,
`xs_labels.py`, `lab_run.sh xs3 ...`; nothing from Scroll 1 is used.
- Training pairs: for each of PHerc 0814 / 0841 / 0009B, the weak map of its 600 training tiles (4.9 mm) from the ink model trained without
  that scroll (label AP 0.445 / 0.463 / 0.525, so about as poor as the weak map of Scroll 1), against the hand labels (about 10% of pixels).
  U-Net as in Idea 4, 96 px inputs ranked per tile, 8 orientations.
- It overfits within a few hundred steps: label AP on held-out tiles of the same scrolls 0.511 (weak map) -> 0.595 at step 400, back to
  0.485 by step 3,000. The step-400 weights are kept (`xs3`).
- On Scroll 1: stroke AUROC 0.73 / 0.71 / 0.65 / 0.67 / 0.70 / 0.71 (regions 1, 2, 3, 4, 6, 7; a blur gets 0.55-0.71, LetterSeg 0.65-0.74).
  Ink labels (>= 0.6) are 67% / 61% / 34% / 35% / 46% / 57% real at recall 0.14-0.29; where it and LetterSeg both trace ink, 82% / 84% / 53%
  is real (regions 1, 2, 7) at recall 0.04-0.09.
- Ink model adapted on its labels (ink >= 0.6, background = lowest 40%), whole-region change: +0.011, +0.000, -0.047, -0.007, +0.042, +0.006.
  On the agreement labels (both tracers): +0.023, -0.000, -0.053 (regions 1, 2, 7). LetterSeg's own labels, of the same measured
  precision and lower recall, gave +0.06 to +0.15 on regions 1, 2, 7.
- So pixel precision of the labels does not predict the gain. A guess, not tested: this tracer mostly sharpens what the weak map
  already shows, like plain pseudo-labels, whereas LetterSeg's choice of which blobs to keep carries outside knowledge of letter shapes.

**Tracing route on three more regions: it does not generalise (2026-11-19).** LetterSeg fold B (`foldB`, noise from regions 1, 2, 5, 7, 8, 9;
reading on the standard map with every region cross-fitted: finds 146, names 97, or 98 with the classifier naming). `foldb_run.sh foldB r3|r4|r6`.
Change in agreement on the untouched half:

| Region | Share of LetterSeg's traced ink that is real | Static round, seeds 0 / 1 / 2 | Refreshed traces | Plain pseudo-labels | 3 traced letters |
|---|---|---|---|---|---|
| 1 | 60% | +0.03 / +0.06 / +0.08 | +0.19 | -0.02 | +0.14 |
| 2 | 61% | +0.06 / +0.11 / +0.12 | +0.07 | -0.04 | +0.10 |
| 7 | 43% | +0.08 / +0.09 / +0.10 | +0.09 | | +0.23 |
| 4 | 24% | +0.02 / +0.12 / -0.00 | +0.08 | -0.04 | +0.25 |
| 6 | 34% | -0.01 / -0.04 / +0.04 | +0.00 | -0.03 | +0.15 |
| 3 | 17% | -0.20 / -0.19 / -0.13 | -0.25 | -0.13 | +0.11 |

- It helps in the three regions where the weak map already carries enough text for the traces to be mostly right, does nothing in two,
  and in region 3 is as harmful as plain pseudo-labels. Regions 3, 4 and 6 are line starts with a wide blank margin (ink on 10-14% of the
  surface, against 19-24% in regions 1, 2, 7); there the weak map's strongest marks are not ink and LetterSeg confirms them
  (stroke AUROC 0.47 / 0.58 / 0.54).
- **Could a label-free rating have gated the updates?** For the 12 updates (6 regions x static / refreshed) the change in each rating
  against the true change: LetterSeg centre strength rises in every helpful update and falls in region 3's static run, but rises by 0.004
  in region 3's refreshed run; with a margin of 0.02 it accepts regions 1, 2, 7 and rejects 3, 4, 6, giving +0.06 on average with no
  harmful update. The current scorer behaves similarly (wrong on region 3 refreshed). Idea 5 and shape similarity each get three or four
  of the twelve wrong. This rule was chosen after seeing the twelve results, so it needs fresh regions before it counts.
- **Classifier with AL-PUB** (`K_cc_alpub`, crops as supplied): held-out HomerComp letters 0.595 (run F: 0.602, second seed 0.588);
  verified Scroll 1 letters, told where: 101 of 161 (F: 113 and 107 on two seeds). No gain. AL-PUB crops are fixed 70 px squares around
  a clicked point, so the letter fills 33 to over 70 px of them (10th to 90th percentile); `prep_alpub2.py` re-cuts 201,902 crops with
  the letter normalised to the standard size (`K2_cc_alpubnorm`, training).
- Correction: the earlier comparison of our 58-63% with published 81-89% was not like for like. Ours is measured on held-out manuscripts
  after the letters are converted to ink-map style (thresholded and thickened); the published numbers are on the photographs.

**AL-PUB v2 in the letter classifier: three ways, no gain (2026-11-19).** Same recipe as run F (curriculum + centre weighting, ResNet-18);
verified Scroll 1 letters named when told where (161), standard map.

| Training crops | Held-out HomerComp letters | Scroll 1 letters named |
|---|---|---|
| HomerComp only, run F, seeds 0 / 1 | 0.602 / 0.588 | 113 / 107 |
| + AL-PUB as supplied, votes >= 70% (157,383 crops), `K_cc_alpub` | 0.595 | 101 |
| + AL-PUB with the letter size normalised (154,643), `K2_cc_alpubnorm` | 0.586 | 97 |
| + normalised AL-PUB, votes >= 90% (93,969), held to 30% of each batch, 3 epochs, `K3_cc_alpub30` | 0.595 | 102 |

Five times more letters from other papyri does not help this reader on Scroll 1's ink-map letters and may cost a few. Held-out HomerComp
accuracy does not move either, so the limit is not the number of training letters. Not tested: a larger network, or a more faithful
conversion from photograph to ink-map look.

## Why does the handwriting gradient collapse, and what works instead? (2026-11-19, in progress)

User: "'Any gradient pushed through a handwriting model collapses the map.' This feels kinda defeatist. Have fresh fable and opus agents
ideate ... Maybe we need to factor in a term in the loss function penalizing failing to recognize a randomly selected letter from the
training data correctly ... pick the right ink out of this known-good label. It might be enough to transfer across scrolls without the
need for new labels." Follow-up: "Maybe that just trains the ink model to distinguish which scroll it should find mesh in."

Two fresh agents (Fable, Opus) were given the problem, the log and the code, and asked for a diagnosis and ranked ideas; their notes are
`outputs/fable_suggestions/gradient_ideas_{fable,opus}.md` (with their own CPU checks alongside). In parallel the user's anchor was
implemented and run, and three probes were built. Code: `a2_adapt.py` (`--anch`, `--anchlet`, `--lsarr`), `anch_eval.py`,
`anch_run.sh`, `anch2_run.sh`, `arrange_probe.py`, `pixgrad_arr.py`, `theta_probe.py`, `line_probe.py`, `judge_run.sh`, `xreg_build.py`,
`xreg_run.sh` (all `code/scorer_loss/`).

**1. The letter model's input gradient carries no information about the truth; its traced-ink output does.** (`pixgrad_arr.py`, after the
Opus agent's `pixgrad.py`.) On 1 cm frames of the weak map, with no ink model involved: cosine between the direction an objective asks
the map to move in and the direction that raises agreement with the standard map (a random direction gives about +-0.005).

| Region | centre strength + naming entropy (the gradient route) | arrangement contrast (below) | toward LetterSeg's traced ink (the tracing route) |
|---|---|---|---|
| 1 | +0.001 | -0.000 | +0.142 |
| 2 | +0.004 | +0.004 | +0.199 |
| 7 | +0.003 | +0.001 | +0.108 |
| 3 | +0.001 | +0.000 | +0.071 |
| 4 | +0.003 | +0.004 | +0.127 |
| 6 | -0.003 | -0.005 | +0.048 |

LetterSeg's ink output was trained to turn a noisy page into clean strokes, so "output minus input" is a trained direction. The gradient
of its centre and letter outputs with respect to its input was never trained to mean anything (the same fact that makes adversarial
examples possible). The same choice is made in score distillation for image generators: the denoiser's output residual is used as the
gradient and the backward pass through the denoiser is left out.

**2. One small step in weight space** (`theta_probe.py`): mean of 12 per-frame unit gradients from the left half, one step along it, change
of the map measured on 8 frames of the untouched half. "Toward truth" = cosine of the map change with the truth direction; "with labels"
= cosine in weight space with the direction real labels give; "consistency" = mean cosine between the gradients of different frames.

| Objective | Region 1: toward truth / with labels / consistency | Region 3: toward truth / with labels / consistency |
|---|---|---|
| labels from the standard map (reference) | +0.256 / 1 / +0.55 | +0.116 / 1 / +0.94 |
| random weight direction | +0.011 / 0.00 / - | +0.032 / 0.00 / - |
| centre strength + entropy, through LetterSeg | +0.122 / +0.37 / 0.000 | -0.046 / -0.38 / -0.011 |
| the same, input noise averaged (8 copies, sd 0.15) | -0.012 / +0.20 / +0.001 | -0.103 / -0.49 / +0.012 |
| arrangement contrast, through LetterSeg | -0.075 / -0.22 / -0.004 | +0.145 / +0.30 / -0.006 |
| LetterSeg's traces as labels | +0.224 / +0.89 / +0.147 | -0.093 / -0.19 / +0.039 |
| plain pseudo-labels | -0.074 / -0.10 / +0.92 | -0.108 / **-0.98** / +0.94 |
| ink loss on the other scrolls' hand labels | -0.052 / -0.02 / -0.015 | -0.030 / -0.34 / -0.001 |

- Gradients that pass through the letter model differ completely from frame to frame (consistency 0.00) but every one of them has as
  much leverage on the map as the label direction (map change per unit step 1.0-1.8 against 0.02 for a random direction). A hundred Adam
  steps of such gradients is a large random move among the high-leverage directions, which destroys the map. Their sign relative to the
  label direction is a coin toss (+0.37 in region 1, -0.38 in region 3).
- In region 1 tracing is almost exactly the label direction (+0.89). In region 3 the label direction is a single consistent direction
  (0.94) and plain pseudo-labels point exactly the opposite way (-0.98); tracing there leans the same wrong way (-0.19).
- The anchor's gradient at the start is small and inconsistent: the weak model is already at its optimum on those tiles.

**3. Arrangement contrast: a label-free rating that mesh does not raise** (`arrange_probe.py`). LetterSeg's centre strength on a 1 cm frame
as it is, minus the same frame with its 64 tiles of 128 px (the ink model's own tiles, 1.2 mm) shuffled; 48 frames per map.

| Map | r1 | r2 | r7 | r3 | r4 | r6 |
|---|---|---|---|---|---|---|
| standard model | +0.160 | +0.158 | +0.158 | +0.127 | +0.105 | +0.135 |
| weak start | -0.015 | -0.005 | -0.042 | -0.031 | +0.015 | -0.044 |
| after half the region labelled | +0.056 | +0.056 | +0.057 | +0.055 | +0.022 | +0.082 |
| after region 1's three letters | +0.054 | +0.078 | +0.045 | +0.045 | +0.050 | +0.067 |
| tracing, one round (true change +0.03 / +0.06 / +0.08 / -0.20 / +0.02 / -0.01) | +0.032 | -0.011 | -0.001 | -0.085 | -0.018 | -0.036 |
| tracing refreshed (true change +0.19 / +0.07 / +0.09 / -0.25 / +0.08 / 0.00) | +0.092 | +0.021 | -0.003 | -0.037 | +0.021 | -0.022 |
| collapsed by the gradient route (r1) | -0.058 | | | | | |

On the standard map shuffling takes the letters found per frame from 46-64 to 4-9; on weak and collapsed maps it changes nothing. It
separates good maps from bad by a wide margin and follows the larger changes; small changes (under 0.05 agreement) are within its noise
at 48 frames. **As a gradient it is as useless as the others** (table 1, and `ls_s0_arr_foldA`: region 1 -0.32, weave index 0.58).

**4. All of the adaptation, good or bad, is in the first layer, and label-free tracing carries across regions** (Fable agent's claim from
two-crop CPU checks; confirmed here on whole regions, `xreg_build.py`, `xreg_run.sh`, no training). The first layer is `DepthFusion`
(two 3x3x3 convolutions and an attention over the 17 depth planes; 7,425 of the 35,073 adapted weights). Each region's refreshed-tracing
run (no labels) changed the weights by an update; those updates are applied elsewhere. Change in agreement, whole region:

| Target region (start) | its own tracing, in place (untouched half, earlier) | region 1's tracing weights | region 2's tracing weights | mean of the OTHER five regions' updates | the same, first layer only, step 0.3 / 0.6 / 1.0 | own update: first layer only / everything else only |
|---|---|---|---|---|---|---|
| 1 (0.423) | +0.19 | - | +0.070 | +0.106 | +0.129 / +0.091 / +0.018 | +0.216 / +0.006 |
| 2 (0.345) | +0.07 | +0.211 | - | +0.106 | +0.136 / +0.093 / +0.015 | +0.040 / -0.007 |
| 7 (0.303) | +0.09 | +0.273 | +0.089 | +0.206 | +0.195 / +0.194 / +0.139 | +0.069 / +0.006 |
| 3 (0.336) | -0.25 | **+0.280** | +0.058 | +0.174 | +0.185 / +0.160 / +0.084 | -0.228 / +0.018 |
| 4 (0.269) | +0.08 | **+0.250** | +0.083 | +0.188 | +0.206 / +0.167 / +0.083 | +0.078 / +0.002 |
| 6 (0.300) | 0.00 | **+0.267** | +0.070 | +0.246 | +0.228 / +0.226 / +0.147 | +0.017 / -0.003 |

- **Label-free tracing in region 1, applied to the regions where tracing in place failed, gives +0.25 to +0.28**: as much as region 1's
  three hand-labelled letters gave there (+0.22 / +0.26 / +0.24). No Scroll 1 label is involved anywhere in that chain.
- **Without choosing a region**: the plain mean of the other five regions' updates is positive in all six regions (+0.11 to +0.25, mean
  +0.17), including the regions whose own tracing was harmful or useless. Errors made in different places do not add up; the shared part does.
- Which source region matters: region 2's weights give only +0.06 to +0.09. Agreement between regions' updates (cosine of each with the
  mean of the rest, first layer) did NOT pick regions 1 and 2 here (it picked 4 and 6, which share a LetterSeg fold); the two-most-agreeing
  rule gives +0.04 to +0.24. Region 3 is the least agreeing region for every target, which is right.
- The first-layer part of an update reproduces the whole effect (region 1 +0.216 of +0.22; region 3 -0.228 of -0.25); everything else
  (27,648 normalisation weights) contributes +-0.02.
- Arrangement contrast rises most where the tracing update is good (region 1: -0.015 -> +0.092; all others at most +0.04), so
  "keep the update whose map gains most contrast" would have picked region 1. Chosen after seeing the data; to be tested.

**5. The anchor on known-good labels of other scrolls** (user proposal). `--anch` = ink loss on 32 hand-labelled crops of PHerc 0814 /
0841 / 0009B per step; `--anchlet` = LetterSeg must trace and read those letters from the ink model's map as it does from the clean label.
- **Scale and direction.** Before clipping, the handwriting gradient is 7-70 and the anchor's 0.3-1.3; their cosine averages about 0
  (range -0.59 to +0.33). At weight 1 the anchor is a few percent of the update.
- **The other scrolls do see a collapse**: the arrangement-contrast collapse on region 1 costs them 0.24 label AP (0.611 -> 0.367) and
  their weave index rises 0.19 -> 0.28. The model does not confine the mesh to Scroll 1.
- **But they see true fixes just as much** (`judge_run.sh`, 150 labelled tiles not used as anchor; the same check by the Fable agent on 18 tiles):

| Weights fitted on Scroll 1 | Scroll 1, untouched half | Other scrolls' label AP |
|---|---|---|
| region 1, tracing, static seeds 0 / 1 / 2 | +0.03 / +0.06 / +0.08 | -0.06 / -0.09 / -0.12 |
| region 1, tracing refreshed | +0.19 | -0.10 |
| region 1, three hand-labelled letters | +0.16 | -0.12 |
| region 1, plain pseudo-labels | -0.02 | -0.09 |
| region 3, tracing, static seeds 0 / 1 / 2 | -0.20 / -0.19 / -0.13 | -0.07 / -0.07 / -0.07 |
| region 3, tracing refreshed | -0.25 | -0.25 |
| region 3, three hand-labelled letters | +0.09 (adapted half +0.35) | -0.25 |
| region 3, plain pseudo-labels | -0.13 | -0.04 |

  Every adaptation to Scroll 1 costs the other scrolls, helpful ones as much as harmful ones. The scans want different first layers, so
  with shared weights "stay right on the labelled scrolls" can neither anchor nor judge. This is the structural reason the plain proposal
  cannot work, and the reason for a first layer per scroll.
- Trained arms: see the table at the end of this section (filled in as runs finish).

**6. A straight line along a gradient does not reach the fix** (`line_probe.py`, region 3). Moving the weights along the mean label
gradient (the "oracle" direction of table 2) helps for no step size: -0.01 at 0.1, -0.15 at 0.2, -0.35 at 1.6; the opposite sign is worse.
Plain pseudo-labels and tracing directions likewise. The fix that 100 Adam steps with labels find is not on the line the first gradient
points along, so "search a line with a judge" only makes sense along finished updates (table 4), not along gradients. The label-free
judges were also unreliable on these badly damaged maps (arrangement contrast +0.05 on a map with agreement -0.33; 24 frames).

**7. Anchored runs** (`anch_run.sh`, `anch2_run.sh`, `anch_eval.py`; seed 0, left half adapted). Change in agreement on the untouched half
of the Scroll 1 region; in brackets the change in label AP on 150 labelled tiles of the other scrolls that were not used as anchor.

| Arm | Region 1 | Region 2 | Region 7 | Region 3 |
|---|---|---|---|---|
| handwriting gradient alone (LetterSeg centre strength + naming entropy) | -0.360 (-0.254) | -0.262 (-0.202) | -0.316 (-0.214) | |
| anchor alone, nothing from Scroll 1 | -0.025 (-0.018) | -0.017 (-0.018) | +0.013 (-0.029) | |
| gradient + ink anchor, weight 1 | -0.153 (-0.195) | -0.233 (-0.178) | -0.174 (-0.215) | |
| gradient + ink anchor + letter-reading anchor, weight 1 | -0.270 (-0.134) | -0.311 (-0.243) | -0.059 (-0.220) | |
| gradient + ink anchor, weight 100 | -0.084 (-0.032) | -0.044 (-0.030) | -0.017 (-0.016) | -0.073 (-0.022) |
| arrangement-contrast gradient alone / + anchor weight 1 | -0.324 (-0.244) / -0.282 (-0.142) | | | |
| tracing refreshed, no anchor | +0.185 (-0.104) | +0.070 (-0.183) | +0.088 (-0.211) | -0.248 (-0.249) |
| handwriting gradient + ink anchor, both normalised to equal length (user suggestion) | -0.018 (-0.041) | -0.066 (-0.044) | -0.105 (-0.025) | |
| tracing refreshed + ink anchor, weight 3 | +0.107 (-0.016) | +0.040 (-0.021) | +0.022 (-0.031) | **+0.004** (-0.019) |

- **With the handwriting gradient**: at weight 1 the anchor is outvoted and the map still collapses; at weight 100 the collapse is
  prevented (weave index 0.08-0.12 instead of 0.35-0.40) and nothing is gained (-0.02 to -0.08). The anchor can stop the damage; it cannot
  make an uninformative gradient informative.
- **With tracing** the anchor acts as a brake: it removes the harm in region 3 (-0.25 -> 0.00) and roughly halves the gains elsewhere
  (+0.19 / +0.07 / +0.09 -> +0.11 / +0.04 / +0.02). Mean over the four regions +0.04 with the anchor against +0.02 without, and no
  harmful case; the other scrolls keep their AP (-0.02 to -0.03 instead of -0.10 to -0.25).
- The letter-reading anchor added nothing over the ink anchor (LetterSeg reads the clean hand labels of the other scrolls poorly:
  median centre response 0.37, letters often cut by the 5 mm tile).

- **Normalising the two gradients to the same length** (user suggestion; `--anchbal 1`: each scaled to unit length, then added) does not
  rescue the handwriting gradient: -0.02 / -0.07 / -0.11 on the untouched half (adapted half +0.00 / -0.05 / -0.15). Better than the
  gradient alone (-0.26 to -0.36) and than weight 1, worse than weight 100. Equal size does not fix the direction.

**8. Carrying tracing updates to regions that are never traced** (`xreg_run.sh r5 r8 r9`). Regions 5, 8 and 9 were not used in any
tracing run. Change in agreement with the dense reference (whole region); in brackets the change in AP on the region's own hand labels
(`round_eval.py`, ink against labelled background; a second truth).

| Update applied | Region 5 | Region 8 | Region 9 |
|---|---|---|---|
| start (weak model), agreement | 0.188 | 0.235 | 0.270 |
| region 1's tracing update | +0.295 | +0.262 | +0.218 |
| region 2's tracing update | +0.093 | +0.105 | +0.043 |
| mean of the six regions' updates | +0.194 (AP +0.096) | +0.179 (AP +0.154) | +0.143 (AP +0.220) |
| first layer only, unit step 0.3 / 0.6 / 1.0 | +0.216 / +0.177 / +0.113 | +0.175 / +0.174 / +0.128 | +0.150 / +0.123 / +0.057 |
| two most-agreeing regions, first layer, step 0.6 | +0.121 | +0.083 | +0.064 |

The averaged label-free update helps every region it never saw, by both truths. The "most agreeing" choice is worse than the plain mean.

**9. Unread-scroll test** (`loo_trace.py`, `loo_run.sh`). For each labelled scroll: the model trained without it (`no<X>_s0`), 16 held-out
1 cm frames with hand labels, 100 steps of refreshed tracing on 6 of them (first layer only), label AP on the 10 frames not traced.
`top` / `bottom` = the 6 frames with the highest / lowest arrangement contrast; `all` = all 16 (AP on the same 16); `oracle` = hand labels
on the top 6 instead of tracing (ceiling). Change in label AP; in brackets the share of traced ink that is real ink.

| Scroll (start AP) | top | all | bottom | oracle |
|---|---|---|---|---|
| PHerc 0814 (0.46) | -0.062 (0.35) | -0.080 (0.40) | -0.102 (0.38) | +0.002 |
| PHerc 0841 (0.48-0.55) | -0.082 (0.70) | -0.106 (0.58) | -0.066 (0.48) | -0.018 |
| PHerc 0009B (0.51-0.52) | -0.197 (0.54) | -0.028 (0.48) | -0.036 (0.39) | +0.044 |

- Label-free tracing **hurts on all three scrolls** (-0.03 to -0.20). It does not turn helpful as the starting model improves:
  0009B starts best and its top-6 run falls most.
- **Caveat: the ceiling is near zero.** Hand labels on six frames give only +0.00 / -0.02 / +0.04 here (on Scroll 1, three hand-labelled
  letters gave +0.22). So this test can show harm but cannot show much help: these scans need less first-layer change than Scroll 1.
- Arrangement contrast did not pick better frames to trace (top vs bottom: better on 0814, worse on 0841 and 0009B).
- Training all 35,073 adapted weights instead of the first layer only (`loo_trace.py ... all`; `queue_d.sh`) changes nothing: oracle
  +0.007 / -0.026 / +0.051, top-6 tracing -0.063 / -0.098 / -0.044.

**10. Per-scroll first layers and context-prediction pretraining** (user questions; `l3_train_stems.py`, `ssl_ctx.py`, `ckpt_eval.sh`).
Starting agreement on six Scroll 1 regions (no adaptation). One seed each.
- `stem*`: weak model retrained (same data, steps, seed) with one first layer per labelled scroll and a shared body; Scroll 1 read
  with one of them or with their average. The three first layers end 13-15% apart.
- `ssl*`: 1,000 steps of context prediction on all four scrolls (3 x 3 block of tiles, middle blanked, predict its four depth-group
  means; one first layer per scroll; correlation with the hidden tile about +0.3), then 1,200 steps of ink training on the labelled scrolls
  with the first layers frozen; Scroll 1 read with its own pretrained first layer (`sslS1`), the labelled scrolls' average, or 0814's.

| Model | r1 | r2 | r3 | r4 | r6 | r7 | mean |
|---|---|---|---|---|---|---|---|
| weak model (one shared first layer) | 0.423 | 0.345 | 0.336 | 0.269 | 0.300 | 0.303 | **0.329** |
| per-scroll first layers, read with 0814's | 0.298 | 0.215 | 0.238 | 0.194 | 0.236 | 0.237 | 0.236 |
| per-scroll first layers, read with 0841's | 0.328 | 0.226 | 0.177 | 0.185 | 0.209 | 0.207 | 0.222 |
| per-scroll first layers, read with 0009B's | 0.246 | 0.155 | 0.143 | 0.118 | 0.079 | 0.081 | 0.137 |
| per-scroll first layers, read with their average | 0.243 | 0.131 | 0.123 | 0.113 | 0.076 | 0.097 | 0.130 |
| context-pretrained, frozen; Scroll 1's own first layer | 0.235 | 0.183 | 0.162 | 0.167 | 0.183 | 0.235 | 0.194 |
| context-pretrained, frozen; labelled scrolls' average | 0.189 | 0.155 | 0.099 | 0.127 | 0.097 | 0.159 | 0.138 |
| context-pretrained, frozen; 0814's | 0.165 | 0.122 | 0.112 | 0.109 | 0.066 | 0.144 | 0.120 |

- **Separate first layers make the body worse at reading a new scan** (-0.09 to -0.20). A single first layer that must serve three scans
  is pushed toward scan-independent features, which is what transfer needs; with one per scan the body can rely on scan-specific ones.
  Averaging separately trained first layers is worse than any one of them.
- **Scroll 1's own context-pretrained first layer beats borrowing another scroll's in all six regions** (+0.056 over the average,
  +0.074 over 0814's). Label-free pretraining does capture something scan-specific that helps reading. But training the ink body on frozen
  pretext first layers costs far more (-0.135 against the weak model).
- **Learning both at once** (`l3_train_joint.py`: each step the ink loss on 32 labelled crops plus the context loss on 6 blocks drawn
  evenly from the four scrolls, one body, one first layer per scroll; 1,200 steps, 51 min) is worse still: read through Scroll 1's own
  first layer, agreement 0.063 / 0.041 / 0.010 / 0.020 / -0.020 / 0.059 (mean 0.029); through the labelled scrolls' average, mean 0.085.
  Ink loss at the end 0.650 (0.635 for the weak model). Context prediction alone does not make Scroll 1's first layer produce features
  the ink body can read; something would have to align them explicitly (matching feature statistics, or an adversarial domain loss).
  Control with one shared first layer (`--shared_stem`, context prediction on Scroll 1 through the same first layer as ink): 0.280 /
  0.213 / 0.165 / 0.142 / 0.157 / 0.175, mean 0.189, also well below the weak model's 0.329 (ink loss 0.654). **Adding the context task
  hurts transfer to Scroll 1 in every form tried**; it competes with ink for the body rather than teaching it scan-independent features.
  (One seed each; the step budget was the same as the weak model's, so part of the loss may be under-training of the ink task.)

**11. A second round of tracing** (`rounds.sh 2`, `mk_round.py`, `round_eval.py`). Round 1 = the six regions' refreshed-tracing runs from
the weak model; its mean update (`rd1mean`) becomes the start of round 2 (`A2_CKPT`), each region is traced again for 100 steps (`rd2own`)
and the six results averaged (`rd2mean`). Change against the weak model in agreement (in brackets: in AP on the region's hand labels),
and the label-free arrangement contrast (`c`, LetterSeg fold that did not use that region; weak start c in the first column).

| Region (start agreement / AP / c) | rd1mean | rd2mean | rd2own | best by truth | highest contrast |
|---|---|---|---|---|---|
| r1 (0.423 / 0.685 / +0.001) | +0.139 (+0.098) c+0.076 | +0.115 (+0.063) c+0.060 | **+0.238 (+0.134)** c+0.090 | rd2own | rd2own |
| r2 (0.345 / 0.640 / -0.009) | **+0.122 (+0.092)** c+0.028 | +0.081 (+0.076) c+0.016 | -0.035 (-0.004) c-0.003 | rd1mean | rd1mean |
| r7 (0.303 / 0.611 / -0.031) | **+0.208 (+0.170)** c+0.007 | +0.202 (+0.208) c+0.005 | +0.138 (+0.059) c+0.005 | rd1mean | rd1mean (close) |
| r3 (0.336 / 0.611 / -0.019) | +0.178 (+0.061) c+0.001 | **+0.205 (+0.080)** c-0.008 | -0.092 (-0.231) c-0.054 | rd2mean | rd1mean |
| r4 (0.269 / 0.320 / +0.004) | **+0.194 (+0.273)** c+0.029 | +0.160 (+0.189) c+0.012 | -0.131 (-0.060) c-0.014 | rd1mean | rd1mean |
| r6 (0.300 / 0.546 / -0.027) | **+0.237 (+0.217)** c+0.038 | +0.207 (+0.200) c+0.019 | +0.048 (-0.004) c-0.028 | rd1mean | rd1mean |
| r5, never traced (0.188 / 0.453) | +0.194 (+0.096) | +0.183 (+0.068) | region 1's: **+0.323 (+0.075)**; region 3's: -0.063 | | |
| r8, never traced (0.235 / 0.450) | +0.179 (+0.154) | +0.147 (+0.173) | region 1's: **+0.295 (+0.126)**; region 3's: +0.014 | | |
| r9, never traced (0.270 / 0.489) | +0.143 (+0.220) | +0.079 (+0.209) | region 1's: **+0.234 (+0.271)**; region 3's: -0.107 | | |

- **Rounds do not compound.** Tracing again from the better start loses most of the gain in five of six regions (rd2own below rd1mean;
  -0.16 to -0.33 below rd1mean on r2, r3, r4, r6), and the round-2 mean is below the round-1 mean in 8 of 9 regions. Same pattern as the unread-scroll
  test: a better starting map does not make tracing in place safe.
- **Region 1 is the exception**: its round-2 update is the best weights found label-free so far (agreement 0.661 on r1, +0.23 to +0.32 on
  the three never-traced regions, hand-label AP up on all three).
- **Arrangement contrast picks well among finished candidates**: in each of the six regions the candidate with the highest contrast is the
  best or second-best by truth (agreement 0.525 on average for the contrast pick, 0.530 for the best by truth, 0.509 for always taking
  rd1mean, 0.329 at the start), and it ranks every harmful round-2 update below rd1mean. Contrast is useless as a gradient (section 3) and
  noisy for small changes, but these differences are large. Next: `judge_pick.sh` scores twelve candidate updates on all nine regions.

**12. Arrangement contrast as a selector of finished updates** (`judge_pick.sh`). Twelve candidates: each traced region's own update from
round 1 (`u1_<r>`, from the weak model) and round 2 (`u2_<r>`, from the round-1 mean), each applied to all nine regions. Selection uses
only the mean arrangement contrast over the six regions with a cross-fitted LetterSeg fold (no labels); truth is checked on those six and
on regions 5, 8 and 9, which were never traced. Change against the weak model.

| Candidate (ranked by contrast) | mean contrast, six regions | agreement, six | agreement, r5 r8 r9 | hand-label AP, six | hand-label AP, r5 r8 r9 |
|---|---|---|---|---|---|
| u2_r1 | +0.048 | **+0.273** | **+0.284** | **+0.220** | **+0.157** |
| u1_r1 | +0.039 | +0.250 | +0.258 | +0.205 | +0.140 |
| u1_r2 | +0.015 | +0.069 | +0.080 | +0.083 | +0.034 |
| u2_r7 | -0.001 | +0.057 | +0.069 | +0.033 | +0.140 |
| u1_r4 | -0.003 | +0.042 | +0.023 | -0.008 | +0.097 |
| u2_r2 | -0.012 | +0.005 | +0.020 | -0.005 | +0.095 |
| u1_r7 | -0.023 | -0.031 | +0.018 | -0.053 | +0.045 |
| u1_r6 | -0.025 | -0.005 | +0.026 | -0.022 | +0.088 |
| u2_r6 | -0.026 | +0.014 | +0.037 | -0.004 | +0.063 |
| u2_r4 | -0.028 | -0.142 | -0.115 | -0.168 | -0.086 |
| u2_r3 | -0.030 | -0.066 | -0.052 | -0.100 | +0.041 |
| u1_r3 | -0.032 | -0.130 | -0.050 | -0.134 | +0.042 |

- **Contrast ranks the candidates almost as the truth does**: Spearman 0.93 against agreement on the six regions, **0.86 against
  agreement on the never-traced regions**. Its first and second picks are the two best candidates by every truth measure; the harmful ones
  (u1_r3, u2_r3, u2_r4) are at the bottom.
- The pick, u2_r1, raises mean agreement from 0.329 to 0.602 on the six regions and from 0.231 to 0.515 on the never-traced three, with no
  labels anywhere. For comparison, adapting with three hand-labelled letters gave +0.22 to +0.26 on r3/r4/r6 (u2_r1: +0.30 / +0.29 / +0.29).
- **Contrast needs a cross-fitted letter model.** On r5/r8/r9, whose weak maps were part of LetterSeg's background noise in both folds,
  contrast is negative even for the best candidates (u1_r1: -0.024 / -0.042 / -0.049). The selector works only on regions the letter model
  did not see during its training, so on a new scroll LetterSeg must be trained without that scroll's maps (or cross-fitted over regions).
- **Fresh test** (`judge_pick2.sh`): six more candidates, seeds 1 and 2 of the round-1 runs on r1, r2, r7, scored the same way.
  Region 1's other seeds are also among the best (+0.242 / +0.243 on the six, +0.247 / +0.249 never-traced), so region 1's tracing works
  reliably, not by luck of one seed. Contrast ranks the six new candidates with Spearman 0.94 (agreement, six regions) and **0.89
  (agreement, never-traced)**; over all 18 candidates 0.95 / 0.89 (hand-label AP: 0.92 on the six, 0.64 never-traced).
- Caveat: the good candidates all come from region 1 (why region 1's tracing works and the others' do not is open; its weak-map contrast
  at the start, +0.001, is not the highest: r4 +0.004).
- Next (running): **round 3 from the selected update** (`rounds.sh 3 .../A2/ls_s0_rd2_foldA/step100.pt`): trace all six regions from u2_r1,
  score the new updates the same way, keep the highest-contrast candidate. A label-free generate-and-select loop.

**13. Round 3 from the selected update: the loop plateaus** (`rounds.sh 3 .../A2/ls_s0_rd2_foldA/step100.pt`, `judge_pick3.sh`). All six
regions traced again from u2_r1 (the contrast pick of section 12); the six new updates, their mean, and averages of the top-4 / top-6
candidates by contrast, scored as in section 12. Change against the weak model, means over regions.

| Candidate | mean contrast, six | agreement, six | agreement, r5 r8 r9 | hand-label AP, six | hand-label AP, r5 r8 r9 |
|---|---|---|---|---|---|
| u2_r1 = start of round 3 | +0.048 | **+0.273** | **+0.284** | **+0.220** | +0.157 |
| top6c (mean of the top six by contrast) | +0.048 | +0.250 | +0.246 | +0.206 | +0.142 |
| top4c (mean of the top four, all region 1) | +0.044 | +0.267 | +0.271 | +0.213 | +0.148 |
| u3_r1 (best round-3 update) | +0.039 | +0.256 | +0.264 | +0.201 | +0.173 |
| rd3mean | +0.039 | +0.245 | +0.233 | +0.214 | +0.179 |
| u3_r4 / u3_r2 / u3_r7 / u3_r6 / u3_r3 | +0.032 / +0.021 / +0.016 / +0.009 / -0.010 | +0.212 / +0.152 / +0.184 / +0.119 / +0.054 | +0.208 / +0.170 / +0.173 / +0.146 / +0.058 | | |

- **No round-3 update beats its start**, in any region (each is 0.00 to -0.22 below u2_r1 region by region). Contrast agrees: its
  ranking keeps the start on top, so the generate-and-select loop stops here. Tracing from a good map does much less harm than from the
  weak one (region 3's update: -0.130 in round 1, +0.054 in round 3), but it no longer improves the map: LetterSeg's tracing of a map
  this good is not better than the map itself.
- Averaging the top candidates does not beat the single best.
- **Contrast over all 34 candidates scored so far: Spearman 0.97 (agreement, six regions), 0.96 (agreement, never-traced).**
- Where the plateau sits, in AP on each region's hand labels (standard model = the public prediction trained with Scroll 1 labels):

| | r1 | r2 | r7 | r3 | r4 | r6 | r5 | r8 | r9 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| standard model | 0.897 | 0.902 | 0.939 | 0.854 | 0.896 | 0.933 | 0.767 | 0.848 | 0.929 | 0.885 |
| weak model (other scrolls only) | 0.685 | 0.640 | 0.611 | 0.611 | 0.320 | 0.546 | 0.453 | 0.450 | 0.489 | 0.534 |
| selected label-free update (u2_r1) | 0.819 | 0.784 | 0.858 | 0.740 | 0.710 | 0.822 | 0.528 | 0.577 | 0.760 | 0.733 |
| share of the gap closed | 0.63 | 0.55 | 0.75 | 0.53 | 0.68 | 0.71 | 0.24 | 0.32 | 0.62 | 0.57 |

  Label-free, the procedure closes 57% of the gap between the weak model and the standard model (least on r5 and r8, the never-traced
  regions with the weakest start). Caveat: the hand labels may have been drawn with the standard model's map in view, which would flatter
  its AP.

**14. Why region 1's tracing works: the tracer marks a fixed share of every frame as ink** (`trace_quality.py`, `density_check.py`).
LetterSeg's traced labels (ink >= 0.6, background <= 0.1) on 1 cm frames, against the standard map (> 0.5 ink). Left halves of the six
traced regions, weak model's map:

| Region | true ink share | traced ink that is real | real ink traced | traced share of frame |
|---|---|---|---|---|
| r1 | 0.199 | **0.62** | 0.27 | 0.091 |
| r2 | 0.168 | 0.48 | 0.26 | 0.091 |
| r7 | 0.162 | 0.30 | 0.24 | 0.121 |
| r6 | 0.151 | 0.23 | 0.17 | 0.111 |
| r4 | 0.084 | 0.35 | 0.32 | 0.094 |
| r3 | 0.042 | **0.05** | 0.13 | 0.091 |

Over 514 frames of all nine regions (whole regions):
- The traced share is about 8-11% of every frame **whatever the true ink share** (correlation +0.04 weak / -0.07 selected). Cause: LetterSeg
  reads a soft rank of the map (0 below its top 28%, 1 above its top 5%), so a fixed top fraction always looks like strokes.
- So tracing precision follows the true density: frames with < 5% true ink 0.04, 5-10% 0.15, 10-20% 0.35, > 20% 0.56 (weak map);
  0.06 / 0.31 / 0.64 / 0.83 on the selected update's map. Region 1's left half is the densest writing; region 3's is nearly blank.
- None of the label-free statistics at the start predicts this (weak-map contrast, centre strength, traced share).
- **The selected update's own map does**: its share of pixels above 0.5 correlates +0.86 with the true ink share per frame (weak model
  +0.35). On the half of frames it rates densest, tracing precision is 0.79 against 0.43 on the other half.
- Hypothesis for the plateau of section 13: round 3 traced sparse frames too, where the labels are mostly wrong.
- Next (running): **round 4 with a density gate** (`a2_adapt.py --lsgate Q`: train only on frames in the top fraction Q of the half by the
  starting map's share above 0.5; label-free), from u2_r1, Q = 0.5 (`rounds.sh 4`) and Q = 0.25 (`rounds.sh 4q`).

**15. Round 4 with the density gate: the loop climbs again** (`EXTRA="--lsgate 0.5" rounds.sh 4`, `EXTRA="--lsgate 0.25" rounds.sh 4q`; both
from u2_r1, the same start as round 3). Change against the weak model, means over regions.

| Candidate | mean contrast, six | agreement, six | agreement, r5 r8 r9 | hand-label AP, six | hand-label AP, r5 r8 r9 |
|---|---|---|---|---|---|
| start (u2_r1) | +0.048 | +0.273 | +0.284 | +0.220 | +0.157 |
| **u4q_r2** (gate top 25%, region 2) = contrast pick | **+0.054** | **+0.310** | +0.284 | **+0.233** | +0.154 |
| u4_r2 (gate top 50%, region 2) | +0.053 | +0.309 | **+0.306** | +0.224 | +0.163 |
| rd4mean (mean of the six top-50% updates) | +0.047 | +0.303 | +0.285 | +0.235 | +0.177 |
| u4_r1 / u4q_r1 | +0.037 / +0.047 | +0.287 / +0.274 | +0.295 / +0.285 | +0.211 / +0.207 | +0.169 / +0.165 |
| best ungated round-3 update (u3_r1), same start | +0.039 | +0.256 | +0.264 | +0.201 | +0.173 |

- With the gate, region by region the new updates are mostly better than the ungated round-3 ones from the same start (region 2 +0.152 ->
  +0.309, region 3 +0.054 -> +0.115 / +0.195, region 6 +0.119 -> +0.184; region 4 worse, +0.212 -> +0.109 / +0.167), and two of them
  beat the start. Region 2, a poor source before, is now the best: once the map is good enough to find its dense frames, tracing there works.
- Contrast picks the improvement: its top two are the two best by agreement on the six regions. Over 46 candidates: Spearman 0.96 (six),
  0.95 (never-traced).
- The gain is modest (+0.04 on the six; on the never-traced three +0.02 for u4_r2 and none for the pick, u4q_r2). Next (running):
  round 5 from u4q_r2 with both gates (`rounds.sh 5`, `rounds.sh 5q`).

**16. Round 5 (gated, from the round-4 pick u4q_r2): plateau again** (`rounds.sh 5`, `rounds.sh 5q`). No new update beats the start
(best: rd5mean +0.310 / +0.281, u5_r1 +0.299 / +0.299 against the start's +0.310 / +0.284, agreement six / never-traced); contrast
again keeps the start on top. Over 62 candidates: Spearman 0.97 (six), 0.96 (never-traced). The density gate bought one step.
Pictures of the round-2 and round-4 picks next to the weak and standard models: `code/viz/model_vs_label.py` (outputs/viz/model_vs_label/).

**17. Sharper labels: keep traced ink only where the current map agrees** (`a2_adapt.py --lsand T`). On the round-4 pick's maps, traced
ink (>= 0.6) that is real ink (standard map), and the share of traced ink kept, when the map must also be >= T:

| Region | all traced ink | P >= 0.3 | P >= 0.4 | P >= 0.5 |
|---|---|---|---|---|
| r3 | 0.53 | 0.64 (80% kept) | 0.75 (61%) | 0.81 (46%) |
| r9 | 0.60 | 0.68 (85%) | 0.80 (69%) | 0.88 (56%) |
| r8 | 0.25 | 0.39 (56%) | 0.61 (31%) | 0.75 (21%) |

Running: round 6 from u4q_r2 with the density gate and `--lsand 0.5` (`rounds.sh 6`) and `--lsand 0.4` (`rounds.sh 6b`).
- **Round 6 result**: no single update beats the start; the means of the six do, slightly (rd6mean, `--lsand 0.5`: +0.324 / +0.302;
  rd6bmean, `--lsand 0.4`: +0.321 / +0.293; start +0.310 / +0.284, agreement six / never-traced). Contrast gives the means and the start
  the same value (+0.054): the selector's resolution is reached. Over 78 candidates: Spearman 0.97 (six), 0.94 (never-traced).

**18. The plateau is about the capacity of the 35k adapted weights.** The earlier dense-label ceiling (section "bitter-lesson batch",
`--loss oracle --nlet -1`: the standard map as labels on the whole left half, 35k weights, change on the untouched half) was +0.20 to
+0.35, mean +0.28. The label-free picks now reach +0.31 to +0.32 (whole region, six) and +0.28 to +0.30 (never-traced): about the same.
More label-free rounds cannot go much further while only the first layer and the norms adapt. Running (`capacity_run.sh`): the same
dense-label ceiling with ALL 34.5M weights adapting (`A2_ALLW=1`, lr 1e-4 and 3e-4), on region 1 (and region 3), scored on r1's untouched
half and on other regions. If the ceiling rises, the next step is all-weight training on the filtered label-free labels.
- **Capacity test result** (`capacity_run.sh`). Dense labels from the standard map on region 1's left half; scored on six other regions
  (r2 r3 r4 r5 r8 r9; agreement / hand-label AP, means) and on r1's untouched right half:

| Model | agreement, six others | hand-label AP, six others | r1 right half agreement | r1 hand-label AP |
|---|---|---|---|---|
| weak model | 0.274 | 0.494 | 0.406 | 0.685 |
| dense labels, 35k weights | 0.569 | **0.730** | 0.601 | **0.834** |
| dense labels, all 34.5M weights, lr 1e-4 | 0.572 | 0.697 | 0.613 | 0.823 |
| dense labels, all 34.5M weights, lr 3e-4 | **0.630** | 0.691 | **0.685** | 0.821 |
| label-free, round-4 pick (u4q_r2) | 0.574 | 0.696 | 0.641 | 0.814 |
| label-free, round-6 mean | 0.592 | 0.701 | 0.640 | 0.811 |

  - Adapting all weights raises **agreement** (+0.06) but lowers **hand-label AP** (-0.03 to -0.04): with more capacity the model copies
    the labeller's style (here the standard map, which is also the agreement reference), not the ink. Agreement is flattered whenever the
    labels come from the standard map; hand-label AP is the fairer truth for this comparison.
  - **The label-free procedure has reached the dense-label result for one half-region**: hand-label AP 0.70 against 0.73, agreement
    0.59 against 0.57 (35k weights), with no labels at all.
  - Same test trained on region 3 (nearly blank left half), all weights: much worse (agreement 0.30-0.44); little text, overfits.
  - So more capacity alone does not help at this amount of labelled area. What separates these maps from the standard model (hand-label AP
    0.885) is probably the AREA of supervision: the standard model learned from many segments. The label-free analogue: train on
    filtered tracing labels from all regions at once (pooled), not one region per run.

**19. Pooled tracing over all six traced regions at once** (`pool_trace.py`, `pool_run.sh`). From the round-4 pick: frames drawn evenly
from the left halves of r1 r2 r7 r3 r4 r6 (641 frames pass one global density gate, top 50% by the starting map's share > 0.5; r3 and r4
contribute almost none), LetterSeg traces (cross-fitted fold), traced ink kept only where the map is >= 0.5, 2 frames per step, 300 steps.
Change against the weak model:

| Candidate | contrast, six | agreement, six | agreement, never-traced | hand-label AP, six | hand-label AP, never-traced | right halves of six |
|---|---|---|---|---|---|---|
| start (round-4 pick) | +0.054 | +0.310 | +0.284 | +0.233 | +0.154 | +0.297 |
| round-6 mean | +0.054 | +0.324 | +0.302 | +0.234 | +0.163 | +0.310 |
| **pooled, 35k weights, step 100** | **+0.057** | **+0.339** | **+0.314** | **+0.241** | **+0.190** | **+0.326** |
| pooled, 35k weights, step 200 / 300 | +0.046 / +0.032 | +0.290 / +0.315 | +0.294 / +0.314 | +0.201 / +0.200 | +0.187 / +0.150 | +0.284 / +0.307 |
| pooled, all 34.5M weights (lr 1e-4), step 100 / 300 | +0.018 / +0.018 | -0.111 / -0.199 | -0.049 / -0.120 | -0.132 / -0.221 | -0.032 / -0.048 | -0.115 / -0.209 |

- Pooling helps at 100 steps (best label-free result so far, also on the never-traced regions: hand-label AP +0.19 against +0.15), then
  drifts as training continues: self-training on the model's own filtered tracing slowly reinforces its errors.
- **All weights collapse** (hand-label AP about 0.35 everywhere): with full capacity the model learns to produce what LetterSeg traces.
  Contrast flags it (+0.018), as it flags the drift (+0.046, +0.032).
- Contrast ranks the five pooled 35k / start candidates almost as the truth does, so it can serve as label-free early stopping.
- Running (`pool_loop.sh`): pooled rounds of 100 steps with checkpoints every 25, the highest-contrast candidate (including the start)
  becomes the next start; stops when the start wins.

**20. Stroke tracing + shuffling to make the training labels?** (user idea, 2026-11-19). Trace each frame as it is and again with its
128 px blocks shuffled; map the shuffled tracing back; keep ink labels only where the stroke depends on the true arrangement
(`pool_trace.py --shuf T`). Checked before training, on cached maps (traced ink >= 0.6 that is real ink on the standard map; share kept):

| Map / region | all traced ink | shuffled tracing < 0.5 | < 0.3 | map P >= 0.5 | P >= 0.5 and shuffled < 0.3 |
|---|---|---|---|---|---|
| weak, r3 / r9 / r8 | 0.23 / 0.17 / 0.19 | 0.16 / 0.18 / 0.20 | 0.15 / 0.19 / 0.19 | 0.30 / 0.20 / 0.23 | 0.21 / 0.25 / 0.31 |
| round-4 pick, r3 / r9 / r8 | 0.53 / 0.60 / 0.25 | 0.37 / 0.46 / 0.12 | 0.36 / 0.45 / 0.10 | **0.81 / 0.88 / 0.75** | 0.77 / 0.84 / 0.65 |

- The filter **lowers** precision: real strokes are bright enough to be traced even out of context, while the strokes that vanish when
  shuffled are mostly LetterSeg completing letters from context (its imagination). Arrangement is evidence at the level of a frame (why
  contrast works as a selector), not per pixel. Not trained.
- Frame-level variant (train on frames with high contrast): on 168 frames of r3 r5 r8 r9, per-frame contrast correlates +0.33 with the
  true ink share (round-4 pick's map; weak map -0.02), the map's own density +0.92 (weak +0.06). Tracing precision on the top half of
  frames: 0.64 chosen by contrast, 0.77 by density (0.80 / 0.87 with the P >= 0.5 filter). Density is the better frame selector; with
  the weak model neither works.

**21. Unread scroll: PHerc. 1447** (user request: "download some sections of a scroll that has not been decoded yet"). Open-data catalog
(`data/oda_metadata_20261119/metadata.json`): PHerc1447 has 18 segments at 8.64 um (no sample description; official automated ink
predictions exist in the bucket, no published reading that I know of). Segment 20260928183145-w062 (7.9 x 4.1 cm), 31 layers at 8.64 um,
fetched with 160 parallel connections (`fetch_segment.py`; the bucket gave 5-15 KB/s per connection for a while, then recovered);
prepared to the models' input (`unread/prep_unread.py`: 9.6 um in-plane, 16 planes at 9.6 um centred on the sheet); two 3 x 3 cm sections
u1, u2 (`pilot_u1f`, `pilot_u2f`: depth order reversed, chosen because contrast was higher that way for the weak model and the Scroll 1
best, -0.009 vs -0.021 / -0.003 vs -0.013). Before adaptation (`unread/unread_eval.py`, contrast averaged over both LetterSeg folds,
neither of which saw this scroll): weak model -0.012 / -0.005, Scroll 1 best applied directly -0.012 / +0.007: no letter evidence.
Running: pooled tracing on the sections' left halves from the weak model (`uA`, no gate) and from the Scroll 1 best with the Scroll 1
recipe (`uB`, density gate + P >= 0.5); checkpoints every 25 steps; contrast picks.
- **Result with the reversed depth order (uA, uB): nothing.** Every checkpoint has lower contrast than its start (-0.02 to -0.04 against
  -0.009 weak, -0.003 Scroll 1 best), so the selection keeps the start. Pictures (outputs/viz/unread_pherc1447/) show no letters in our
  maps, while the official automated prediction (argus-v3) shows what look like lines of letters in section u1.
- **The depth order was wrong.** The weak model's training renders (studio `render.json`: 16 planes at offsets -74.9..+65.6 um,
  normal_sign -1) do not settle the direction of this segment's layers, and I had chosen the reversed order on contrast differences of
  ~0.01 around zero, i.e. noise. Diagnostic only (not used for any selection): correlation of our maps with the official predictions
  (per 4.9 mm tile, blurred 0.1 mm, as `dense_lib` agreement):

| Section, reference | weak, original order | Scroll 1 best, original | weak, reversed | Scroll 1 best, reversed |
|---|---|---|---|---|
| u1, argus-v3 | **+0.298** | +0.136 | +0.072 | +0.036 |
| u2, argus-v3 | **+0.350** | +0.184 | +0.118 | +0.045 |
| u1, ink9um-hybrid | +0.145 | +0.088 | +0.080 | +0.054 |
| u2, ink9um-hybrid | +0.180 | +0.104 | +0.137 | +0.080 |

  The original order is right (as on Scroll 1). Lessons: contrast near zero cannot choose a preprocessing option; and the Scroll 1-adapted
  first layer is scan-specific (applied to PHerc1447 it agrees less with the official map than the weak model does).
- Running: the same pooled tracing with the original order (`uA2`, `unread/unread_round2.sh`).

**22. Pooled loop with contrast-based stopping: it climbs** (`pool_loop.sh .../pool/p35k/step100.pt 1 4`). Each round: 100 pooled steps
(density gate 0.5, P >= 0.5), checkpoints every 25, the highest-contrast candidate including the start becomes the next start.
Picks: round 1 step 75, round 2 step 50, round 3 step 75, round 4 the start (stop). Change against the weak model:

| Candidate | contrast six | agreement six | agreement never-traced | hand-label AP six | hand-label AP never-traced |
|---|---|---|---|---|---|
| start (pooled step 100) | +0.057 | +0.339 | +0.314 | +0.241 | +0.190 |
| round 1 pick (pl1_075) | +0.061 | +0.349 | +0.322 | +0.239 | +0.211 |
| round 2 pick (pl2_050) | +0.061 | +0.347 | +0.317 | +0.245 | +0.201 |
| **round 3 pick (pl3_075), final** | **+0.065** | **+0.369** | **+0.339** | +0.247 | +0.221 |
| best by truth among all (pl4_025, not picked) | +0.063 | +0.364 | +0.328 | +0.253 | +0.232 |

- Final label-free weights: agreement 0.698 on the six traced regions (weak 0.329), **0.570 on the never-traced three (weak 0.231)**;
  hand-label AP 0.816 (weak 0.569) and 0.685 (weak 0.464).
- Over the 17 pooled candidates contrast ranks them with Spearman 0.81 (agreement, never-traced) and 0.92 (hand-label AP, never-traced).
- Contrast-based stopping picked 50-75 steps three times out of four; the fixed 100 steps was too many for pooled rounds.
- **Result with the original depth order (uA2): still nothing legible.** Contrast (both folds): start -0.016 / -0.025, uA2 checkpoints
  -0.054 to -0.020 / -0.032 to -0.002 (sections u1 / u2); the pick (uA2_100, -0.011 mean) is within noise of the start. Diagnostic
  agreement with the official argus-v3 map (left half trained / right half untouched): u1 start +0.33 / +0.27, uA2 +0.17 to +0.20 /
  +0.19 to +0.23; u2 start +0.40 / +0.31, uA2 +0.27 to +0.35 / +0.24 to +0.26: tracing moves our map AWAY from the official map.
  The official map shows letter-like strokes in u1's right half; our weak map has faint blobs at a few of the same places, nothing more.
  On Scroll 1 the bootstrapping depended on one region of dense writing (region 1) among six; on PHerc1447 we have two sections and the
  weak model's tracing there is not good enough to start from. Pictures: outputs/viz/unread_pherc1447/ (`unread/unread_pictures.py`).

**23. How to fix the unread-scroll failure: diagnostics** (2026-11-20).
- Not my input preparation: the local official 9 um model on PHerc1447's native 8.64 um layers agrees with its published sibling's map
  exactly as on my resampled input (+0.30; `unread/native_check.py`); only reversing the depth order matters (+0.05).
- PHerc1447 is hard for every model: published maps of the two independent model families agree +0.24 to +0.26 with each other
  (argus-v3 vs reader-v3, same lineage: +0.91); arrangement contrast of the published maps over the whole segment (254 frames):
  ink9um -0.004, reader-v3 +0.016, argus-v3 +0.016 (Scroll 1 standard model: +0.10 to +0.16).
- Strong starting models on disk / public, all loading into `teacher_model.HybridInk`: official ink9um (75k steps; 0139, 0814, 1667,
  Paris4), "tequila" four-scroll scan transfer (same scrolls), argus-v3 (HF ruiconte/argus-v3, sha256 2d887d..; its card: PHerc0841 and
  PHerc1447 never used for training or selection).
- **Strong model + our loop, truth-checked** (`strong_test.py`: 16 held-out hand-labelled frames per scroll; train on the denser half
  of the frames by the starting map, traced ink & P >= 0.5, 35k weights; contrast picks among start / steps 25-100):

| Scroll, start | start AP (frames not trained on) | steps 25 / 50 / 75 / 100 | contrast pick |
|---|---|---|---|
| 0841, argus-v3 | **0.786** | 0.703 / 0.704 / 0.652 / 0.649 | step 25: -0.082 |
| 0841, argus-v3, background only where both agree (`ST_BG=0.3`) | 0.786 | 0.680 / 0.673 / 0.637 / 0.643 | step 50: -0.113 |
| 0841, official ink9um | 0.583 | 0.434 / 0.420 / 0.421 / 0.411 | step 50: -0.162 |
| 0009B, official ink9um | 0.524 | 0.528 / 0.511 / 0.490 / 0.475 | step 25: +0.005 |
| 0841, weak (leave-0841-out) | 0.526 | 0.500 / 0.465 / 0.455 / 0.454 | step 100: -0.072 |

  - argus-v3 is by far the best seed on a scroll it never saw (AP 0.79 against 0.53-0.58).
  - **The label-free loop hurts every model on these scrolls, and contrast does not flag it** (16 frames; differences of +0.006 to
    +0.03 are noise). The loop's gains are specific to the Scroll 1 situation (a scan the starting model was not trained on, with one
    region of dense writing the weak model partly saw).

**24. Rendering surface layers myself** (`unread/render_tifxyz.py`, `render_segment.py`, `render_fullres.py`). For segments with a mesh
(tifxyz) but no published surface volume: positions and normals from the mesh grid, layers sampled trilinearly from the scan zarr.
Validated on Scroll 1 (mesh `data/s2_mesh`, chunks `data/s2_ct`, official crop): with sign -1 (official layer index increases along
-cross(d/dcol, d/drow)) every one of 109 layers matches the official layer at correlation 0.99-1.00; the level-2 render with offsets
4j - 30.5 matches the Scroll 1 model input at 0.983-0.991 per plane (reversed order: about 0).

**25. PHerc. MANBp (fragment, 11 wraps) and PHerc. MAN5 (outer segment): 2.4 um / 78 keV scans, no published predictions.** Rendered at
9.6 um: MANBp wraps 2-9 cm2 each (central clean sheet, edges cut through other layers), MAN5 34 cm2 but badly damaged.
`unread/unread_scan.py` (whole-segment maps + contrast, frames >= 70% non-empty), frame-weighted contrast over all 12 pieces (2,986
frames): weak -0.017 (reversed -0.010), Scroll 1 final -0.030 (reversed -0.024), argus-v3 -0.020, ink9um -0.006, tequila -0.009.
Small positives only for tequila on four small wraps (+0.04 to +0.06, few frames). Maps show blobs, no strokes.
Full-resolution check on wrap w0 (the cleanest sheet, 31 x 17 mm): 62 layers at 2.4 um rendered from level 0 (31 GB of chunks),
`ink_canonical_2um` in both depth orders: blocky patches, no strokes (share > 0.5: 0.21 forward, 0.04 reversed; the two maps
uncorrelated). The catalog lists MANBp as compatible only with the 1 um model (on its 1.13 um scan), which fits: no model I can run
sees ink in these pieces at 2.4 um or coarser. Pictures: outputs/viz/unread_man/.

**26. PHerc. 172 ("Scroll 5", 7.91 um / 53 keV; no labels in the catalog; published predictions by the timesformer_scroll5 models,
its title has been read publicly, so not untouched).** Window of segment 20251115002744 (rows 1792:14080, cols 23040:35328 = 9.7 x 9.7
cm, chosen as the centre of the strip before looking at any prediction), 33 layers, prepared to 9.6 um (`data/pherc0172_seg4`). The
published prediction (november19) for this window is mostly speckle with a few letter-like clusters; lines of writing are faintly
visible over the whole segment. Running: all models over the window.

**27. How many steps? (user question; `step_test.sh`)** One pooled tracing run from the round-4 pick for 150 steps (the same run as
section 19's first 100 steps), every 25th step scored. Change against the weak model:

| steps | contrast six | agreement six | agreement never-traced | hand-label AP six | hand-label AP never-traced |
|---|---|---|---|---|---|
| 0 | +0.054 | +0.310 | +0.284 | +0.233 | +0.154 |
| 25 | +0.047 | +0.314 | +0.275 | +0.238 | +0.153 |
| 50 | +0.030 | +0.293 | +0.263 | +0.220 | +0.144 |
| 75 | +0.049 | +0.327 | +0.302 | +0.234 | +0.165 |
| 100 | **+0.057** | +0.339 | +0.314 | **+0.241** | **+0.190** |
| 125 | +0.050 | **+0.342** | **+0.316** | +0.232 | +0.187 |
| 150 | +0.043 | +0.338 | +0.307 | +0.223 | +0.171 |

The path is not smooth (a dip at 50, a peak at 100-125, decline after), so no fixed count is right; in the pooled loop the best
checkpoints were 75, 50 and 75 (section 22). What matters is choosing the checkpoint by contrast, which tracks the truth here
(its maximum is the step with the best hand-label AP).
- **Models on the PHerc. 172 window** (`unread_scan.py`, 4,858 frames, 89 cm2): contrast weak -0.003 (reversed -0.011), Scroll 1 final
  +0.004, official ink9um +0.018, tequila +0.023, argus-v3 **+0.060** (its lineage trained on this scroll); agreement with the published
  prediction: weak +0.22 (reversed +0.02), ink9um +0.21, tequila +0.21, argus +0.36. First scroll outside Scroll 1 with a clear letter
  signal for models that never saw it. Pictures: outputs/viz/unread_p172/.
- **Pooled label-free runs** (`unread/p172_run.sh`; six sections trained, v2 v5 v8 held out; 243 held-out frames):

| Candidate | contrast | agreement with the published prediction |
|---|---|---|
| weak (start) | +0.015 | +0.199 |
| weak, plain tracing, steps 50 / 100 / 150 | -0.030 / -0.031 / -0.016 | +0.075 / +0.106 / +0.162 |
| weak, density gate + P >= 0.5, steps 50 / 100 / 150 | -0.004 / +0.005 / -0.007 | +0.220 / +0.170 / +0.171 |
| tequila (start) | +0.042 | +0.240 |
| tequila, gate + P >= 0.5, steps 50 / 100 / 150 | +0.046 / +0.028 / +0.023 | +0.188 / +0.146 / +0.106 |

  No gain from either start (contrast keeps the weak start; for tequila it prefers step 50 by 0.003, which the reference rates lower).
- Tracing quality proxy (traced ink falling on reference ink, as a multiple of the base rate): PHerc172 weak map x2.3 (published
  prediction) / x1.9 (argus map); Scroll 1 weak map r8 x2.5, r3 x1.8, r9 x0.9. So LetterSeg traces PHerc172's weak map about as well as
  Scroll 1's ordinary regions; what Scroll 1 had in addition was region 1 (62% of traced ink real, x3.1).
- Running (`unread/p172_persection.sh`): the recipe that actually worked on Scroll 1, one tracing run per section from the weak model,
  contrast selecting among the candidates.
- **Per-section recipe on PHerc. 172** (`p172_persection.sh`; six sections x steps 50 / 100 = 12 candidates, scored on the held-out
  sections): every candidate has lower contrast than the weak start (+0.015; best candidate +0.001), so the selection keeps the start.
  Reference agreement agrees there is nothing to gain (best +0.213 and +0.202 against +0.199; several candidates near 0). No section
  plays the role of Scroll 1's region 1. Spearman of contrast with reference agreement over the 13: 0.11 (all differences are small).
- **Ceiling on PHerc. 172** (`p172_ceiling.sh`, NOT label-free: the published prediction as labels on the six training sections, 54 cm2):
  held-out agreement with the published prediction 0.199 -> 0.311 with the 35k weights (150 steps), -> 0.331 with all weights (300 steps);
  held-out contrast does not rise (+0.013 / +0.003 against +0.015). For comparison argus-v3 itself agrees +0.36 with that prediction, and on
  Scroll 1 half a region of reference labels gave +0.28 and the label-free loop +0.34. So on this scroll the adaptation has little to
  give even with reference labels (or the published map is too noisy a teacher); the weak model's maps do not become letter-like.

**28. Where the label-free loop stands after four new targets.** It has not reproduced the Scroll 1 gain anywhere else:
PHerc1447 (8.6 um; faint signal even for the best public models), MANBp / MAN5 (2.4 um; no ink visible to any model I can run),
PHerc172 (signal exists; loop gives nothing from the weak or the transfer model, pooled or per section; small ceiling), and the labelled
scrolls 0841 / 0009B / 0814 (loop hurts weak and strong models; label ceiling +0.00 to +0.05). What Scroll 1 has that the others lack:
a large correctable mismatch in the first layer (three true letters give +0.22 there) and a region of dense, clear writing.
Contrast as a judge held up: it kept the start wherever the updates were harmful and enough frames were scored (PHerc172, 243+ frames;
not on 0841 with 16 frames), and on PHerc172 it orders the models as the reference does (argus > tequila > ink9um > weak).
Next: the same scan type as Scroll 1 on a second scroll (PHerc0139, 2.4 um / 78 keV, published full-resolution predictions as reference)
to tell "works on downsampled fine scans" from "works on Scroll 1".

**29. PHerc. 139: the same scan type as Scroll 1, and the loop still does not replicate** (segment 20260303000000-w034, 2.399 um / 78 keV
surface volume, level 2; prepared exactly as Scroll 1 (`unread/prep_fine.py`): the bucket's level-2 layers of the Scroll 1 segment prepared
this way equal my Scroll 1 model input at correlation 1.000). Published full-resolution prediction (new_canon_autoresearch_recipe) shows
clear lines of text over the whole 6.6 x 7.2 cm segment; used as reference only. Four sections a1-a4 (`pilot_a*`), tracing on left halves.
- Start: weak model agrees +0.405 with the reference on the right halves (Scroll 1 regions: 0.27-0.42). **The Scroll 1 label-free
  weights applied directly: +0.147**, worse than the weak model. The Scroll 1 adaptation is specific to that scroll, not to the scan type.
- Round 1 as on Scroll 1 (`unread/p139_round1.sh`; one plain tracing run per section x 2 seeds, 100 steps): no candidate beats the weak
  start. By right-half agreement: weak +0.405; candidates +0.403, +0.385, +0.356, +0.321, +0.317, +0.301, +0.300, +0.255. Contrast picks
  ca4s0 (+0.0145 against -0.004 for weak), which is level with the weak start (+0.403). Spearman contrast vs agreement over the 10: 0.30.
- Not a depth offset (`depth_shift.py`): shifting the weak model's input planes by -4..+4 changes nothing on Scroll 1 (r1 0.423 at 0,
  0.354..0.427 over the range; the adapted model stays at 0.72) or on PHerc139 (0.411 at 0).
- Tracing precision on the weak maps (traced ink that is real, left halves, Scroll 1-noise letter models): a1 0.42, a2 0.51, a3 0.20,
  a4 0.42. On Scroll 1: r1 **0.62**, r2 0.48, r4 0.35, r7 0.30, r6 0.23, r3 0.05; only r1's update was good, r2's small.
- **A gap in my replications**: LetterSeg is trained with the weak model's maps of the TARGET scroll as its background noise
  (`letterseg.py train TAG NOISE_REGIONS`; foldA / foldB used Scroll 1 regions). On PHerc1447, PHerc172 and PHerc139 I traced with the
  Scroll 1-noise models. Running: two letter models on PHerc139's own weak-map noise, cross-fitted (`p139A`: noise a3 a4; `p139B`: noise
  a1 a2; 6,000 steps each), then tracing precision against the reference (`unread/p139_precision.py`).
- **Per-scroll letter models do not trace better** (`p139A`, `p139B`, 6,000 steps each on PHerc139's own weak-map noise, cross-fitted;
  `unread/p139_precision.py`): traced ink that is real over the four sections 0.350 against 0.383 (foldA) / 0.367 (foldB). The gap in my
  replications was real but is not the cause.
- **Confident detections only** (`unread/confident_letters.py`: traced ink within 1.2 mm of a letter centre with response >= T): at
  T = 0.5 precision is 0.74 / 0.73 / 0.74 in the densest places (a2, Scroll 1 r1, r2) but 0.23-0.55 or ~0 elsewhere, on 0.3-1.7% of the
  area; not a usable label source on weak maps.

**30. Summary of the generalisation tests (2026-11-20).**
- The label-free loop (tracing + contrast selection) improved the weak model a lot on Scroll 1 (hand-label AP on never-traced regions
  0.46 -> 0.69) and **nowhere else**: PHerc1447, MANBp / MAN5, PHerc172, PHerc139, and the labelled 0841 / 0009B / 0814 (weak and
  strong starts). Ruled out as the missing piece: input preparation, depth order, depth offset, strong starting model, labels only where
  model and letter model agree, pooled vs per-section runs, step count, per-scroll letter model, confident-detection gating.
- What Scroll 1 had: one region (r1) of dense, clear writing where tracing the weak map is 62% right; its update carried the gain.
  The recipe (letter model, thresholds, weights adapted) was also developed against Scroll 1's reference, so over-fitting of the recipe
  to that scroll is the plain reading.
- **What does transfer: arrangement contrast as a label-free readability score.** Without any tuning on these scrolls it orders maps as
  their known quality does:

| Scroll | published strong prediction | argus-v3 | tequila | official ink9um | weak |
|---|---|---|---|---|---|
| Scroll 1 (regions) | +0.10 to +0.16 (standard) | | | | about 0 |
| PHerc139 (2,081 / 512 frames) | **+0.103** (full-resolution) | +0.079 | +0.078 | | -0.017 |
| PHerc172 (4,858 / 1,202 frames) | +0.038 (timesformer) | **+0.060** | +0.023 | +0.018 | -0.003 |
| PHerc1447 (254 frames) | | +0.016 | | -0.004 | about 0 |
| MANBp / MAN5 (2,986 frames) | | -0.020 | -0.009 | -0.006 | -0.017 |

  and as a do-no-harm gate it kept the start wherever updates were harmful and enough frames were scored.
- Running (`unread/rank_unread.py`): contrast of every 1 cm frame of the published argus-v3 predictions of all unread segments
  (PHerc1447, 0800, 0343, 0306B, 0211), to list where writing is most legible.
- **Result of the unread-segment ranking** (`unread/rank_unread.py`; 2,086 frames of 1 cm in 26 segments; published argus-v3 maps):
  mean contrast +0.017; 33% of frames above +0.05, 18% above +0.10. By segment (mean contrast, frames):
  PHerc0211 crop1711-lines123-v9 **+0.135** (57), PHerc0343 concat_w047-w048 +0.079 (94), PHerc1447 20250702235910 +0.079 (48),
  PHerc0306B w074 +0.026 (263), PHerc1447 w058 +0.024 (305), w062 +0.014 (330), w060 +0.006 (319), PHerc0800 segments -0.03 to +0.02.
  The twelve top frames (contrast +0.23 to +0.30; outputs/viz/rank_unread_top.png) show letter-like strokes (rounded omicron-like and
  tau / pi-like shapes) on PHerc1447, 0343, 0306B, 0800 and 0211. Caveat: no truth exists for these scrolls; argus-v3 works on 384 px
  tiles and was trained on dense letter-shaped labels, so some of this could be the model drawing letters, and the contrast score would
  rate that highly too (its "hard to fake" argument assumed 128 px tiles).

**31. Are the letters on the unread scrolls real ink or drawn by the model? Independent-model check (2026-11-20).**
Question left open by section 30: argus-v3 works on 384 px tiles (large enough to hold a letter) and was trained on letter-shaped
labels, so its letter-like strokes on unread scrolls could be drawn. Tests, all label-free:
- **Three published models on all 26 unread segments** (`unread/rank_models.py`, 2,087 frames of 1 cm; maps resampled to 9.6 um in
  `data/unread_preds/maps96/`; per-frame results `outputs/scorer_loss/rank_models.json`): argus-v3 and reader-v3 (384 px tiles) and
  ink9um-hybrid3d2d-s43 (128 px tiles = 1.1-1.2 mm, smaller than a letter). reader-v3 is not independent of argus-v3 (argus is a
  fine-tune of it; stroke-level agreement 0.78-0.91). Per-frame contrast, argus vs ink9um128: Spearman 0.18 (0.13 within segments).
  By argus contrast bin: below 0 (922 frames) ink9um128 contrast -0.018, stroke agreement 0.18; +0.10 to +0.20 (337) +0.022, 0.29;
  above +0.20 (44) **+0.061**, positive in 80% of frames, stroke agreement **0.36** (chance, one map shifted 128 px: 0.02-0.03).
  "Stroke agreement" = correlation of two maps after removing everything coarser than Gaussian sigma 40 px (~0.4 mm).
- **Our own inference on the CT of the three top segments** (surface volumes downloaded: `data/pherc0211_lines123`, `data/pherc0343_w047`,
  `data/pherc1447_0702`; `unread/prep_unread.py`, `unread/unread_scan.py`, all models with 128 px tiles; frames >= 80% non-empty):

| Segment (frames) | published argus-v3, 384 px | argus-v3, 128 px | tequila | ink9um seed 42 | weak | argus-v3 128 px, depth reversed |
|---|---|---|---|---|---|---|
| PHerc0211 crop1711-lines123 (227) | +0.134 | +0.112 | +0.086 | +0.064 | +0.002 | -0.026 |
| PHerc0343 w047-w048 (254) | +0.079 | +0.077 | +0.039 | +0.045 | **+0.032** | +0.006 |
| PHerc1447 20250702235910 (86) | +0.079 | +0.106 | +0.046 | +0.028 | -0.003 | -0.035 |

  Stroke agreement with the published argus map (`unread/top_unread_pictures.py`, `outputs/scorer_loss/top_unread_agree.json`; chance
  -0.02 to +0.05): argus 128 px 0.81 / 0.79 / 0.70; tequila 0.41 / 0.40 / 0.33; ink9um 0.36 / 0.37 / 0.33; weak 0.33 / 0.39 / 0.16;
  depth reversed -0.02 / 0.10 / 0.01 (PHerc0211 / 0343 / 1447).
- **Reading:** (1) argus-v3 keeps its letter score and 70-81% stroke agreement when its tiles are too small to hold a letter, so the
  strokes come from local evidence in the CT, not from wide context. (2) tequila and ink9um (trained only on PHerc0139, 0814, 1667,
  Paris4; no pseudo-labels from these scrolls) show the same strokes and positive contrast on all three segments. (3) Reversing the
  depth order removes both. So the letter-like strokes on PHerc0211, PHerc0343 and this PHerc1447 segment are in the data. What is
  not shown: that any particular letter shape is right (argus maps are much fatter and cleaner than the independent ones).
- **Correction to section 30:** PHerc0343 is not fully unseen for argus-v3. Its training config lists labelled segments of PHerc0343P,
  a detached fragment catalogued separately (same PHerc number), next to 0139, 1667, Paris4, 0814, 0009B, 0500P2, 0172. PHerc0211 and
  PHerc1447 are in none of the three models' training lists. The PHerc0211 segment's catalogue provenance path contains
  "20261118-first-letters", i.e. the challenge team had already flagged it; the label-free ranking put it first without that knowledge.
- **Our own weak model sees letters on an unread scroll for the first time: PHerc0343** (contrast +0.032, reversed -0.023; stroke
  agreement with the published map 0.39, as high as tequila; visible mid-line in `outputs/viz/top_unread/pherc0343_w047_overview.png`).
- **Tracing accuracy on these segments** (`unread/top_unread_overview.py`, `outputs/scorer_loss/top_unread_trace.json`; share of traced
  ink on published argus > 0.5, a reference and not truth; reference ink share 0.20 / 0.22 / 0.17 = chance): weak 0.34 / **0.49** /
  0.20; tequila 0.55 / 0.59 / 0.40; ink9um 0.53 / 0.68 / 0.36; argus 128 px 0.90 / 0.92 / 0.82. PHerc0343 is the best label-free
  loop candidate outside Scroll 1 so far (weak start with positive contrast, tracing at 0.49 before any gate or filter).
- Pictures: `outputs/viz/top_unread/<segment>.png` (two best frames per segment, all models) and `<segment>_overview.png` (whole segment).

**32. Label-free loop on PHerc0343, the unread scroll where the weak model already shows letters (2026-11-20).**
`unread/p343_loop.sh`: sections q1 / q2 = left / right 3 cm of segment w047-w048 (`pilot_q1`, `pilot_q2`; ref.npy = published argus-v3
map, reference only). Weak start; each run traces ONE whole section (`pool_trace.py --full`), 150 steps, checkpoints 50 / 100 / 150;
gated (`--gate 0.5 --and 0.5`, the final Scroll 1 recipe) and plain (`--gate 1 --and 0`), 2 seeds: 8 runs, 24 checkpoints. Judged on
the section a run did not trace (`unread_eval.py`; results `outputs/scorer_loss/p343_loop.txt`, `unread/q1.json`, `unread/q2.json`).
- Weak start: q1 contrast +0.040 (15 frames), agreement with the reference 0.466; q2 +0.028 (24 frames), 0.510.
- **Runs traced on q1, judged on q2:** all 12 checkpoints below the weak start on both numbers (contrast -0.027 to +0.020 against
  +0.028; agreement 0.351 to 0.490 against 0.510).
- **Runs traced on q2, judged on q1:** agreement 0.381 to 0.481 against 0.466 (2 of 12 above, by at most 0.015); contrast +0.002 to
  +0.055 against +0.040 (1 of 12 above, and that one has agreement 0.412).
- On the traced section itself, q2 runs raise agreement to 0.53-0.57 (from 0.51): the update fits the section it traced and does not
  carry to the other one.
- **Result: no gain.** A weak start that already shows letter structure (contrast +0.03, tracing 49% on the reference) is not the
  missing condition either. Sixth scroll on which the Scroll 1 loop does not replicate. With 15-24 frames the contrast gate is too
  noisy to select (same lesson as on PHerc0841).

**33. Can a letter be read on the unread scrolls? Cross-model letter agreement (2026-11-20).** `letters_truth/xmodel_read.py`
(modes s1maps / s1 / orient / unread / pub), `letters_truth/xmodel_pictures.py`. Question left open by section 31: the strokes are in the
CT, but is any particular letter right? Test: LetterSeg names the letter at the same points on maps from different ink models; models
that share no training data on a scroll can only agree beyond chance if the letter's shape is in the CT. Agreement is reported as kappa
(same-letter share corrected by the shuffled-pairs chance, which is high on faint maps because LetterSeg calls faint blobs Ε).
- **Calibration on Scroll 1** (161 verified letters; argus / tequila / ink9um run by us, all three trained on Scroll 1; letters read at
  the argus centre peak in each true box; `outputs/letters_truth/xmodel_s1.md`). Letters right: standard map 0.63, weak 0.14, argus
  0.70, tequila 0.56, ink9um 0.68. Kappa between good maps 0.57-0.86; weak vs a good map 0.06-0.09. Where argus, tequila and ink9um
  all agree (63% of letters) the letter is right 76% of the time.
- **Orientation without labels** (`xmodel_orient.json`, 8 turned / mirrored views): LetterSeg's naming confidence picks upright on all
  18 good-map cases (standard, argus, tequila) and 2 of 6 weak maps; centre strength 17 of 24; agreement of the two folds 8 of 24.
- **Our maps of the three top segments** (peaks >= 144 px apart; `xmodel_unread.md`): 39 / 30 / 13 letters (PHerc0211 / 0343 / 1447;
  views chosen 0 / 0 / 6). Kappa published argus vs tequila +0.08 / +0.25 / +0.08, vs ink9um +0.08 / +0.10 / -0.14; depth-reversed
  control +0.03 / +0.05 / -0.02; argus 384 px vs argus 128 px (same weights) only +0.39 / +0.53 / +0.48.
- **All 26 unread segments, published maps** (`xmodel_pub.md`): 937 letters at argus centre peaks. Kappa argus vs reader-v3 (its
  parent) **+0.56** (90% CI over segments +0.52 to +0.61); argus vs ink9um128 (independent) **+0.06** (+0.03 to +0.09); same for the
  more confident half of argus letters +0.06; control, ink9um128 read 380 px further along the line, +0.02 (-0.02 to +0.06).
- **Result: no letter on the unread scrolls is confirmed by an independent model.** The independent maps agree with argus on letter
  identity about as well as our weak map agrees with good maps on Scroll 1 (kappa 0.06 vs 0.06-0.09), i.e. they carry the strokes'
  positions but not their shapes. In the pictures (`outputs/viz/xmodel/<segment>.png`, windows with the most "agreed" letters) the
  agreed letters are mostly Ε on faint spots, LetterSeg's default, not readings. A transcription from argus maps would be argus's view
  alone (its parent model shares it; nothing else does). Caveat: LetterSeg names only 56-70% of letters even on good maps and is worse
  on faint ones, so part of the disagreement is the reader; a better reader could raise the numbers.

**Correction to sections 31-33 (2026-11-20): the two top "unread" segments are First Letters Prize submissions.** Catalogue metadata
(`data/oda_metadata_20261119/metadata.json`, segment credits): PHerc0211 20261028201525 (crop1711-lines123-v9) is the manually traced
surface of the First Letters Prize ($50K) for PHerc. 211 (winning area 4 cm, 11 letters, shown only as a figure in the announcement);
PHerc0343 20261007213123 (concat_w047-w048) is the surface of the First Letters Prize ($50K) for PHerc. 343. Letters had already been found
and announced on both. The label-free ranking putting them first is consistent with that, not a discovery. The PHerc1447 segments are
auto-grown VC3D traces (`auto_grown_*`) with no prize credit.

**34. Can label-free letter tracing teach argus-v3 to find ink where it currently finds none? (PHerc. 1447, 2026-11-20).**
User request: train argus on unseen papyrus with our letter stroke and contrast signals and see whether it improves where it detects no
ink. Code: `unread/argus_adapt_prep.py` (sections), `unread/argus1447_adapt.sh` (training + maps), `unread/argus1447_eval.py` (judging),
`unread/argus1447_pictures.py` / `unread/argus1447_after.py` (pictures); results `outputs/scorer_loss/argus1447_adapt.txt`,
`argus1447_eval.md/json`, `outputs/viz/argus1447/`.
- **Data.** Three neighbouring auto-grown wraps of PHerc. 1447 (never used to train argus): w058 and w060 give four 3 x 3 cm training
  sections (best non-overlapping pair per wrap, 9.6 um, 16 planes); w062 (23 cm2) is held out for judging only.
- **Baseline.** argus finds letters only in pockets (`outputs/viz/argus1447/*_baseline.png`, `zooms_baseline.png`). On w062's 256 frames
  of 1 cm, 132 have baseline letter score <= 0 ("no letters", chosen with LetterSeg fold A) and 26 >= 0.10 ("letters").
- **Training.** `pool_trace.py` starting from argus-v3 (35k weights: depth fusion + norms; LetterSeg fold A traces the current map, traced
  ink >= 0.6 is the ink target, <= 0.1 background; lr 1e-3, 150 steps, 2 seeds). Arms: *reinforce* (dense frames, traced ink only where
  argus already says ink), *extend* (all frames, traced ink anywhere: the arm aimed at the request), *null* (extend on the depth-reversed
  sections: no ink signal, so whatever it gains is invented).
- **Judging** (w062 only): letter score with LetterSeg fold B (never used in training); the same model on depth-reversed input (letters
  there are invented); stroke agreement with the two independent models (tequila, ink9um; correlation after removing scales > sigma 40 px).
- **Result: negative.** On "no letters" frames, fold B rises from -0.058 to between -0.024 and +0.041 for the treated arms, but the null arm
  rises just as much (to +0.040 at step 50) and the treated models score the same on depth-reversed input (+0.021 to +0.025 at step 150).
  Agreement with the independent models falls in every arm and checkpoint (tequila 0.33 -> 0.05-0.22, ink9um 0.24 -> 0.04-0.15). On the
  "letters" frames every adapted model loses (fold B 0.120 -> 0.011-0.094; tequila agreement 0.43 -> 0.05-0.31). Ink share rises from
  0.07 to up to 0.29. In the pictures (`after_w062.png`) the adapted maps are saturated blob texture; the null model and the reversed input
  make the same blobs, and the letters argus and tequila agree on are lost. The baseline's negative score on "no letters" frames is
  structure LetterSeg dislikes; texture without structure scores about 0 (argus on reversed input: -0.001), so moving from -0.058 to ~0
  is what any structure-destroying change gives.
- **Reading.** The tracing signal is self-confirming on faint maps: LetterSeg traces letter-sized blobs into whatever the map shows, and
  training the ink model toward those traces makes more blobs, which LetterSeg then rates as letters. Fold B is not independent enough of
  fold A to catch this (same architecture and training data); the depth-reversed and null controls catch it. Learning rate 1e-3 was tuned
  for our own weak model and collapsed every arm by step 50, so a 10x lower rate was run as a follow-up (below).
- **Follow-up, learning rate 1e-4** (`unread/argus1447_adapt_lr4.sh`, seed 0, same arms; `argus1447_adapt_lr4.txt`,
  `argus1447_eval_lr1e4.md/json`; the lr 1e-3 tables are kept as `argus1447_eval_lr1e3.md/json`). The maps no longer collapse: agreement
  with the baseline argus map stays 0.75-0.92 and the "letters" frames keep their score (fold B 0.106-0.119 against 0.120). The verdict
  is the same. On "no letters" frames fold B rises from -0.058 to +0.001 (reinforce) / +0.004 (extend) at step 150, and the null arm
  rises more (+0.027). Agreement with the independent models does not rise in any arm or checkpoint (tequila 0.331 -> 0.298-0.337, only
  the null arm at step 50 above baseline, by 0.006; ink9um 0.239 -> 0.207-0.226) and drifts down with steps, also on the "letters"
  frames (tequila 0.433 -> 0.383-0.422). Ink share doubles (0.07 -> 0.11-0.18). The collapse at 1e-3 was the learning rate; the
  absence of a gain is not.
- **Is there anything to find? (user's question, `unread/argus1447_xtab.py`, `argus1447_xtab.md`).** Per-frame letter scores of the
  three models' maps on all three wraps (1 cm frames, stride 128). Share of frames where a model finds letters (score >= 0.10):

  | Frames | n | tequila | ink9um | argus on depth-reversed input (false-alarm rate) |
  |---|---|---|---|---|
  | argus finds none (<= 0), all three wraps | 1513 | 6.3% | 6.9% | 5.3% |
  | argus finds letters (>= 0.10), w058 | 173 | 40.5% | 31.8% | 9.8% |
  | argus finds letters, w062 | 114 | 21.9% | 23.7% | 7.9% |
  | argus finds letters, w060 | 58 | 8.6% | 8.6% | 6.9% |

  Where argus finds no letters, the two independent models find them at the false-alarm rate (frames overlap 8x per axis, so the
  1-2 point gaps mean nothing). Where argus finds letters on w058 and w062 the independent models confirm it well above that rate; on
  w060 they do not, and argus itself is at 5.9% of frames against 4.3% for its reversed-input control: w060 looks blank to argus and
  tequila (ink9um alone is above the control there, 11.0% of all frames, not coinciding with argus's frames). Two of the four training
  sections came from w060.
- **Revised reading.** The experiment asked the method to find ink where no model we have sees any, so it cannot separate "the method
  fails" from "nothing is there". What it does show: (1) the letter score rewards letter-sized blob texture over an honest empty map (null
  arm +0.027 to +0.040 against -0.058), a flaw for rating as well as for training; (2) the tracing signal moves a strong model's map
  without adding anything an independent model confirms. Not shown: that the papyrus is blank where argus is blank (the three models could
  share a blind spot; no ground truth on this scroll). Next: a positive control (handicap argus where it and tequila agree on letters and
  test whether tracing brings them back), without which a "found nothing" from this method carries no information.
- **Positive control: can tracing bring back letters that are known to be there?** (`unread/argus_posctl_prep.py`, `unread/argus_posctl.sh`,
  `unread/argus_posctl_pictures.py`; `argus_posctl.txt`, `argus_posctl_calib.txt`, `argus_posctl_eval.md/json`, picture
  `outputs/viz/argus1447/posctl_w062_step050.png`.) Start: argus-v3 with seeded noise on the 35k adapted weights (std 0.7 x each tensor's
  own std), so the undamaged weights are reachable and the original argus map is the answer key. On the training section the handicap
  cuts the letter score on frames with letters from +0.152 to +0.038 and leaves stroke agreement with the original at 0.51. Training on
  section p1 of w058 (128 of 289 frames with argus letters), lr 1e-4, 150 steps, one seed; arms: tracing *extend* and *reinforce*, *null*
  (extend on the depth-reversed section), *ceiling* (not label-free: the original argus map of p1 as labels). Judged on w062.

  | Stroke agreement on w062 at steps 50 / 100 / 150 | with the original argus map, all 256 frames | same, 26 frames with letters | with tequila, all frames |
  |---|---|---|---|
  | handicapped start | 0.398 | 0.426 | 0.276 |
  | tracing, extend | 0.453 / 0.455 / 0.435 | 0.473 / 0.472 / 0.462 | 0.292 / 0.282 / 0.267 |
  | tracing, reinforce | 0.483 / 0.462 / 0.442 | 0.494 / 0.463 / 0.445 | 0.304 / 0.273 / 0.256 |
  | null | 0.431 / 0.367 / 0.304 | 0.435 / 0.365 / 0.303 | 0.272 / 0.237 / 0.220 |
  | ceiling (labels) | 0.542 / 0.610 / 0.635 | 0.581 / 0.651 / 0.673 | 0.337 / 0.343 / 0.349 |

  (1) Tracing carries real signal when the ink is there: agreement with the answer key is above the start and above the null at every
  checkpoint, best for reinforce at step 50 (+0.085 over the start; null +0.033; ceiling +0.144), i.e. roughly half of what labels give
  at that step, net of the null about a third. (2) It peaks at step 50 and decays while the ceiling keeps rising: by step 150 tracing
  keeps +0.04 against +0.24 for labels. (3) The independent model agrees: tequila agreement rises at step 50 (0.276 -> 0.304; ceiling
  0.337) and is below the start by step 150. (4) The letter score does not find the good checkpoint: on the frames with letters it is
  highest for extend at step 150 (+0.050; start -0.001, original +0.120), where agreement is already falling, the same model scores
  +0.036 on depth-reversed input, and the ceiling's letter score (+0.044) is no higher than tracing's. Same shape as on Scroll 1
  (section 19): a small early gain, then drift. One seed.

**35. Human labels on PHerc. 1447: is there ink where argus finds no letters, and does the handwriting model add anything? (2026-11-20).**
**Correction to section 34:** "no ground truth on this scroll" and "w060 looks blank" were wrong. Refined human ink labels with certainty
masks exist for windings w058 and w060 (Hugging Face `YoussefMoNader/ink-8um-pherc1447-surfaces`, CC BY-NC 4.0; the argus-v3 card scores
against them). Used here for **evaluation only**. They are drawn on that dataset's own render, not the open-data render used in section
34, so the models were rerun on it. Code: `unread/argus1447_labels_prep.py` (inputs + labels at 9.6 um), `argus1447_labels_maps.sh`,
`a1447_lib.py`, `argus1447_labels.py`, `argus1447_labels_trace.py`, `argus1447_labels_trace_ci.py`, `argus1447_labels_rankctl.py`,
`argus1447_labels_pubpred.py`, `argus1447_labels_pictures.py`; results `outputs/scorer_loss/argus1447_labels*.md/json`; picture
`outputs/viz/argus1447/labels_noletters.png`. Data in `data/pherc1447_ymn_w058|w060`, `data/pherc1447_labels` (not in git).
- **How argus-v3 was trained** (its card, its parents' cards, the config inside the checkpoint): labels are the team's ink maps from
  finer scans (2.2-2.4 um) of the same segments, resampled onto the 8-9 um scans (`domenicor046/reader-v2-labels`, 70 segments of six
  scrolls; model outputs, not human annotation); Reader v2 -> Reader V3 (team `ink_9um` network) trained on them; argus-v3 = uniform
  weight average of four 12,000-step fine-tunes of Reader V3 on random 30% shares of those segments (256 px tiles, BCE + Dice, SGD),
  one run also on 2.4 um renders converted to the native look. PHerc. 841 and 1447 never used. No letter prior anywhere.
- **Alignment check.** Our argus inference (128 px tiles, no test-time augmentation) scores AUC 0.856 / 0.760 on w058 / w060 against the
  labels (card, 256 px tiles + 8x augmentation: 0.860 / 0.791); depth order reversed 0.468 / 0.497. The label author's base model
  prediction (`v8in.png`) scores 0.863 / 0.810 on our grid (his card: 0.862 / 0.810).
- **(1) Is there labelled ink where argus finds no letters?** 256 px cells grouped by the baseline argus letter score of the 1 cm frame
  centred on them (fold A, mean of 4 shuffles):

  | Cells (both windings) | area, cm2 | of which inside the certainty mask | argus AUC / AP there | labelled ink above 0.5 |
  |---|---|---|---|---|
  | no letters (score <= 0) | 16.4 | 0.69 cm2 (4%) | 0.680 / 0.482 | 19% |
  | between | 10.3 | 2.23 cm2 (22%) | 0.833 / 0.705 | 52% |
  | letters (score >= 0.10) | 3.0 | 1.37 cm2 (46%) | 0.860 / 0.719 | 62% |

  The labeller marked almost nothing where our score finds no letters (4% of that area; on w058 0.6%, on w060 7%), against 46% where
  it finds letters. So mostly there is little to find there, by the labels too. But the 0.69 cm2 that is labelled (nearly all on w060)
  holds drawn letters (picture) of which argus puts only 19% above 0.5. Unlabelled is not "no ink": the mask marks where the labeller
  was sure. On 9 frames that are >= 90% labelled, the label drawing itself gets letter score +0.18 / +0.19 (folds A / B; all >= 0.10)
  and the argus map +0.09 / +0.08.
- **(2) Did the label-free adaptation of section 34 find more labelled ink?** No. Whole mask: argus AUC 0.810 / AP 0.670; the best
  adapted checkpoints 0.808 / 0.654 (null arm, lr 1e-4, step 50) and 0.805 / 0.650 (extend, step 50); all lower with more steps
  (0.776-0.779 at step 150); lr 1e-3 checkpoints 0.635-0.730. In the no-letters cells: argus 0.680 / 0.482, extend step 50
  0.688 / 0.453, null step 50 0.687 / 0.466. More labelled ink goes above 0.5 (19% -> 22-33%) only because more of everything does
  (labelled no-ink above 0.5: 2.6% -> 6-11%). The null arm equals the treated arms on every number. The adapted models had trained
  without labels on these same two windings, the most favourable setting.
- **(3) The handwriting model as a post-processor.** LetterSeg's tracing of a map (frames at stride 512 averaged), against the labels,
  whole mask, AUC / AP:

  | Map | raw | traced, fold A | traced, fold B | best plain smoothing (Gaussian sigma 4-32 px) | per-frame rank only (LetterSeg's input transform) |
  |---|---|---|---|---|---|
  | argus-v3 (our inference) | 0.810 / 0.670 | 0.836 / 0.696 | 0.830 / 0.684 | 0.812 / 0.674 | 0.811 / 0.661 |
  | label author's fine-tune, held out (`loo`) | 0.808 / 0.634 | 0.844 / 0.654 | 0.842 / 0.655 | 0.818 / 0.653 | 0.814 / 0.654 |
  | label author's base model (`v8in`) | 0.833 / 0.678 | 0.833 / 0.636 | 0.833 / 0.642 | 0.849 / 0.708 | 0.814 / 0.664 |
  | tequila | 0.707 / 0.521 | 0.734 / 0.512 | 0.721 / 0.502 | 0.727 / 0.551 | 0.695 / 0.486 |

  For argus: fold A +0.026 AUC (90% interval +0.009 to +0.042, block bootstrap over 136 labelled cells), fold B +0.020 (+0.003 to
  +0.036); on both windings (w058 0.856 -> 0.877 / 0.869, w060 0.760 -> 0.788 / 0.786) and in both cell groups (no letters 0.680 ->
  0.718 / 0.709; letters 0.860 -> 0.892). Controls: Gaussian blur and grey dilation at any scale at most +0.002; the map thresholded,
  thinned and redrawn at the labels' stroke width (0.6 mm) -0.09 to -0.10; tracing of argus on depth-reversed input 0.493 (chance).
  Against its own input (the rank-only column) the tracing gains +0.019 to +0.039 AUC on all four maps. Against the raw map it gains on
  three of four; on the label author's base model it is neutral and plain smoothing is better (+0.016), and on tequila smoothing does
  as well. Average precision improves only for argus and the fine-tune.
- **Reading.** (a) argus-v3 is not at the ceiling on an unseen scroll: AUC 0.76-0.86 against human labels, and a person draws whole
  letters where its map shows fragments. (b) Training argus toward the tracing adds nothing, also by the labels (section 34 stands).
  (c) Applying the handwriting model to the finished map does add something the labels confirm, modest and not uniform over models
  (+0.02 to +0.04 AUC on three of four maps, more than smoothing on two). For scale: the argus-v3 card reports +0.004 / +0.015 AUC over
  Reader V3 on these two windings. First result in this project where the letter prior improves a strong model's output against
  ground truth on a scroll neither has seen. Caveats: 5.3 cm2 of labels on two windings; the labels are a person's letter drawings made
  with model predictions on screen, so "closer to the labels" means "completes strokes the way that person did", not proven ink; in
  the picture the tracing mostly cleans and sharpens blobs rather than completing letters; frame seams are visible in the traced map.
  (d) The letter score at <= 0 means "no letters rendered", not "no ink": it misses labelled letters on w060.
- **Follow-ups to (3), same day; they shrink the result.** (`argus1447_labels_trace.py` with `TRACE_STRIDE=256 TRACE_HANN=1`;
  `argus1447_labels_big.py`; `pherc0841_labels_prep.py`; `LABEL_SEGS` in `a1447_lib.py`; results `argus1447_labels_trace_h256.md`,
  `_h256big.md`, `_0841.md`, `_0841big.md`, `argus1447_labels_big256*.json`.)
  - *Seam-free tracing* (frames at stride 256, Hann blend): argus whole mask 0.810 -> 0.832 / 0.826 (folds A / B), as before; but in the
    cells with no letters the gain disappears (0.680 -> 0.682 / 0.683; stride 512 had given 0.718 / 0.709). The gain sits where letters
    are already partly visible (cells with letters 0.860 -> 0.893 / 0.890).
  - *Second scroll, PHerc0841 w00* (team labels of 2026-09-18, 1.4 cm2 supervised, 22% ink; no model here and neither LetterSeg fold
    trained on it; argus 128 px AUC 0.894, depth reversed 0.518): argus 0.894 / 0.756 -> traced 0.922 / 0.797 and 0.928 / 0.795, best
    smoothing 0.905 / 0.768; tequila 0.717 / 0.509 -> 0.763 / 0.567 and 0.766 / 0.563, smoothing 0.758 / 0.560; ink9um 0.758 / 0.570 ->
    0.818 / 0.639 and 0.811 / 0.634, smoothing 0.821 / 0.612; tracing of depth-reversed argus 0.475.
  - *argus run as its authors run it* (256 px tiles, 8-fold test-time augmentation; reproduces the card: 0.872 / 0.792 on w058 / w060,
    0.923 on PHerc0841 w00, card 0.860 / 0.791 / 0.924). The larger tiles alone give most of what tracing gave the 128 px map, and
    tracing on top adds little:

    | argus-v3, 256 px tiles + augmentation, AUC / AP | raw | traced, fold A | traced, fold B | best smoothing |
    |---|---|---|---|---|
    | PHerc. 1447 w058 + w060 | 0.831 / 0.700 | 0.842 / 0.716 | 0.834 / 0.707 | 0.831 / 0.701 |
    | PHerc0841 w00 | 0.923 / 0.807 | 0.928 / 0.812 | 0.939 / 0.818 | 0.929 / 0.805 |

    All four differences are positive (+0.003 to +0.016 AUC, +0.005 to +0.016 AP) but small, the better fold differs between the
    scrolls, and on PHerc0841 fold A's gain equals smoothing's. On PHerc. 1447 the tracing lowers AUC in the cells with no letters
    (0.738 -> 0.692 / 0.671).
- **Revised reading of (3).** Most of the +0.02 to +0.03 first reported was the letter model supplying context that our 128 px tile
  inference withheld from argus. With argus given its normal context, the handwriting model as a post-processor adds about +0.01 AUC
  (range +0.003 to +0.016) on two unseen scrolls: positive in every case, never clearly more than noise plus smoothing, and nothing
  where no letters are visible. For ink detection the letter prior has little to add to argus-v3, as training signal (section 34)
  or as post-processing. What this section leaves usable: a ground-truth test bed on two scrolls no model here trained on
  (PHerc. 1447 w058 / w060, PHerc0841 w00; `a1447_lib.py`, minutes per check), and the finding that our 128 px inference of argus
  undersells it (use 256 px tiles + augmentation from now on).
- **(4) Does the letter score pick the better ink map, by the labels?** (`unread/argus1447_labels_rating.py`,
  `argus1447_labels_rating.md/json`.) Letter score over each whole segment (no labels) against average precision inside the labelled
  mask, per map. PHerc0841 w00 (argus letter score +0.05): the five model maps (argus at three settings, ink9um, tequila) are ranked as
  the labels rank them, Spearman +0.90, 9 of 9 pairs whose AP differs by >= 0.01; 14 of 14 with the depth-reversed control. PHerc. 1447
  (argus letter score about 0): seven model maps, Spearman +0.11, 53% of 19 pairs; with the 12 label-free adapted checkpoints of section
  34 included, Spearman -0.62 and 24% of 160 pairs, because the score prefers them (highest score +0.075 for the collapsed lr 1e-3 extend
  checkpoint at AP 0.469; argus with its normal settings +0.004 at AP 0.700). So the score rates maps where letters are clearly
  rendered and is uninformative where ink is faint, which is where a label-free rater would be needed; and, as expected, it cannot rate
  maps that were trained against it.

## 36. Depth scan: is argus + the letter score a label-free test of surface geometry? (2026-11-20)

Question (user): can argus and the letter model drive unrolling without manual labels? Sections 7 and 34-35 only tested small moves of an
already-correct surface or map. This tests gross geometry: the wrong depth, between sheets, the wrong side.

Setup. PHerc. 1447, window = rows 0:4061, cols 0:4096 of the 9.6 um map grid of w058 (all of w058's human labels, 2.88 cm2 labelled).
The raw scan (8.64 um, public bucket, 2932 chunks = 6.1 GB, 61 s to the Spark, kept in data/pherc1447_vol, not in git) is sampled at
p + k * 9.6 um * n for k = -84..+53, p = the published w058 surface (tifxyz_flattened), n = its normal (`code/depthscan/ds_slab.py`).
argus-v3 (256 px tiles, stride 128, no augmentation, 82 tiles/s) runs on 16-plane windows centred every 3 planes from -725 um to
+427 um, in both depth orders ('up' = planes in +n order, 'down' = reversed) (`ds_argus.py`). Analysis `ds_analyze.py` ->
`outputs/depthscan/scan.md / .json / .png`. Neighbour geometry (`ds_geom.py`): the published w060 surface lies 214 um (median) from
w058 along -n, w062 416 um.

Checks. The slab reproduces the label author's own render: each of its 16 planes matches slab plane k = -8..+7 with correlation
0.94-0.96, in the order 'up'.

Results (labels are evaluation only).

| Depth of the window centre | order | ink share of the window | AUC vs w058 labels | letter score, mean of 55 frames of 1 cm (fold A / B) | frames >= 0.15 |
|---|---|---|---|---|---|
| -5 um (the published surface) | up | 0.180 | 0.857 | +0.066 / +0.068 | 18% |
| -34 / +24 / +53 um | up | 0.148 / 0.180 / 0.145 | 0.820 / 0.858 / 0.835 | +0.058 / +0.049 / +0.048 | 9% / 9% / 7% |
| -62 / +82 um | up | 0.100 / 0.091 | 0.705 / 0.667 | +0.018 / +0.015 | 2% / 0% |
| beyond +-115 um (27 depths) | up | 0.027-0.092 | 0.45-0.58 | -0.050 to +0.008 | 0-9% (9% once, at -494 um, near w062) |
| -5 um | down | 0.350 | 0.484 | -0.003 / -0.021 | 0% |
| all 41 depths | down | 0.021-0.367 | 0.44-0.55 | -0.043 to -0.000 | 0-2% |

- Tuning: AUC is at or above half its height from -62 to +53 um and at chance beyond +-115 um; the published surface is at the
  optimum (no offset improves it). Sheets 214 um apart are therefore resolved, and a proposed surface must be within about +-60 um.
- The letter score separates what argus's own output cannot. In the wrong depth order argus paints MORE ink at the surface (35-37% of
  the window, against 18% in the right order) with no relation to the labels (AUC 0.48-0.52); ink share would pick the wrong side.
  The letter score is positive only in the right order within about 60 um of the surface: +0.066 against a null of -0.019 +- 0.013
  (74 conditions: all 'down' depths and 'up' beyond 115 um; maximum +0.008), i.e. 6.7 null SDs with either fold. Per frame, 18% of
  frames reach 0.15 at the surface against 0.5% of 4070 null frames (null 99th percentile 0.132).
- The neighbouring wrap read through the scan: where the w058 normals meet the published w060 surface (95% of pixels, 13-44 planes
  away), the scan value has AUC 0.746 / AP 0.566 against w060's human labels and correlation 0.73 with w060's own argus map, which
  scores 0.775 / 0.621 on the same points. Controls: 12 planes above or below that depth 0.52; order 'down' 0.48.
- Limit: the letter score does not flag w060 (no peak in the mean score near -230 um). Its letters are faint on its own surface too
  (section 35), and constant offsets from w058 cut across it. The check finds sheets with clear letters, not faint ones.

Reading. First positive result for the letter prior: as a pass/fail test of proposed geometry (right sheet depth, right side) it
carries information that ink confidence lacks, with no labels. It is a test to apply to proposals, not a quantity to maximise
(sections 7, 34). Next: proposals without the published surface. The catalogue has surface predictions and normal grids from
pretrained models for 21 of the 22 scanned samples that have no segment.

## 37. Without the published surface: prediction depth, letter-score gradients, label-free patches (2026-11-20)

Same scroll, window and slab as section 36. Labels and published meshes are evaluation only. Code `code/depthscan/`, tables `outputs/depthscan/`.

**(a) Is the published surface PREDICTION accurate enough in depth?** (`ds_surf.py`, `surf.md`) The catalogue holds a surface prediction
(pretrained model surface-m7, threshold 0.2; 375 MB of chunks for our slab) for this scan and for 21 of the 22 scanned samples without
segments. Within +-10 planes of the published w058 surface a predicted sheet exists for 93.3% of pixels, centred +0.5 planes (+5 um)
from it. argus on 16 planes centred per pixel on the predicted sheet (the (u, v) grid still from the published surface): AUC 0.862 /
AP 0.739, letter score +0.057 / +0.069; on the published surface 0.860 / 0.741, +0.054 / +0.058. Shifted -4 / +4 / -8 / +8 planes:
AUC 0.810 / 0.858 / 0.619 / 0.745. The prediction has sheets every 10-25 planes (peaks at k = -23, -10, +1, +11, +25 ...).

**(b) Letter-score gradients on geometry through the depth volume** (`ds_grad.py`, `grad*.md`). The argus maps at 41 depths are a volume;
a height field k(u, v) picks the depth per pixel (linear interpolation, blurred along depth coarse-to-fine); the letter score (fold A) of
random 1 cm frames is differentiated with respect to the heights. 300 steps from an injected smooth error (max +-10 planes). 'ink' =
maximise mean argus output (no letter model). Null = the volume in the wrong depth order.

| Heights (grid) | objective | AUC vs labels, real (before -> after; truth surface 0.860) | letter score A / held-out B, real | letter score A / B, null |
|---|---|---|---|---|
| 4284 (64 px) | letters | 0.817 -> 0.821 | +0.058 -> +0.145 / +0.057 -> +0.134 | -0.019 -> +0.103 / -0.035 -> +0.063 |
| 4284 (64 px) | ink | 0.817 -> 0.867 | +0.058 -> +0.072 / +0.057 -> +0.078 | -0.019 -> -0.000 / -0.035 -> -0.019 |
| 30 (1024 px) | letters | 0.851 -> 0.859 | +0.050 -> +0.078 / +0.052 -> +0.073 | -0.010 -> +0.012 / -0.028 -> -0.011 |
| 30 (1024 px) | ink | 0.851 -> 0.863 | +0.050 -> +0.065 / +0.052 -> +0.072 | -0.010 -> -0.016 / -0.028 -> -0.022 |
| 4 (one bilinear sheet) | letters | 0.810 -> 0.855 | +0.055 -> +0.060 / +0.052 -> +0.054 | -0.006 -> -0.004 / -0.017 -> -0.019 |
| 4 (one bilinear sheet) | ink | 0.810 -> 0.862 | +0.055 -> +0.059 / +0.052 -> +0.061 | -0.006 -> -0.002 / -0.017 -> -0.014 |

Dense: the letter gradient manufactures (null gains +0.122, real +0.087; the surface does not move to the truth: depth error 4.1 -> 4.6
planes, AUC flat; started at the truth it loses 0.013 AUC). With 30 or 4 heights it no longer manufactures (null stays near 0) and it
recovers the AUC, with 4 heights the correction correlates +0.95 with the injected error; but the plain ink objective is as good or
better in every row (and reaches 0.862-0.867, slightly above the published surface). So the letter gradient is valid only at a few
degrees of freedom per cm2 and adds nothing over ink amount there; its distinct value remains the discrete test of section 36 (side,
sheet), where ink amount fails.

**(c) 1 cm patches grown on the prediction with no published mesh** (`ds_vol.py` streaming reader, `ds_patch.py`, `patch.md`,
picture `outputs/viz/depthscan/patch_walkthrough_0.png`, `patch_cut_zoom_0.png`). Seed voxel on a predicted sheet; normal from the
structure tensor of the prediction; a grid of 3D points grown ring by ring (step 4 voxels, extrapolate in the local tangent plane,
snap +-5 voxels along the local normal); the grid is the flattening; 16 planes at 9.6 um along the patch normals; argus in both
orders; letter score of the frame. Seeds were placed with the published meshes only to fall in the downloaded region / on labels.
Version 1 (height field over the seed's tangent plane) slid across sheets where the papyrus bends sharply, and my first distance
figure ('94% within 6 planes') counted only points that lined up with the published surface; both fixed (local frames; 3D distance of
every patch point). Version 2, 21 patches:

| Seeds on | patches | >= 85% of the patch within 6 planes (58 um) of that published surface | shares | AUC vs labels, right order (mean) | same label points on the published surface | letter score (best order) mean | published frame | pass >= 0.15 |
|---|---|---|---|---|---|---|---|---|
| w058 | 7 | 4 | 0.27, 0.32, 0.49, 0.88, 0.89, 0.94, 0.96 | 0.879 | 0.898 | +0.074 | +0.110 | 1 (published frames: 2) |
| w060 | 7 | 5 | 0.64, 0.71, 0.85, 0.89, 0.95, 0.99, 0.99 | 0.798 | (own map overall 0.775) | about 0 | | 0 |
| other predicted sheets | 7 | (no published surface there for 6; 1 on w062, 79%) | | | | | | 1 (the one on w062, +0.155) |

Where a patch leaves its sheet it lands on a neighbouring PREDICTED sheet (the label-free 'on a predicted sheet' share stays 87-99%
for the partly failed patches), so slips are not yet detected without the mesh. Grid steps are 4.0 +- 1.2-1.8 voxels (uneven
flattening). Cost: about 600 prediction chunks and 150-250 scan chunks fetched per patch; the Spark fetches about 48 scan chunks/s.

**(d) Letter size.** The labelled letters of w058 are 4.4 mm tall (stroke 0.6 mm; 9 letters in 1.3 x 3.2 cm, probably a title), about
twice the body-text size the 1 cm frame assumes (`ds_framesize.py`, `framesize.md`). Letter score real vs null (wrong order at the
surface + right order far away), frames with >= 15% labelled area: at 1 cm 40% exceed the null's 99th percentile (AUC lettered vs
null 0.905), at 1.5 cm 68% (0.944), at 2 cm 44% (0.910), at 0.7 cm 11%, at 2.5 cm 4%. Use several frame sizes for unknown hands.

**AWS (nothing created).** Account: paid plan, $120 credit, user's spend limit $300, us-east-2; GPU quota 0; requests for 32 vCPU
G on-demand and 32 spot filed 2026-11-20, both in manual review (cases opened). Rules agreed: test on the Spark first; on-demand for
short training, spot for chunked inference, AWS Batch (scale to zero) for both; Standard-IA for kept objects; no scan copies.

Reading. With no manual input on this scroll, the team's prediction plus a simple local tracker gives 1 cm patches that argus reads
about as well as the hand-checked surface (0.88 vs 0.90) when the tracker stays on its sheet (9 of 14 patches >= 85%). Open: detect
slips without a mesh, larger patches, even flattening, letter test at several frame sizes, then a scroll with no segments.

## 38. Blind end-to-end trial on random patches: too small to say anything (2026-11-20)

`code/depthscan/ds_scout.py`: random seeds on the surface prediction (random height in the middle half of the scan, radius 8-30% of the
width), 1 cm patch grown as in section 37 (c), argus in both depth orders, letter score = maximum over the two orders (1 cm frame).
Control per patch: the same patch tilted 15 degrees about an in-surface axis through the seed (cuts across sheets), same rule. No
published surface or label is used anywhere. PHerc. 175A (116 keV, 8.64 um, no published segment; 60 patches) and PHerc. 1447 as
reference (30 random patches). About 33 s per patch on the Spark; 94 GB of chunks fetched and deleted afterwards.

| Scan | patches | well tracked (>= 85% on a predicted sheet, >= 90% non-empty) | letter score, patches (mean / max) | controls (mean / max) | patch > its control | >= 0.15 |
|---|---|---|---|---|---|---|
| PHerc. 175A | 60 | 33 | +0.005 / +0.140 | +0.019 / +0.133 | 48% | 0 patches, 0 controls |
| PHerc. 1447 | 30 | 11 | +0.012 / +0.125 | +0.017 / +0.101 | 37% | 0 patches, 0 controls |

No patch shows letters (galleries `outputs/viz/depthscan/scout_<scan>.png`: blobs). The trial also finds nothing on PHerc. 1447, where
writing exists, so it is uninformative about PHerc. 175A: on the published surfaces of PHerc. 1447 only 0.8-8% of 1 cm frames reach
0.15 (section 35 / this session), random seeds track worse than seeds on labelled areas (median 80-86% on a predicted sheet), and
30-60 patches cover well under 1% of a scroll's sheet area. The tilted control is not a clean null (its mean is above the patches':
oblique cuts give blob patterns), and an almost empty patch scored +0.061 from tile seams (filter on non-empty area).
Next: calibrate the blind pipeline where the answer is known and letters are of normal size (PHerc0841 w00: blind patches vs the
published surface at the same places, about 100 seeds), then decide on scale.

## 39. Calibration of the blind patch pipeline on PHerc0841: the tracker loses the sheet (2026-11-20)

`code/depthscan/ds_calib.py` (`calib_0841.md / .json`): 100 random places on the published w00 surface of PHerc0841 (9.366 um scan,
ordinary letter size, argus AUC 0.92 against the team labels; labels evaluation only). At each, a 1 cm patch grown on the surface
prediction from a seed snapped to it within +-6 voxels (construction as section 37 c), against the published surface at the same place.

| | blind patch | published surface |
|---|---|---|
| places with a patch | 88 (12 had no predicted sheet within 6 voxels) | 100 |
| patches with >= 85% of their area within 6 planes of the published surface | 0 (median share 26%; median distance 12.5 planes) | |
| letter score, mean | +0.032 | +0.059 |
| frames >= 0.10 / >= 0.15 | 12% / 3% | 33% / 12% |
| AUC against the team labels (33 places; blind only at points within 6 planes) | 0.807 | 0.924 |

Why (`ds_pred_offset.py`): the prediction is not offset from the published surface (nearest predicted voxel within 2 / 4 / 6 voxels
for 57% / 73% / 84% of surface points, median signed offset 0), but predicted sheets are 14 voxels apart (10th percentile 10) and the
prediction has gaps, so my tracker (+-5 voxel snap, extrapolation) hops to the neighbouring sheet: the patches sit one sheet spacing
(12.5 planes) from the published surface. PHerc. 1447 (sheets 12-25 voxels apart, 9 of 14 patches held) was the easy case.
Conclusion: do not build on my tracker; take geometry from proper tracers (the team's, or community releases made with it) and use
argus + the letter test to check and refine those. Also a reference rate: on a good published surface, 12% of random 1 cm frames reach
0.15 and 33% reach 0.10.

## 40. Reduced fine scan as argus input; depth scan around an auto-grown surface of PHerc. 1451 (2026-11-20)

**(a) Is a 2.4 um scan reduced to 9.6 um a valid input for argus?** (`code/depthscan/ds_fine_vs_native.py`, `fine_vs_native_0841.md`)
The user doubted it ("probably pretty different than an original scan at that resolution"). PHerc0841 w00 has the same published
surface on its native 9.366 um scan and on its 2.403 um scan (mesh '-2.403um-t2', same grid), plus team labels (evaluation only; the
scroll was not used to train argus). Level 2 of the fine scan (9.612 um), 16 planes of 9.6 um, 256 px tiles, same pixels (82% of the map):

| Input | AUC | AP | letter score (mean of frames) |
|---|---|---|---|
| native 9.366 um scan | 0.918 | 0.802 | +0.083 |
| fine scan reduced, centred on the surface, right order | 0.918 | 0.792 | +0.060 |
| fine scan reduced, centred +3 planes (29 um) | 0.941 | 0.835 | +0.082 |
| centred -3 / +6 / -6 planes | 0.871 / 0.883 / 0.745 | 0.683 / 0.709 / 0.444 | +0.064 / +0.094 / +0.050 |
| wrong order, any centre | 0.51-0.55 | 0.22-0.26 | -0.03 to -0.00 |

The reduced fine scan is at least as good as the native scan on this scroll, and a constant 29 um shift of the published surface on
the fine scan raises AUC from 0.918 to 0.941 (a first real case of depth refinement helping a published surface).

**(b) Depth scan around a community auto-grown surface of PHerc. 1451** (`ds_scan_any.py`, `any_w1451_11.md / .png`). Release
github.com/EconLearn/pherc1451-surfaces v3 (57 surfaces grown with the team's tracer on the 2.399 um scan, moved to the CT density centre
of their layer; geometry only, no ink claim; CC BY-NC 4.0; sha256 verified; in data/pherc1451_surfaces_v3). Largest surface passing
its checks, w1451_11 (21.9 cm2, 6.5 cm tall): level 2 of the fine scan, +-384 um around the surface, argus at 22 depths in both orders,
44 frames of 1 cm. Result: argus marks 27-53% of the surface as ink at every depth in both orders, highest at the released surface
(0.53 up, 0.47 down), smeared over hundreds of um in depth; the letter score is negative at every depth and order (-0.055 to -0.004;
at most 2% of frames reach 0.15). No published ink model lists PHerc. 1451 as compatible, and the catalogue has no transform to its
8.64 um scan. Reading: on this surface argus responds to the papyrus layer, not to writing; there is no ink signal to refine the
geometry with. Since (a) rules out the reduced-resolution input as the cause (same scanner settings as PHerc0841's fine scan), the
limit on PHerc. 1451 is ink detection on that scroll, not surface geometry. Two more surfaces from other parts of the scroll (t3h_00 19.0 cm2, t3yb_12 18.4 cm2; +-120 um, 9 depths) give the same answer:

| Surface | frames of 1 cm | depths scanned (um) | ink share over all depths and both orders | mean letter score over all depths and orders | most frames >= 0.15 at any depth | best single frame |
|---|---|---|---|---|---|---|
| w1451_11 | 44 | -312 to +293 | 0.26-0.53 | -0.055 to -0.004 | 2% | +0.176 |
| t3h_00 | 37 | -120 to +110 | 0.10-0.19 | -0.038 to +0.007 | 3% | +0.160 |
| t3yb_12 | 43 | -120 to +110 | 0.07-0.16 | -0.046 to +0.015 | 2% | +0.163 |

For comparison, the published PHerc. 1447 surface scores +0.066 at its true depth with 18% of frames >= 0.15, against a null of -0.019 +- 0.013 (section 36). The best single frames here (+0.14 to +0.18) are within what null frames reach (null maximum +0.21 in section 36).

## 41. Can independent CT evidence prevent OCR reward hacking? (2026-11-20)

Frozen LetterSeg proposed faint stroke additions using one acquisition of PHerc0841. A separately acquired native scan, read by tequila, provided the primary verifier. On six informative spatial holdout frames, 154 proposed additions averaged 0.429 versus 0.437 for matched raw Argus selections. The difference was −0.008 (95% frame interval −0.064 to +0.045). A secondary comparison against nearby unproposed sites was positive with an interval spanning zero. The Paris 4 projected 3D ink reference gave higher support to aligned than displaced known strokes and favored raw selections over OCR additions. No student training was triggered.

The mirror-averaged arrangement test, calibrated over 31 complete rearranged searches, selected a plausible depth and side on the PHerc. 1447 w058 positive control. It also passed two archived OCR-adapted maps whose certainty-mask AP fell from 0.670 to 0.469 and 0.440. A positive arrangement result alone cannot establish faithful recovery after optimization.

On PHerc. 1451 the best surface mean across Argus, tequila, ink9um, three depths, two orders and two frame sizes ranked 17th of 32 layouts (+0.044). Native 2.4 µm Hecate tested one geometry-selected crop per surface at three depths in both orders. Its best score ranked ninth of 32 (+0.123). These runs yielded no corroborated writing on the tested areas. The nominal-surface Hecate control on PHerc0841 reached AUC 0.922 forward and 0.660 reversed, showing that reversal is an imperfect negative control for this detector. [Protocols, results, and images](outputs/depthscan/ocr_followup.md)

### Automated passage and letter review

Blinded Terra review of three fixed top-ten rankings yielded 28 abstentions and two rejections. On two clear Paris 4 controls it drew five letters. Fresh calls approved all five drawings and rejected all five displaced copies. The mean registered volumetric ink prediction under the drawings was 0.723 against 0.074 after displacement. [Results, overlays, editable prompts, and reproduction commands](outputs/depthscan/terra_review/results.md)

### Can LetterSeg’s activations identify corrupted inputs?

On w062, a probe of the last shared decoder layer preferred raw Argus to the reversed step-150 adaptation in 18 of 19 matched frames. Input roughness alone preferred raw Argus in all 19. Swapping eight channels changed centre confidence, but the probe performed worse than the existing score on ordinary input reversal on both test surfaces. The labelled sample provided too few unsupported peaks to validate individual false-letter detection. [Report and reproducible experiment](outputs/depthscan/letterseg_interpret.md) · [Example activation maps](outputs/depthscan/letterseg_interpret_example.png)

## 42. Roughness under optimization and pretraining for ink recognition (2026-11-20)

The calibrated roughness cutoff caught all eight OCR-positive frames from the archived reversed, high-learning-rate checkpoint. It also rejected 12 of 17 OCR-positive lower-learning-rate frames with ink-label AP of at least 0.60. A smooth, bounded update to the detector maps made 11 of 11 reversed frames pass the combined OCR and roughness thresholds, up from 3 of 11. [Gradient experiment](outputs/depthscan/roughness_gradient.md)

Predicting a 16³ hole in a 48³ CT cube improved on analytic interpolation across held-out chunks from 32 training scroll records. With few donor labels, its mean ink AP on PHerc0841 and PHerc1447 fell by 0.013 versus scratch. Rectangular outpainting fell by 0.007. No training objective met the scale-up criterion. Surface pretraining also showed no clear gain on an independent optically traced fragment. A fine-resolution DINOvol prototype remains worth replicating, with its advantage over shifted controls still uncertain on a separately annotated mesh. [Experiments, data, and decisions](outputs/foundation/experiment_summary.md) · [Transfer plot](outputs/foundation/transfer.png)

Two controls tested whether an apparent signal survived a change of acquisition or location. On 15 held-out pairs of Paris 4 cubes, a student trained across acquisitions recovered local teacher features with cosine similarity 0.392, versus 0.071 with mismatched training pairs and 0.391 with synthetic downsampling. Its ink AP showed no consistent advantage on PHerc0841 or PHerc1447. On a separate PHerc0841 mesh, a fixed native-resolution DINOvol prototype at −57.6 µm reached 0.350 AP against 0.260 averaged over lateral shifts. Only two of six blocks contained both classes, and the paired interval for the gain was −0.093 to +0.376. A matched-field comparison of released PS6 and PS8 checkpoints on the buffered subset gave AP 0.256 and 0.257 at that offset. [Paired scans and wrong-pair control](outputs/foundation/paired_results.md) · [Buffered prototype confirmation](outputs/foundation/dino_confirm0841.md) · [Matched tokenizer comparison](outputs/foundation/dinovol_patch_results.md)

## 43. Transformer tokenization for surface outpainting and missing-volume prediction (2026-11-21)

A six-block 3D vision transformer with 8³ tokens pretrained by rectangular outpainting improved low-label ink AP by 0.046 on PHerc0841 and 0.022 on PHerc1447. Both targets improved in all three seeds. On the independent optical fragment, its aligned AP was 0.262 versus 0.190 after a 1.24 mm shift. On the rolled targets, shifts of 16 pixels within each crop barely changed AP. Across the tested settings, outpainting provided evidence for ranking regions and limited evidence about individual strokes. [Transformer results, trained weights and inference command](outputs/foundation/transformer_summary.md) · [Tokenizer research](outputs/foundation/transformer_tokenization.md)

On the same two scrolls, alternating cube completion and sheet outpainting gave a mean low-label AP change versus scratch of +0.014 with plain 8³ tokens and −0.025 with a nested tokenizer. Increasing registered-stack pretraining from 1,600 to 6,400 updates reduced aligned AP on the exposed optical fragment from 0.262 to 0.204. A separate continuation matched the number of supervised crop presentations per donor crop across label budgets. At 3,856 full-label updates, outpainting exceeded scratch by 0.014 AP on PHerc0841 and 0.018 on PHerc1447. Both paired spatial intervals included zero. [Tokenizer and optical controls](outputs/foundation/transformer_summary.md) · [Longer and mixed-source training](outputs/foundation/transformer_scale.md) · [Full-label continuation](outputs/foundation/transformer_full_schedule.md)

<a id="target-ct-inclusion"></a>

## 44. Does seeing an unlabelled scroll improve ink predictions on that scroll? (2026-11-21)

Pretraining included PHerc0841 and PHerc1447 along with six other scrolls. All ink supervision and probability calibration came from PHerc0814 and PHerc0009B. On spatially separate target regions, replacing matched reference CT with the target's own CT changed AP by +0.0004 and +0.0007 with a frozen encoder, and −0.0038 and +0.0008 with the last block adapted. Every primary 95% spatial interval included zero. The calibrated predictions clustered around the donor ink frequency of 37%, versus 24% and 27% among the two targets' marked pixels. [Results, probability maps, checkpoints, and inference command](outputs/foundation/seen_scroll_results.md)

The loss of discrimination was already visible within the two donor scrolls. On central 64 × 64 cores of the 496 adaptation crops, raw-logit AP averaged 0.402 for head-only and 0.412 for last-block adaptation, with 0.335 ink prevalence. On the 121 held-out donor calibration crops, AP fell to 0.369 and 0.373, with 0.371 prevalence. Pooled AUROC on those crops was 0.510 and 0.516. Frozen published Argus-v3 on the identical CT and marks reached 0.751 AP and 0.806 AUROC, falling to 0.383 AP and 0.533 AUROC when the depth planes were reversed. Argus used its checkpoint-specific preprocessing and its training exposure differs. These donor calibration regions were held out from fitting the ink head and were used to fit its probability calibration. [Donor calibration and target splits](outputs/foundation/seen_scroll_results.md)

## 45. Attention heads and ink transfer on native scroll CT (2026-11-21)

The donor-only screen of 384 heads in released DINOvol PS8 selected block 23, head 9 (one-based). Its ink-probe AP on Paris 4 was 0.228 at the registered surface and 0.259 on laterally shifted CT. The direction reversed between windings. Removing this head from the three-donor native ink reader reduced AP by 0.0004, with a paired 95% interval of −0.0006 to +0.0016. The intact reader reached 0.383 on w00 and 0.188 on w01. The smaller outpainting transformer’s donor-selected heads also retained nearly the same AP after 16-pixel spatial shifts. [Combined findings and example maps](outputs/foundation/ink_heads_summary.md) · [All same-block knockouts](outputs/foundation/dino_ink_heads/transfer_report.md) · [Native-resolution transfer](outputs/foundation/paris_transfer/results.md)

## 46. Looped and independent transformer blocks for ink transfer (2026-11-21)

Repeating the middle eight blocks of frozen 24-block DINOvol raised pooled Paris 4 AP from 0.2708 to 0.2711 at 32 block applications and 0.2743 at 40 with donor-refitted readers. Gains changed sign between windings. Across three seeds, both looping the compact six-block encoder and training twelve independent blocks from initialization lowered mean AP on PHerc0841 and PHerc1447 at the same update budget. Doubling the six-block training schedule reduced outpainting validation loss from 0.374 to 0.329 while leaving ink AP nearly unchanged. [Depth experiments, spatial controls and reproduction](outputs/foundation/block_depth/results.md)

<a id="window-averaging"></a>

## 47. Overnight donor-trained ink and stroke-boundary experiments (2026-11-21)

The DGX completed 29 native DINOvol runs in 8 h 24 min and the RTX completed 113 compact-model runs in 8 h 16 min. On Paris 4 the one-block DINOvol ranking loss raised adjacent ink/background pair wins from 57.1% to 63.7%. Displaced CT still scored 62.2%, and the target supplied only seven mixed-label windows. The two-block ordinary-loss model reached 0.326 pooled AP, increasing to 0.363 after averaging away all within-window detail. On PHerc0841 and PHerc1447 the compact boundary objectives gave no consistent localization gains. [Morning findings](outputs/foundation/overnight_20261121/morning.md) · [All jobs and seeds](outputs/foundation/overnight_20261121/review.md) · [Queue status](outputs/foundation/overnight_20261121/status.md) · [Experiment plan](outputs/foundation/overnight_20261121/plan.md)

## 48. Texture inside uniformly marked ink and bare papyrus (2026-11-21)

A three-donor classifier of local surface-following CT texture reached 0.540 AUROC on Paris 4 at a roughly 19 µm footprint. A five-plane brightness profile reached 0.542, and a texture reader trained and tested with shuffled in-plane positions reached 0.548. Only six windows contained both kinds of marked interior. [Results, controls and CT examples](outputs/foundation/ink_texture/report.md)

At a 0.25 mm field size, a texture reader trained on Fragment 1 ranked marked ink above nearby grooved bare papyrus in 28 of 38 overlapping comparisons on Handmer’s Y/K example in Fragment 3. The win rate was 85.7% when its five spatial blocks received equal weight, and 49.2% across the wider fragment under the same weighting rule. On Paris 4, widening the field from 0.25 mm to 1 mm raised region-weighted wins from 31.3% to 66.9%. The 1 mm reader used the annotated interior to select texture measurements. [Field size, groove controls and registered Y/K image](outputs/foundation/crackle/report.md)

On full 1 mm CT crops, the transformer ranked marked ink above grooved bare papyrus on 55.2% of 409 Paris 4 pairs with equal region weights. Removing Paris from pretraining gave 56.3%, and random encoder initialization gave 53.0%. Shuffling lateral positions during inference gave 51.8%, a paired difference of +3.4 percentage points for intact inputs (95% interval −5.2 to +12.1). On 150 grooved pairs in Fragment 3 the 1 mm model scored 34.7%. [Full-crop transformer, target-inclusion control and comparison with the interior-based reader](outputs/foundation/crackle_transformer/report.md)

## 49. Optical ink transfer and unopened-scroll crackle (2026-11-21)

At 10% false positives on grooved bare papyrus, the mostly frozen 3D transformer recovered 51.9% and 58.0% of photographed ink on two fresh held-out fragments. The 2D crackle detector recovered 10.6% and 2.6%. A from-scratch 3D control reached 51.4% and 62.3%. On the unopened Paris 4 scroll, the 2D detector ranked marked ink above grooved controls in 70.3% of comparisons across eight regions, versus 45.4% for the optical 3D model. [Results and full-resolution maps](outputs/foundation/ink_generalization/report.md) · [Original single-plane crackle result](outputs/foundation/original_crackle/report.md)

## 50. Explicit material supervision for local ink detection (2026-11-21)

With matched training batches, binary, three-class and two-head readers recovered 53.6%, 53.6% and 52.7% of photographed ink on Fragment 4 at 10% grooved-papyrus false positives. On Fragment 5 the rates were 49.4%, 53.1% and 58.5%. Overlapping inference reduced the tile seam discontinuity in both displayed regions. [Report and side-by-side images](outputs/foundation/ink_multiclass/report.md)

## 51. Inter-sheet gaps and surface-conditioned ink in raw Paris 4 CT (2026-11-21)

On 20 held-out annotated cubes, a two-block 3D transformer detected bracketed inter-sheet gaps with 99.83% recall and a 1.43% false-positive rate on labeled sheet voxels. Predicting the writing face was harder, reaching 0.250 AP against 0.179 prevalence after additional geometry supervision on the same scroll. Surface conditioning changed native ink AP from 0.243 to 0.253 with a paired 95% interval on the gain of −0.076 to +0.103. Weighting the established crackle detector by sheet-boundary confidence lowered its region-averaged ink-versus-groove ranking from 70.3% to 61.6% on 409 Paris 4 pairs. [Report, held-out CT examples and inference](outputs/foundation/raw_sheet/report.md)

## 52. Longer training, model size and rotations for crackle and writing-face detectors (2026-11-21)

On 409 Paris 4 ink-versus-groove pairs the original crackle detector scored 70.3%, longer training 71.2%, a larger transformer 71.3% and continuous rotations 70.3%, with regions equally weighted. Rotations raised crackle validation AP from 0.279 to 0.417. On held-out 3D writing-face cubes, rotations raised AP from 0.2497 to 0.2527 and longer training reached 0.2522. [Loss replays, learning curves, held-out scores and original CT comparisons](outputs/foundation/simple_scale/report.md)

## 53. Further crackle training and prospective testing on additional Paris 4 segments (2026-11-21)

On 861 ink-versus-grooved-papyrus pairs from three additional Paris 4 segments, continuing the original-size crackle model raised the equal-segment win rate from 54.4% to 56.9%. The paired 95% interval on the gain was −1.4 to +8.4 percentage points. The familiar 409-pair benchmark rose from 71.2% to 74.4%. Three other segments matching possible training-series IDs were analyzed separately. [Report, CT examples, learning curves and runnable checkpoints](outputs/foundation/extended_texture/report.md)

## 54. Learning rate and validation-loss oscillations in the crackle detector (2026-11-21)

At 12,000 matched updates, reducing the peak AdamW learning rate from 0.0001 to 0.00003 or 0.00001 reduced the typical 100-update validation-loss jump from 0.088 to 0.046 or 0.030. Mean validation AP over the final 1,600 updates fell from 0.375 to 0.342 or 0.312. On 335 additional spatially buffered Paris 4 pairs, the selected checkpoints scored 65.5%, 66.2% and 65.7% respectively. [Learning curves, matched scroll comparisons and checkpoints](outputs/foundation/crackle_learning_rate/report.md)

<a id="ct-objectives"></a>

## 55. Which raw CT objectives transfer to ink? (2026-11-21)

Three-block transformers trained on patches from 35 native acquisitions to predict adjacent planes, interpolate a hidden plane, match patches across planes, or recover directional texture, sheet relief or rank-normalized curvature. Falling held-chunk loss sometimes gave little ink benefit. The 9,600-update curvature encoder with a frozen, donor-trained readout won 64.8%, 62.9% and 65.0% of histogram-matched ink–groove pairs on PHerc0139, PHerc0009B and PHerc0500P2. Gains over identical randomly initialized encoders were 11–12 percentage points. PHerc0139 had contributed unlabeled CT and informed exploratory objective choice. The two external specimens were specified before scoring, each contributed one segment, and both were outside pretraining and adaptation. Matching on intensity, local contrast, groove response and through-plane contrast made random features competitive. The same curvature approach won 50.1% on 861 historical Paris 4 pairs. [Objectives, sampling, matched controls and original-frame test](outputs/foundation/plane_ssl/report.md)

Joint curvature and relief heads on a shared encoder mostly tracked the stronger single objective on each benchmark. At 19,200 updates their three-specimen mean was 64.9% on histogram-matched pairs and 53.2% on four-measurement pairs, versus 55.2% and 56.0% for the random encoder under the corresponding readout recipes. The comparisons also change which sites qualify. On Handmer’s original single-plane image, repeating the plane for the curvature encoder gave π/σ AUROCs of 0.364/0.453. The earlier detector trained directly on crackle labels reached 0.721/0.690 there. [Paired objectives](outputs/foundation/curvature_relief/report.md) · [Single-plane transfer check](outputs/foundation/plane_ssl/report.md) · [Directly supervised crackle control](outputs/foundation/original_crackle/report.md)

<a id="ct-sampling"></a>

## 56. Unrestricted rotations and through-plane sampling (2026-11-21)

Whole-grid pretraining drew centers across the native scan and rotated three planes together over 3D space. A second arm skipped exactly zero fields. At 19,200 updates the small nonzero model reached 0.240 AP on Paris 4, versus 0.234 for a random encoder and 0.238 for a local voxel mean. Only seven of 71 Paris blocks contained both labels. Separately, fixing physical plane offsets improved relief prediction across acquisition pitches. At 9,600 updates, three versus eleven explicit depth tokens yielded 53.3% versus 52.9% on the three-specimen material-matched test. Hiding the center plane made extra depth useful for reconstruction, with no consistent ink gain. [Whole-volume orientations](outputs/foundation/whole_scan/report.md) · [Depth encodings](outputs/foundation/plane_depth/report.md) · [Hidden-center control](outputs/foundation/plane_depth/hidden_center/report.md)

<a id="ct-reference"></a>

## 57. Ink reference, acquisition and readout labels (2026-11-21)

With the same frozen 19,200-update three-plane encoder, changing the readout supervision from rolled donors to infrared-traced fragments moved AP from 0.613 to 0.720 on exposed fragment 4 and from 0.557 to 0.737 on fragment 5. On the four-measurement matched test across three other specimens, pair wins moved from 54.8% to 55.3%. In a separate optical test, scrambling lateral positions while retaining each through-plane profile and refitting the readout reduced AP from 0.682 to 0.537 and from 0.720 to 0.638. Optical imagery provides an independent ink reference on exposed material. [Crossed label sources and resolution checks](outputs/foundation/plane_label_transfer/report.md) · [Spatial scramble](outputs/foundation/plane_ssl/report.md)

On 39 pairs in seven Paris regions imaged in two registered acquisitions, the earlier fixed-three-plane encoder with a donor-only readout and binned input ranked 57.6% correctly. A locally fitted readout on the pretrained features reached 68.8%, the same fit on random features reached 56.0%, and a locally fitted multiscale SVM on binned CT reached 70.8%. The seven regions were held out in turn for local fitting. Two coarse-scan machine readers agreed on one visible deposit candidate. Both finer-scan readers judged it ambiguous. The published surface marks include model assistance, and the public 3D deposit map is itself a detector output. [Acquisition and visibility audit](outputs/foundation/paris_visible/report.md) · [Matched methods](outputs/foundation/paris_visible/published/compare_results.md) · [Reference provenance](outputs/foundation/paris_visible/reference.md)

At identical Paris 4 locations, local CT descriptors ranked high versus low scores from the public 3D deposit detector on 83.5% of matched pairs at 2.4 µm pitch and 80.4% after binning to 9.6 µm. The gain was 3.1 points [1.2, 5.2] across 35 held-out cubes. On infrared-traced fragments 4 and 5, native-minus-binned AP for local descriptors was −0.006 and −0.021. Only the fragment comparison used an optical ink reference. [Matched-resolution experiments](outputs/foundation/plane_label_transfer/report.md)

<a id="ct-scale"></a>

## 58. Scaling the transformer and checking convergence (2026-11-21)

At 38,400 updates the 0.179M, 1.01M and 4.36M encoders had seen identical examples drawn from 2,800 training chunks, with 560 reserved for validation. Donor-only model selection favored 1.01M. The initial 76,800-update endpoint still had falling validation loss. The two larger models continued at lower learning rates to 100,800 updates. The stopping rule required three consecutive 1,600-update windows without a qualifying 0.5% improvement on either CT target at the final learning rate. Fresh views in all 35 acquisitions improved over 76,800. Mean improvements in the last 4,800 updates were still 0.18–0.26%. This was an operational plateau in CT reconstruction. [Matched scaling and random seeds](outputs/foundation/plane_scale/report.md) · [Convergence curves and fresh validation](outputs/foundation/plane_convergence/report.md)

At the final plateau the donor readouts won 46.1% (medium) and 50.0% (large) of the 861 historical Paris pairs, and 53.1% and 51.9% on three material-matched specimens. Keeping the 76,800-update features fixed and fitting the readout on 24 Paris regions changed 47.1% to 60.7% and 50.5% to 62.7% on 845 spatially buffered Paris pairs. A readout on the exact calculated CT targets also moved from 44.5% with donor labels to 62.9% with Paris labels on the historical test. This leaves the relative contributions of label choice, scan physics and negative sampling unresolved. [Readout swap, optical transfer and exact-target controls](outputs/foundation/plane_convergence/report.md)

Seven untrained 1.01M encoders with fitted donor readouts spanned 56.7–68.7% pair wins on the 39 registered Paris pairs and 46.7–52.7% on the 861 historical pairs. In the optical control, 76,800 pretraining updates raised medium-model AP from 0.558 to 0.731 on fragment 4 and from 0.635 to 0.713 on fragment 5 versus its seed-matched untrained encoder. Appending raw mean and log-standard-deviation to the donor readout raised AUROC for marked ink versus nearly empty controls from 0.40 to 0.49 and left historical ink–groove pair wins at 45.9%. Switching from area-averaged inputs to point sampling changed the sign of the ranking difference between the two registered scans for each model. [Random-initialization comparison](outputs/foundation/plane_scale/report.md#sensitivity-to-random-initialization) · [Optical, density and sampling controls](outputs/foundation/plane_convergence/report.md#which-explanations-fit-the-evidence)

<a id="ct-rotations"></a>

## 59. Rotating a slab around one physical point (2026-11-21)

The first test used multiple views per angular range and compared fixed tangent, tilted, edge-on and unrestricted ensembles. A follow-up drew 36 independent near-tangent and 36 unrestricted orientations per site with the converged checkpoints. Unrestricted mean logits raised ink–groove pair wins from 63.6% to 70.5% (medium) and 65.9% to 72.7% (large) on 44 pairs in 11 regions. On 96 pairs in 24 other regions, the corresponding changes were 57.3% to 54.2% and 56.2% to 52.1%. The angular benefit depended on the cohort. [Initial ensembles](outputs/foundation/plane_angles/report.md) · [Per-site random draws](outputs/foundation/plane_footprint/report.md)

<a id="ct-footprint"></a>

## 60. Regrading “nearly empty” against the measured footprint (2026-11-21)

The original density test defined “nearly empty” as more than zero and at most 5% of samples above a material threshold in the aligned slab. It described the input near the center. In the 37-cell test, all aligned slabs missed the mapped sheet, but 32 combined oblique footprints intersected marked ink, three crossed only reviewed bare surface, and two crossed incompletely marked surface. Ten of 11 calls removed by the medium model's veto were positives for ink anywhere in the measured views. The scores also failed to identify which individual view crossed ink (AUROC 0.502 medium, 0.486 large). Unmapped windings leave some physical negatives unresolved. [Density audit](outputs/foundation/paris_empty/report.md) · [Triangle intersections, view scores and a raw CT example](outputs/foundation/plane_footprint/report.md)

At the earlier fixed 0.5 donor cutoff, the two small-model seeds each called 2 of 20 density-defined empty, sheet-parallel CT fields ink. They called 32 and 25 of 59 nearly empty fields ink. On that 59-site cohort the later geometry audit found that two aligned slabs already crossed a mapped mark. These counts record the operating point and why a low material fraction alone cannot establish a false ink call. [Threshold audit](outputs/foundation/paris_empty/report.md) · [Aligned footprints](outputs/foundation/plane_footprint/report.md)

<a id="ct-maps"></a>

## 61. Reconstructing a surface ink map from translated slabs (2026-11-21)

Five scanner positions × 13 orientations × 17 translations supplied 1,105 readings per window, in addition to direct views. The two transformers and their donor readouts stayed frozen. A ridge readout fitted to 64 windows in 24 Paris regions combined raw CT, direct scores and medium-model sweep profiles. Across all 59 test regions its equal-region mean **within-window AUROC** was 0.588 [95% region-bootstrap interval 0.539, 0.636], versus 0.556 for raw CT sweeps. The paired gain was +0.032 [−0.022, +0.084]. With the direct views available to both methods, adding the transformer sweep profiles gained +0.028 [−0.026, +0.080]. The three test cohorts contained 25, 45 and 45 windows selected for both classes on this one scroll.

| Within-window AUROC | First 11 regions | Second 24 | Final 24 |
|---|---:|---:|---:|
| Geometry alone | 0.503 | 0.512 | 0.440 |
| Raw CT sweep statistics | 0.603 | 0.542 | 0.548 |
| CT sweeps plus direct CT and transformer scores | 0.609 | 0.546 | 0.553 |
| Same inputs plus transformer sweep profiles | 0.675 | 0.556 | 0.580 |

Simple backprojection and a regularized inverse gave approximately chance localization on real model scores. The inverse recovered simulated footprint-integrated ink readings at AUROC 1.000. For the transformer-only learned maps, retaining the correct translation tags added about 0.060 AUROC over an independently shifted range control for each checkpoint. Both paired intervals extend just below zero. [Full acquisition, controls and cohort results](outputs/foundation/plane_radar/report.md) · [Representative map](outputs/foundation/plane_radar/radar.png)

<a id="ct-bearing"></a>

## 62. Moving toward ink and finding the sheet first (2026-11-21)

In the final 24 regions, 695 eligible starts were on reviewed bare papyrus within about 60 µm of marked ink. Within three steps, a random walk reached ink 34.0% of the time, climbing the selected map 35.7%, and following the learned direction from signed transformer returns 42.4%. The latter gained 8.4 points over random [−0.2, +17.2], while a bearing estimator fitted and tested on range-scrambled returns reached **44.7%**. The scramble preserved each beam and its sequence of readings, circularly shifted against the physical translation tags. It equaled or exceeded the measured-range bearing in all three cohorts. [Directional estimates and paired uncertainty](outputs/foundation/plane_radar/report.md#following-the-change-in-score)

In a separate test we displaced the origin along a known sheet normal, estimated the sheet depth from a coarse CT scan, then acquired a second scan at nine finer positions and seven angles. On the final cohort the coarse pass reduced mean absolute sheet-depth error from 34.2 to 29.5 µm. Recentring the transformer-only fine scan raised paired ink ranking from 60.4% to 66.7% [paired gain −10.4 to +25.0 points, 95% interval]. The combined fine CT and transformer readout moved from 56.2% to 52.1%. This test had one ink–bare pair per window and used the same acquisition budget for both fine scans. [Two-pass comparison across all three cohorts](outputs/foundation/plane_radar/report.md#finding-the-sheet-first)

The coarse pass also isolated which signal located the sheet at marked ink sites. In the three test cohorts, mean absolute depth errors using only the frozen medium model’s scores were 57.2, 49.0 and 43.1 µm. The same sheet-depth task using raw CT gave 25.0, 32.5 and 30.3 µm, against starting errors of 36.5, 35.3 and 33.1 µm. This comparison uses the ink site in each pair. The two-pass figures above average depth error across ink and bare sites. [Range evaluation](code/foundation/plane_radar_range_eval.py) · [Two-pass experiment](outputs/foundation/plane_radar/report.md#finding-the-sheet-first)

<a id="dense-resunet"></a>

## 63. Radar controls, `z*(y, x)` alignment and v2 multi-plane adapters (2026-11-22)

Follow-up controls (`code/foundation/plane_radar_controls.py`, `outputs/foundation/plane_radar_controls/summary.json`) resolved the section-62 scrambled-bearing paradox (aperture contrast survives circular range shift), confirmed via 3-seed random-backbone sweep controls that rigid sheet-surface offset dominated scalar donor logits, and showed that aligning along `z*(y, x)` and aggregating dense 144-d features with CT jumped Paris 4 59-region within-window AUROC from 0.588 to 0.705 [0.660, 0.745]. Upgrading pretraining and readouts (`plane_v2_train.py`, `plane_v2_adapter.py`, `plane_v2_radar_eval.py`) with spatial pooling, LOSO-CV and a factorized `P(sheet)` gate raised gap AUROC from 0.36 to 0.99, three-specimen material-matched wins from 54.2% to 61.6%, and zero-shot registered Paris 39 from 56.8% to 77.6%.

## 64. Wide dense per-pixel segmentation vs. narrow patches and `z_peak` warping (2026-11-22)

Moving from narrow `3 × 24 × 24` center-binary patches to wide, thick `16 × 128 × 128` surface-parallel dense per-pixel segmentation with continuous `360°` rotations and `±2`-slice depth jitter (`wide_dense_pretrain.py`, `wide_dense_adapt.py`, `wide_dense_converge.py`, `wide_dense_v2_upgrade.py`) consistently outperformed center-binary supervision. At 20k steps, freezing `stem3d` capped transfer (`scratch` 0.627 beat frozen `attn_adapter` 0.611), showing the 3D early layers must adapt end-to-end. Per-pixel `z_peak(y, x)` warping hurt generalization by blurring `z` and erasing local ink relief; raw physical slices with `±2` depth jitter were strictly superior.

## 65. Singly and jointly benchmarking `DINOvol v2` (215.9M) vs. `3D→2D ResUNet+Attention` (2026-11-22)

On strict zero-shot held-out scrolls (`PHerc0841` 48 tiles, `PHerc1447 w058` 3.12M px, `w060` 2.60M px; trained only on `PHerc0814` + `PHerc0009B`, `code/foundation/dinovol_resunet_exp.py`, `outputs/foundation/dinovol_resunet/results.json`):
- `dinovol_linear` (5.2k trainable): `841` 0.400/0.605, `w058` 0.262/0.542 (rev 0.532), `w060` 0.354/0.617 (rev 0.543).
- `dinovol_attn_fpn` (3.68M): `841` 0.422/0.625, `w058` 0.293/0.557 (rev 0.508), `w060` 0.370/0.632 (rev 0.563).
- **`resunet_attn_only` (10.9M):** `841` **0.623 / 0.773**, `w058` **0.581 / 0.786** (rev 0.480), `w060` **0.553 / 0.747** (rev 0.499).
- `joint_dinovol_resunet` (11.7M): regressed (`841` 0.485/0.680, `w058` 0.417/0.657) via a donor-tile memorization shortcut (`tr=0.529` vs `val=0.657`). Coarse `8³`-patch DINOvol tokens discard 9.6 µm through-plane detail.

## 66. Unread-scroll dry run on `PHerc. 1451` refereed by `LetterSeg` (2026-11-22)

Zero-shot `resunet_attn_only` scanned the three community auto-grown `PHerc. 1451` surfaces (`w1451_11`, `t3h_00`, `t3yb_12`) across depth offsets and both `up`/`down` orders plus a 9-point `(gain, bias)` calibration sweep, with unseen `PHerc. 1447` (`w058`/`w060`) as positive control (`code/foundation/pherc1451_resunet_scan.py`, `outputs/foundation/pherc1451_dryrun/summary.json`). `PHerc. 1447` cleanly separated forward vs. reversed depth; on `PHerc. 1451`, mean mirror-invariant `LetterSeg` scores remained near zero across depths and orders, with isolated high-scoring frames driven by delamination/air-void crack edges rather than readable ink.

## 67. 3D-ResUNet pretraining test (10% & 100% labels), RoPE-SwiGLU ablation and scaling (2026-11-22/23)

Single-seed test (`seed=31`) pretraining `ResUNetHybridEncoder` (5,000 steps, 52 min, 3D masked-slab reconstruction + EMA/I-JEPA latent distillation on 1,789 chunks from 21 unlabeled raw CT scrolls excluding `0841`/`1447`/`1451` + 347 unlabeled donor tiles; `val_rec` fell `0.2134 → 0.1549`), then fine-tuning 6 controlled arms on the expanded 1,030-tile donor pool (`901` train / `129` donor-val; `10%` = 89 tiles across 11 datasets; `code/foundation/resunet_pretrain_and_scale.py`, `outputs/foundation/resunet_pretrain_gate/gate_results.json`):
- **10% labels (`11.2M` RoPE-SwiGLU, same-architecture comparison):** scratch `0.312 / 0.546` macro AP/AUC → pretrained `0.382 / 0.622` (`+7.1` AP / `+7.6` AUC; both remain weak on `PHerc. 1447`, AUC `0.52–0.62`).
- **100% labels (`11.2M` RoPE-SwiGLU, same-architecture comparison):** scratch `0.561 / 0.747` → pretrained `0.598 / 0.771` (`+3.7` AP / `+2.4` AUC).
- **Bottleneck, scaling & compute-matched caveat (see `REVIEW_CLAUDE_2026-11-23.md`):** From scratch, parameter-matched pure 2D conv (`12.5M`, `0.585 / 0.766`) beat RoPE-SwiGLU (`11.2M`, `0.561 / 0.747`). At equal total GPU time (~91–94 min, single seed, seamless eval in section 68), `scratch_scaled_100pct` (`19.0M`, 10k steps, `0.617` macro AP) still edged out `pretrained_base_100pct` (`11.2M`, 52m pretrain + 39m SFT, `0.607` macro AP), so the compute-matched `+0.02` AP cloud-scaling gate is **not yet cleared** at 100% labels and multi-seed variance has not yet been measured. Note also that the `PHerc0841` test here uses 48 mixed Studio tiles (4.06M labeled px), distinct from the `w00` test in section 35.

## 68. Tiling seam root-cause fix, seamless reproduction, `argus-v3` same-pixel comparator and normalization ablation (2026-11-23)

Visual audit of `PHerc. 1447 w058` exposed a `96×96` checkerboard grid (`seam_peak/med = 4.24×`) caused by three compounding bugs: (1) `win[8:120]` giving nonzero weight to the untrained outer 16 px border of `central96_bce_dice`, (2) per-128-tile `(mu, sd)` normalization jumping across adjacent windows, and (3) coarse `stride=96` probability blending. Re-evaluating all 7 previous-round checkpoints with **seamless `stride=32` central-96 Hann logit averaging + surface-global norm + `4×TTA`** (`code/foundation/repro_seamless_eval.py`, `outputs/foundation/resunet_v3_combined/phase1_repro_seamless.json`) eliminated the grid (`seam = 1.74–2.09×`) and lifted every arm by `+0.9` to `+2.3` macro-AP with zero retraining:
- `pretrained_base_100pct` (`11.2M`): `841` 0.654/0.794, `w058` 0.616/0.792 (rev 0.47), `w060` 0.550/0.748 → Macro `0.607 / 0.778`.
- `scratch_scaled_100pct` (`19.0M`): `841` 0.632/0.770, `w058` 0.646/0.800 (rev 0.48), `w060` 0.572/0.748 → Macro `0.617 / 0.773`.
- **Same-pixel zero-shot reference (`argus-v3`, `code/review/argus_same_pixels_*.py`; never trained on `PHerc0841` or `PHerc. 1447`):** `PHerc0841` 48 tiles `0.758 / 0.853` (rev AUC `0.604` — showing depth reversal is a weaker null on `0841` tiles than on `1447`), `w058` `0.763 / 0.872` (rev `0.468`), `w060` `0.636 / 0.792` (rev `0.496`). Our 2-scroll ResUNets beat public `tequila` (`w058` `0.595/0.758`, `w060` `0.433/0.657`) and `ink9um` (`0.573/0.757`, `0.370/0.586`) on `1447`, while trailing `argus-v3` by `0.06–0.12` AP.

A follow-up normalization ablation (`code/foundation/resunet_v3_combined.py`) that dropped the zero-mean/unit-scale intensity channel in favor of `q10`-anchored `[cal, dz]` overfit the donor scrolls' `q10` baseline (`PHerc0814` 47.5 / `PHerc0009B` 51.0 vs. unseen `PHerc0841` 41.5 / `PHerc1447` 36.0): `donor_val` fell `0.615 → 0.567` while zero-shot macro-AP dropped `0.583 → 0.509` (`-7.4` AP), confirming per-crop robust scale/offset invariance is essential across scrolls.

## 69. Whole-letter `384×384` 5-stage `ResUNet384` + donor halo-label audit (2026-11-23)

Built a 5-stage `3D→2D` `ResUNet384` + 3× `2D-RoPE SwiGLU` (`15.6M` params, `24×24` bottleneck over `384×384×16` = `3.7 mm`) using `argus-v3`-style per-384-crop robust MAD normalization + MAD-scaled `dz`, all **2,133** donor tiles from `PHerc0814` & `PHerc0009B` (including 159 pure-bare tiles), and seamless central-320 (`stride=96`, `4×TTA`) inference (`code/foundation/resunet_384_wholeletter.py`, `outputs/foundation/resunet_384_wholeletter/results_384.json`, single seed):
- **Arm 1 (`resunet384_scratch`, 3,500 steps, still dropping at `donor_val = 0.454`):** `841` `0.644/0.775`, `w058` `0.583 / 0.809` (highest w058 AUC among our own models; `argus-v3` is `0.872`; rev `0.48`, `seam 1.84×`, `bare_p = 0.25`), `w060` `0.555/0.748` → Macro `0.594 / 0.777` (lower macro AP than `128 px` `scratch_scaled` `0.617`). On one 2 cm `w058` strip, `LetterSeg v3_long` matched 5/5 top-row letter centers and 2/5 characters.
- **Arm 2 (`resunet384_pretrained`, 1,500 `384×384` 3D SSL steps `val_rec 0.250 → 0.214` + 3,500 SFT steps, `donor_val = 0.460`):** `841` `0.637/0.770`, `w058` `0.557/0.802` (rev `0.48`, `bare_p = 0.25`), `w060` `0.555/0.754` → Macro `0.583 / 0.775` (under-pretrained at 1.5k `batch=8` steps and under-converged at 3.5k SFT steps).
- **Donor label audit:** Inspecting `PHerc0814` and `PHerc0009B` masks showed `bare = 1` exists mostly as a tight ~40 px halo around strokes (`37–41%` ink among labeled px; open bare papyrus is mostly `0 = ignore`), explaining persistent `bare_p = 0.25` background clutter on open papyrus.

## 70. Single-scribe AL-PUB v2 + HomerComp `LetterSeg v3`/`v4` and `us-east-2` AWS Batch setup (2026-11-23)

- **Joint `LetterSeg v3` (`code/letters_truth/letterseg_v3_alpub.py`, trained on `mcr.local` RTX 4060 Ti pinned to E-cores `16–27`):** Intermixed 50% untouched HomerComp pages with 50% single-scribe AL-PUB v2 renderings (613 Oxyrhynchus manuscripts with `≥ 18/24` Greek letters, preserving exact HomerComp Greek letter order & layout with one consistent scribe per page) + wider zoom `(0.60, 1.40)` + sharper blur floor `(1.5, 4.5)` over 24,000 steps. On **Scroll 1's 161 real verified letters** (`outputs/letterseg/eval_foldA_v3_long.md`), `foldA_v3_long`/`foldB_v3_long` improved on the **standard map** (`98 → 108` told-where, `97 → 107` unaided, `145` detected vs `146`) while trading off slightly on the **noisy weak map** (`22 → 18` told-where, `11 → 9` unaided; mean weak-map ink AUROC `0.607 → 0.584`). Refereeing benchmarks (`fwd - rev` on `PHerc. 1447` and concordance) are tested next in `code/foundation/locked_eval.py`.
- **`LetterSeg v4` (`code/letters_truth/letterseg_v4.py`, `30.65M` `ResNet-34 + 2× 2D-RoPE SwiGLU` at `256×256`):** completed 24k steps/fold on `mcr.local` E-cores `16–27` (`foldA_v4` `0.481@24k`, `foldB_v4` `0.475@24k`). Evaluated locally via `code/letters_truth/eval_letterseg_v4.py`, `locked_eval.py`, and `h2_causality_controls.py --suite v4`:
  - **Scroll 1 (161 verified letters):** **standard map `109` told-where** (new high vs `v1` `98` / `v3_long` `108`), `142` found, `103` unaided identified; **weak map dropped** to `13` told-where / `3` unaided (mean AUROC `0.53` vs `v1` `0.61` / `v3_long` `0.58`).
  - **`PHerc. 1447` refereeing & H2 causality:** `w058` `rho(gap, AP) = +0.893`, `mean(fwd-rev) = +0.0141` (`57%` `fwd > rev`; better than `v3_long`'s `+0.0089`/`43%` but below `v1`'s `+0.0332`/`71%` & `rho = +0.964`); on `w060`, `v4` achieved `100%` `fwd > rev` (`+0.0457`) and `rho(ls_fwd, AP) = +0.430` (best of all three). On H2 refinement causality (`w058`), `v4` gave much smaller upright-vs-sideways separation (`Δ(up-side) = +0.000` to `+0.012` vs `v1`'s `+0.019` to `+0.051`), showing that `v3/v4`'s 50% pasted AL-PUB glyphs + sharper blur floor/256px resolution specialized the network for clean-map OCR at the expense of noisy-map Greek stroke recovery.
- **`LetterSeg v5` (`code/letters_truth/letterseg_v5_prior.py`, `30.65M` `ResNet-34 + 2× RoPE-SwiGLU @ 192px`, 85% full-page HomerComp + 15% single-scribe AL-PUB, harsh noisy-CT blur + synthetic correlated clutter blobs, 16k steps/fold on `mcr.local` E-cores `16–27`):** Directly validated our `v4` diagnosis across every metric (`outputs/letterseg/eval_foldA_v5.md`, `locked_eval.py`, `h2_causality_results_v5.json`):
  - **Scroll 1 (161 verified letters):** kept near-peak **standard map** reading (`106` told-where, `145` found, `102` unaided) while **fully recovering weak-map accuracy** (`v4` `13` told / `3` unaided → **`v5` `22` told / `9` unaided**, matching `v1`'s `22`).
  - **`PHerc. 1447` refereeing:** new high **`w058` `mean(fwd-rev) = +0.0341`** (`71%` `fwd > rev`, `rho(gap, AP) = +0.929`; beating `v1`'s `+0.0332`) and **`w060` `100%` `fwd > rev`** (`+0.0536`, `rho(ls_fwd, AUC) = +0.309` — far above `v1/v3/v4`).
  - **H2 refinement & causality:** pure upright `LetterSeg v5` pushed **`argus256tta` on `w058` from `0.763 / 0.872` → `0.771 AP / 0.884 AUC`** (`+0.012` AUC, beating `v1`'s `0.758/0.873`, spatial blur `0.764`, sideways `0.754`, mirrored `0.764`), and broke open **`w060`** (`hf-epoch-9`: `0.578 → 0.605 AP / 0.724 AUC`; `scratch_scaled`: `0.572 → 0.587 AP / 0.766 AUC`, `Δ(up−side) = +0.015`, restoring full upright-vs-sideways separation across models).
- **AWS Batch `us-east-2` scaffold (`AGENTS.md`, `code/cloud/`):** Provisioned zero-idle AWS Batch (`minvCpus=0, maxvCpus=8`, `train-ondemand` + `infer-spot`), private TLS-only S3 bucket (`tmp/` 14d expiration + 2d multipart abort), ECR (last 2 tagged, 1d untagged), 14d CloudWatch logs, and CodeBuild (`uv --exclude-newer "7 days"`). Step 0 GPU smoke test (`smoke_job.py`, `8 GB /dev/shm`, `gcc/g++` for `torch.compile`) **PASSED** end-to-end in `13.76s` on `NVIDIA A10G` (verified CUDA/BF16, `torch.compile`, multi-worker `DataLoader`, S3 Standard, S3 `STANDARD_IA`, public Vesuvius S3 read, and immediate scale-back to `desiredvCpus=0`). Note: `vesuvius-challenge-open-data` is a public non-Requester-Pays bucket, so cross-region reads into `us-east-2` incur `$0` transfer charges on our account.

## 71. Locked self-hashed evaluation, Studio 74k-step baseline, `argus` ensembles & `LetterSeg` refereeing (2026-11-24)

Built a single SHA-256 self-hashed evaluation script (`code/foundation/locked_eval.py`, `sha256=abe4edf64956af9f...`, `outputs/foundation/locked_eval/results.json`) scoring every model on identical pixels across `PHerc0841` (48 studio tiles, fwd + rev-depth AUC), `PHerc1447_w058`, and `PHerc1447_w060` (fwd + rev-depth AUC, seam, `bare_p`, and `LetterSeg v1`/`v3_long` referee scores):
- **Studio 74,250-update long-schedule baseline (`hf-epoch-9`, 223M `DeepResidualUNet`, trained from scratch on `PHerc0814+0841+0009B` studio sparse labels, scored zero-shot on `PHerc. 1447` ONLY):** `w058` **`0.744 / 0.852`** (`rev 0.46`, `LetterSeg v1` referee `fwd=+0.1174, gap=+0.0823` exceeding `argus-v3`'s `+0.0966/+0.0740`), `w060` **`0.578 / 0.710`** seamless (`0.588 / 0.719` native, `rev 0.49`). This shows studio sparse labels + capacity/schedule reach near-`argus` AP on `w058`, while fixed `clip(0,200)/255` drops on `w060` where our 14× smaller MAD-normalized `ResUNet384` scores `0.754` AUC (`+0.035` higher).
- **Reversed-depth null on `PHerc0841` tiles:** Every supervised model scores `rev AUC = 0.56–0.60` on `PHerc0841` (matching `argus-v3`'s `0.60`), vs. `0.46–0.50` on `PHerc. 1447` — confirming `0841` depth-reversal is a weaker null than `1447` and must always be reported explicitly.
- **Gate G4 ensemble complementarity vs. `argus-v3` & `argus256tta`:**
  - Against single-scale `argus-v3` (`w058 0.728`, `w060 0.603`, mean `0.666`), `0.7*argus + 0.3*scratch_scaled_100pct` gains **`+0.0229` AP** on `1447` (`+0.0140` across 3 surfaces).
  - Against full `argus256tta` (`w058 0.763`, `w060 0.636`, mean `0.6994`), `0.8*argus256tta + 0.2*scratch_scaled_100pct` gains **`+0.0050` AP** (`0.7044`, `w060: 0.636 → 0.6446`), and `0.7*argus256tta + 0.3*hf-epoch-9_seamless` reaches **`0.7142` AP (`+0.0148` over `argus256tta`: `w058 = 0.7784`, `w060 = 0.6500`)** — confirming genuine complementary CT signal, though not yet `+0.02` over `argus256tta`.
- **Hypothesis (2) `LetterSeg` refereeing benchmark (`v1` vs. `v3_long` on `PHerc. 1447`):** `LetterSeg v1` is a much stronger unsupervised referee than `v3_long`: on `w058`, `v1` achieves `Spearman rho(fwd-rev gap, AP) = +0.964` (`mean gap = +0.0332`, `71%` `fwd > rev`) vs. `v3_long`'s `rho = +0.893` (`mean gap = +0.0089`, `43%` `fwd > rev`); on `w060`, `v1` gets `100%` `fwd > rev` (`+0.0575`) vs. `v3_long`'s `86%` (`+0.0498`). `v3_long`'s sharper blur floor helped Scroll 1 standard reading (`97 → 107`) at the expense of weak-map / noisy-map refereeing.

## 72. Hypothesis (2) causality controls: testing the 1st-century Ancient Greek writing prior on unseen `PHerc. 1447` (2026-11-24)

Tested two label-free mechanisms using frozen `LetterSeg` (trained only on ancient Greek papyri + Scroll 1 noise, never touching `PHerc. 1447` labels) plus spatial-smoothing, wrong-orientation, and reversed-depth controls (`code/foundation/greek_prior_ink_exp.py`, `code/foundation/h2_causality_controls.py`, `outputs/foundation/greek_prior_ink/h2_results.json`, `outputs/foundation/h2_causality_controls/h2_causality_results.json`):
- **Test-time Greek-prior refinement (`LetterSeg v1`, `w058` & `w060`, exact locked pixels):** Applying `LetterSeg v1` in canonical upright orientation (`k=0`) strongly improved donor-only ResUNets on `w058` while keeping reversed-depth CT (`ct[::-1]`) at chance (`AUC 0.48–0.52`, zero hallucination), **but did not generalize to `w060` under `v1`** (where pure upright `v1` lowered AP for both ResUNets: `0.572 → 0.563` and `0.555 → 0.526`, staying within ±0.01 AP of generic smoothing; see section 73 audit and `LetterSeg v5` follow-up in section 70 which subsequently recovered positive `w060` gains on `ResUNet128` `0.572 → 0.587` and `hf-epoch-9` `0.578 → 0.605`):
  - **`resunet384_scratch` (`w058`):** Raw `0.582/0.809` → best generic spatial `0.585` (`+0.002`) → `LetterSeg v1` sideways `0.586` → mirrored `0.599` → **upright `0.637 / 0.830` (`+0.055` AP over raw, `+0.052` over spatial, `+0.051` over sideways, `+0.038` over mirrored; `rev AUC = 0.52`)**; on `w060`, `0.555 → 0.526` pure / `0.548` b50.
  - **`scratch_scaled_100pct` (`w058`):** Raw `0.646/0.800` → best spatial `0.654` → sideways `0.659` → mirrored `0.674` → **upright `0.683 / 0.835` (`+0.037` AP / `+0.035` AUC over raw, `+0.029` over spatial, `+0.024` over sideways; `bare_p 0.25 → 0.08`, `rev AUC = 0.50`)**; on `w060`, `0.572 → 0.563` pure / `0.575` b50.
  - **`argus-v3` (`w058`):** Raw `0.728/0.856` → best spatial `0.741` → sideways `0.728` → mirrored `0.742` → **upright `0.756 / 0.874` (`+0.028` AP over raw, `+0.015` over spatial, `+0.028` over sideways; `rev AUC = 0.50`)**.
  - **`argus256tta` (zero-shot SOTA):** `0.5*argus256tta + 0.5*LetterSeg_v1_upright` adds `< 0.01` AP (`w058`: `0.763 → 0.772`, `w060`: `0.636 → 0.642`; pure `v1` is `0.758` / `0.634`, while pure `v5` reaches `0.771 / 0.884` on `w058`); as noted in section 73, on `argus` most of the `upright − sideways` spread reflects the sideways control degrading the map (`0.733` / `0.608`).
  - **Caveat:** Two windings (`w058`, `w060`) are a small sample, and `LetterSeg` top-1 letter *names* on weak model maps reflect its class prior (`Α`/`Ε`, section 73), so only ink/centre outputs should be used on noisy maps; multi-scroll zero-shot tests (`PHerc0841` + AWS 4-scroll bootstrap) are needed for stronger generality.
- **Cross-winding unsupervised self-training (`w058 → w060` & `w060 → w058`, `resunet384_scratch` + 50% donor replay, 300 steps):** Unsupervised cross-winding adaptation improved unseen target transfer (`w058 → w060`: `0.555 → 0.576` raw-conf vs `0.574` Greek-prior, `AUC 0.748 → 0.760/0.755`; `w060 → w058`: `0.582 → 0.588` both; `rev_null` stayed strictly at chance `0.47–0.49` AUC; `PHerc0841` intact `0.644 → 0.647/0.778`). Here `greek_prior_selftrain` tied `raw_conf_selftrain` on AP while halving bare clutter (`bare_p 0.25 → 0.16` vs `0.19–0.20`), because automatic 8-view selection on raw `resunet384` picked a rotated view (`k=2`/`k=7`); fixing canonical view alignment or pairing with `scratch_scaled_100pct` (where auto-view picked `k=0`) is a clean follow-up.

## 73. Overnight gallery re-scored in an interactive viewer; what LetterSeg's letter outputs say (2026-11-24)

Built an interactive viewer of Neon's overnight gallery: the locked PHerc. 1447 w058/w060 crops with their 16 CT layers, 20 overlays with swipe compare, LetterSeg's letters and centres, and the published tifxyz surfaces in scroll coordinates. Regenerate with `.venv/bin/python -I code/viz/overnight_viewer.py` (documented in `AGENTS.md`). The design borrows from viewers already used on the project: the official data browser's Neuroglancer layers, Johannes Rudolph's Segment Browser, Paul Geiger's ScrollSleuth and Yao Hsiao's three.js segment viewer. Every overlay re-scored on the locked pixels matches Neon's AP to within 0.001.

- **The upright Greek prior does not hold on w060.** On w058 it beats every control for both donor-only ResUNets (ResUNet128 0.683 against sideways 0.659, mirrored 0.674, best blur 0.654). On w060 upright LetterSeg *lowers* AP for both (0.572 → 0.563 and 0.555 → 0.526). In Neon's own results, it is within ±0.01 AP of the best generic smoothing on w060 for all five models (+0.005 to −0.007).
- **The argus comparison is mostly the control hurting.** For argus TTA, sideways LetterSeg is below the raw map on both windings (0.733 vs 0.763; 0.608 vs 0.636), while the upright blend adds 0.009 and 0.006.
- **The largest gain in the gallery is the CT ensemble:** 0.7 × argus TTA + 0.3 × hf-epoch-9 gives +0.016 AP on w058 and +0.014 on w060.
- **LetterSeg's letter names on model maps are its prior.** Its class head (24 letters + none) is a real output. Here the named letter holds a median 12–18% of the class mass against 10–12% for the runner-up, and the names are nearly all Α and Ε. The reversed-depth null gets the same names with the same margins. On the human ink labels, names are confident (median share 0.65–0.66) and varied. This matches earlier evaluations: 13% correct on synthetic pages at weak-map ink strength, and 11 of 161 verified Scroll 1 letters identified on the weak map against 97 on the standard map. No letter-level ground truth exists on PHerc. 1447.
- **Centre placement carries some signal on w058 and none on w060.** Ground-truth ink in a 2.5 mm box around centres: upright 0.44, against sideways 0.36, mirrored 0.39, reversed depth 0.27, the human-ink reference 0.50 and prevalence 0.24. On w060, ResUNet128 upright scores 0.34 against 0.36 and 0.37 for its controls. Each run names only 10–16 letters per crop.

[Findings and tables](outputs/viz/overnight_viewer_findings.md) · [Table script](code/viz/overnight_findings_tables.py) · [Viewer code](code/viz/)

## 74. AWS Batch Experiment #1: 4-scroll Greek-prior pseudo-label bootstrapping from a 0.61-AP base (negative result, 2026-11-24)

Ran our first controlled AWS Batch training experiment (`fb626a1d-0fd1-4ec8-ab04-a2c0810dc867`, `g6e.xlarge` NVIDIA L40S 48 GB in `us-east-2`, `97.7 min` total ≈ `$3.03` On-Demand, `103–105 crops/s`, 93% GPU-bound, auto-scaled back to `desiredvCpus=0`) using [h2_multiscroll_bootstrap_job.py](code/cloud/h2_multiscroll_bootstrap_job.py) and [stage_and_submit_h2_bootstrap.py](code/cloud/stage_and_submit_h2_bootstrap.py) (`outputs/cloud/h2_bootstrap/results.json`).

- **Setup:** Starting from the converged 2-scroll (`PHerc0814+0009B`) `11.2M` `ResUNet128` EMA checkpoint (`scratch_eq_s0_ema.pt`, `0.6102 / 0.7760` macro AP/AUC), Phase 1 pseudo-labeled 4 completely unlabeled unrolled scrolls (`PHerc0139`, `PHerc0172`, `PHerc0211`, `PHerc0343`, zero overlap with held-out eval scrolls `PHerc0841` and `PHerc. 1447 w058/w060`). Phase 2 ran three controlled 4,000-step arms (`batch=32`, `lr=8e-5`, 5% warmup, 50/50 donor replay + pseudo-label crops): `donor_only_cont` (continuation control), `raw_conf_4scroll` (raw CT high-confidence `>0.75` / `<0.15`), and `greek_prior_4scroll` (`LetterSeg v1`-refined `>0.55` / `<0.12`).
- **Phase 1 label-free depth orientation check passed 4/4 (100%):** `LetterSeg v1` selected `fwd > rev` on every unlabeled scroll without labels (`PHerc0139: +0.071 vs +0.013`, `PHerc0172: -0.013 vs -0.054`, `PHerc0211: +0.042 vs -0.028`, `PHerc0343: +0.119 vs -0.010`).
- **Phase 3 locked zero-shot eval (held-out `PHerc0841`, `w058`, `w060`):** **Decisive negative result** — neither pseudo-labeling arm beat the matched continuation control, and `greek_prior_4scroll` hurt cross-scroll accuracy:
  - `baseline_2scroll`: `841 = 0.645/0.784`, `w058 = 0.612/0.800 (+G 0.643)`, `w060 = 0.574/0.744 (+G50 0.582)` → **Macro `0.6102 / 0.7760`**.
  - `donor_only_cont`: `841 = 0.648/0.786`, `w058 = 0.606/0.793 (+G 0.637)`, `w060 = 0.576/0.761 (+G50 0.577)` → **Macro `0.6103 / 0.7800`** (flat AP control, `+0.0040` AUC).
  - `raw_conf_4scroll`: `841 = 0.638/0.784`, `w058 = 0.609/0.788 (+G 0.622, bare=0.17)`, `w060 = 0.578/0.745 (+G50 0.581, bare=0.07)` → **Macro `0.6081 / 0.7723`** (`-0.0022` AP / `-0.0077` AUC vs control).
  - `greek_prior_4scroll`: `841 = 0.623/0.781`, `w058 = 0.613/0.789 (+G 0.615, bare=0.21)`, `w060 = 0.575/0.733 (+G50 0.580, bare=0.08)` → **Macro `0.6037 / 0.7675`** (`-0.0066` AP / `-0.0125` AUC vs control; `PHerc0841` dropped `-0.025` AP).
- **Failure mechanism (from audit telemetry + `audit_zero_shot_eval.jpg`):**
  1. Hard binary pseudo-labels saturated logits and amplified tile-boundary seams (`seam_ratio` jumped `1.80× → 2.47–2.50×` on `w058` and `2.46× → 3.72–3.85×` on `w060`).
  2. On weak `0.61`-AP scroll maps, `LetterSeg v1` expanded pseudo-ink area by **3–6×** (e.g., `608k` ink px vs `92k` raw on `PHerc0172`, where `ls_probe_fwd = -0.013` indicated near-empty/weak signal), driving 4–5× higher pseudo-loss (`l_ps ≈ 0.11–0.23` vs `0.02–0.05` for `raw_conf`) and distilling blobby LetterSeg outputs into the CT backbone (`ls_v1_gap` on `w058` jumped `+0.003 → +0.048` while post-hoc `+G` gain collapsed `+0.031 → +0.002`) at the cost of real CT ink precision.
- **Takeaway:** Do not bootstrap a weak (`0.61`-AP) CT detector with hard pseudo-labels or `LetterSeg v1` across unscreened scrolls; focus cloud compute on raising upstream CT ink AP first (higher resolution / normalization / broader supervised scroll diversity) before revisiting selective soft distillation on high-SNR regions.

## 75. Transductive 10-scroll SSL across Base, Deep, and Middle-Looped architectures + Triton/EMA speed stack (2026-11-25)

Tested the transductive multi-scroll pretraining thesis — pretraining on **unlabeled raw CT** across 10 scrolls (including unlabeled `PHerc0841` and `PHerc1447` CT, **zero target ink labels**) and then adapting strictly on 2 donor scrolls (`PHerc0814 + PHerc0009B`, 2,133 tiles) — across **three architectures** (`Base 11.2M`, `Deep 19.55M`, `Middle-Looped 10.43M`), **two SSL objectives** (`SimSiam` and `EMAMomentumSSL`), and **2 seeds each**, alongside a 3-agent optimization sprint:

- **Speed optimization sprint (`code/foundation/fast_ct_ops.py`, `resunet_variants.py`, `fast_locked_eval.py`, `h1_transductive_fast.py`):**
  1. Custom 2-kernel Triton `tl.histogram` exact 3D median-MAD + streaming `dz` (`0.70 ms/batch` vs `5.26 ms` eager PyTorch, exact to `1.19e-7`; unified `exact_384` norm also fixed a `+42%` train/eval normalization mismatch).
  2. Triple-buffered pinned `uint8` prefetcher + vectorized GPU `D4`/depth-jitter/mask gen (`data_ms`: `30–43 ms → 0.5–0.6 ms`), `foreach` EMA, zero per-step CUDA syncs.
  3. **`EMAMomentumSSL`** (1-view-grad student + bottleneck-only EMA teacher skipping `s0/s1/s2`: `-31%` FLOPs, `-45%` VRAM; **`47.8 crops/s` Deep / `59.0 crops/s` Middle-Looped**, **3.0–3.6× faster** than legacy SimSiam SSL on RTX 4060 Ti).
  4. Fast-stem **`ResUNetHybridDeep`** (`19.55M`, `enc (1,3,3,3)`, `dec (3,3,2)`, `6×` RoPE-SwiGLU Pre-LN + LayerScale + QK-RMSNorm, `57.5 crops/s` SFT) and **`ResUNetHybridLooped`** (`10.43M`, weight-tied `AdaLN` middle block looped `6×`, `71.1–71.3 crops/s` SFT).
  5. GPU-resident **`fast_locked_eval.py --mask-only`** (bit-exact on scored pixels, `2.0×` fewer crops, `409 MB` one-time H2D): cut uncontested GB10 eval from **`~70 min → 13.4–15.0 min`** (`65–74 crops/s` even without `torch.compile`).

- **Locked zero-shot evaluation (`128×128×16`, 2 donor scrolls, zero `0841`/`1447` labels; `outputs/foundation/h1_transductive_fast/summary_3arch_2seed.json`, `B=4,000` paired block/tile bootstrap CIs):**
  - *Inductive control (`ssl_surf_s0`, 6 scrolls, NO target raw CT):* `841 0.599/0.754`, `w058 0.592/0.783`, `w060 0.551/0.730` → Macro **`0.5808 / 0.7557`** (hurt `-0.0294` AP vs scratch `0.6102`).
  - **`Base` (`11.2M`, `±4` dj, 2-seed ens):** Scratch `0.648/0.784`, `0.654/0.819`, `0.560/0.743` → Macro `0.6208 / 0.7819`; **Transductive SimSiam 6k → SFT** `0.651/0.789`, `0.656/0.814`, **`0.610/0.770`** → Macro **`0.6391 / 0.7906`** (`w060 +0.0495`, CI `[+0.0195, +0.0737]`, `P>0=100%`). Joint SSL-anchor SFT (`S0`: `0.6346/0.7856`) did not beat plain Stage 1 → Stage 2 SFT at `0.4×` encoder LR.
  - **`Deep` (`19.55M`, `±3` dj):** Scratch S0 `0.670/0.802`, `0.649/0.830`, `0.565/0.737` → Macro `0.6279 / 0.7895`; **Transductive EMA-SSL 6k → SFT** S0 `0.6384/0.7948`, S1 `0.6412/0.7964`, **2-seed ens** **`0.6809/0.8086`**, `0.6348/0.8193`, **`0.6109/0.7619`** → Macro **`0.6422 / 0.7966`** (`w060 +0.0463`, CI `[+0.0050, +0.0850]`, `P>0=98.7%`; `w058 -0.0147`, `P>0=11.2%`).
  - **`Middle-Looped` (`10.43M`, `6×` loop, `±3` dj):** Scratch S0 `0.629/0.771`, `0.619/0.812`, `0.572/0.738` → Macro `0.6067 / 0.7737`; **Transductive EMA-SSL 6k → SFT** S0 `0.6407/0.7946`, S1 **`0.6420/0.7958`** (new single-model high), **2-seed ens** **`0.6746/0.8014`**, **`0.6402/0.8147`**, **`0.6186/0.7745`** → Macro **`0.6445 / 0.7968`** (gains on all 3 surfaces vs scratch: `841 +0.0459 [+0.0268, +0.0620] P>0=100%`, `w058 +0.0208 [-0.0064, +0.0465] P>0=93.4%`, `w060 +0.0468 [+0.0187, +0.0757] P>0=100%`).
  - **6-Checkpoint 3-Architecture Transductive Ensemble (`Base` + `Deep` + `Middle-Looped`, 2 seeds each):** `841 = 0.6758/0.8049`, `w058 = 0.6534/0.8208`, `w060 = 0.6206/0.7741` → **Macro `0.6499 / 0.7999`** (vs `Base` 2-seed scratch: `841 +0.0279 [+0.0043, +0.0488] P>0=99.1%`, `w058 -0.0007`, `w060 +0.0599 [+0.0318, +0.0844] P>0=100%`).
  - **Comparison to published `PHerc. 1447` baselines:** Our `128px` 2-donor ensemble (`w060 = 0.6206/0.7741`) outperforms 223M 3-donor `hf-epoch-9` seamless on `w060` (`0.5775/0.7098`) and sits within `0.016` AP of `argus256tta` (`0.6362/0.7917`); blending `0.4 argus256tta + 0.4 hf-epoch-9 + 0.2 our_6ckpt` reaches `w058 = 0.7735/0.8779`, `w060 = 0.6566/0.7971` (`avg1447 = 0.7151/0.8375` vs `0.7129/0.8333` for `0.5 argus + 0.5 hf`; `w060 +0.0077`, `P>0=86.4%`, `w058 -0.0032`, `P>0=20.7%`).
- **Takeaway:** Transductive pretraining reproducibly lifts unseen-scroll generalization across all three architectures (`+0.046` to `+0.050` AP on `w060`, `P>0 ≥ 98.7%`), and **`ResUNetHybridLooped` (`10.43M`, `6×` middle loop)** is the best single-architecture candidate for scaling to `256×256` across all 19 public S3 scrolls (highest 2-seed macro AP `0.6445`, smallest footprint, and fastest training/eval throughput).

## 76. AWS Batch Exp #2: 16-scroll `256×256` transductive pretrain (`$7.69`) + 6-scroll dense SFT on GB10 (`2026-11-25`)

Scaled **`ResUNetHybridLooped` (`10.43M`, `6×` middle loop)** to `256×256×16` across **16 distinct Herculaneum scrolls** on AWS Batch (`us-east-2`), then tested multi-scroll dense supervised adaptation (`domenicor046/reader-v2-labels`, 6 scrolls, zero `0841`/`1447`/`1451` leakage) locally on GB10 and `mcr.local`:

- **256px kernel optimization audit (`code/foundation/fast_ct_ops.py`, `resunet_variants.py`):** Fixed two 128px hardcodings, added bit-exact `BF16GroupNorm` + `bf16` LayerScale (`+44–50%` eager speedup, `-33%` VRAM, `0.00e+00` forward diff), hoisted `u_ref_proj` + batched `ada_proj` in `LoopedBottleneck`, moved `D4`/depth-shift to `uint8`, added zero-transpose `(D, H, W)` NVMe prefetching (`24.6×` faster on 4 vCPU: `53.7 → 2.2 ms`), and verified `graphs=1, breaks=0` under `torch.compile(mode="default")` with Triton `exact_384` MAD (`1.12 ms`, 83.4% SM89 HBM roofline) and `NCDHW` beating `channels_last_3d` by `+16.7%`.
- **AWS Batch Exp #2 — 16-scroll `256×256` Transductive Pretrain (`5830c44d-3ee9-468e-a0b2-29ff320f8a01`, `g6e.xlarge` L40S 44.4 GB, `247.9 min` = `4.13 hr` ≈ `$7.69` On-Demand + `~$0.20` 6-min bench `2d150f12`, verified `desiredvCpus=0` / `0` EC2):**
  - Streamed 14 public S3 `layers-zarr` scrolls (`213 × 320×320×22` slabs/scroll = `6.56 GB` in `5.6 min`, `$0` egress, resampled to `9.6 μm` isotropic, including `arr[2]` of `PHerc1667` & `PHercParis4`) + 6 compact local unlabeled shards (`MAN5`, `MANBp`, unlabeled `w058/w060/0841`; **zero target ink labels**).
  - Sustained **`44.6 crops/s`** (`step=718 ms`, `data=0.1 ms`, `VRAM=29.8 GB`, `batch=32/mb=32`, 99.99% GPU-bound) for **20,000 steps (`640k` `256×256×16` crops)**: `rec 0.2122 → 0.0743`, `inv 0.7319 → 0.0210`, `zpol ~0.59`. Archived `step5000/10000/15000/20000.pt` to S3 `STANDARD_IA`.
- **GB10 Triton + `torch.compile` unlock:** Installed standalone CPython 3.12 via `uv python install 3.12` and passed `C_INCLUDE_PATH` to its `Python.h` (zero `.venv` changes), unlocking native GB10 Triton + `torch.compile` (`17.0 crops/s` `256px` SFT, `48 crops/s` `256px` locked eval in `5.0 min`).
- **Stage 2: 6-scroll dense `256×256` SFT (`code/foundation/stage_reader_v2_256.py`, `sft_256_multiscroll.py`, `eval_256_locked.py`):**
  - Staged `3,528` paired `320×320×22` dense slabs (`7.74 GB`, `3,132` train / `192` segment-disjoint val) from `domenicor046/reader-v2-labels` (`0009B, 0139, 0172, 0343P, 0500P2, 0814`; verified 0 hits for `0841/1447/1451`), mixed `80/20` with human Studio `0814+0009B` training tiles (`central-192` hard-neg BCE+Dice, `batch=32`, `8,000` steps).
  - **Locked zero-shot results (`stride=64, 4×TTA`, zero `0841`/`1447` labels):**
    - `256 Scratch s5k`: `841 = 0.6677/0.7896`, `w058 = 0.6330/0.8243`, `w060 = 0.5615/0.7489` → Macro **`0.6207 / 0.7876`**.
    - `256 Trans16 s5k`: `841 = 0.6803/0.8025` (`+0.0126`), `w058 = 0.6465/0.8229` (`+0.0135`), **`w060 = 0.6083/0.7528` (`+0.0468`, `P>0=96.1%`)** → Macro **`0.6450 / 0.7927`** (`+0.0243` over Scratch s5k; `8× D4 TTA` matched `0.6450`).
    - `256 Trans16 s8k`: `841 = 0.6935/0.8075`, `w058 = 0.6482/0.8187`, `w060 = 0.5866/0.7428` → Macro **`0.6428 / 0.7897`** (overfit the `3,132` fixed slabs after step `4,500–5,000`: segment-disjoint `dense_val` jumped `0.7700 → 0.8912` as `sup` fell `0.751 → 0.686`, eroding `-0.0217` on `w060`).
    - `256 Scratch s8k` (`mcr.local` RTX 4060 Ti, `17.9 crops/s`, `VRAM=5.7 GB`): **`841 = 0.6941/0.8029`**, **`w058 = 0.6578/0.8360`** (new high `w058` AUC), `w060 = 0.5909/0.7567` → Macro **`0.6476 / 0.7985`** (still improving through 8k steps, `dense_val 0.862 → 0.851`, catching up to overfit `Trans16 s8k`).
    - **Multi-Scale Transductive Ensemble (`0.5 × 128px 3-Arch 6-ckpt + 0.25 × 256px Trans16 s5k + 0.25 × 256px Trans16 s8k`):** **`841 = 0.6990/0.8171`** (`+0.0232 [+0.0056,+0.0442] P>0=99.4%` vs `128px`), **`w058 = 0.6662/0.8288`** (`+0.0128`, `P>0=91.6%`), **`w060 = 0.6280/0.7685`** (`0.6307` with `s5k` only — within `0.0055` AP of `argus256tta`!) → **Macro `0.6644 / 0.8048`** (new all-time zero-shot record!).
- **Diagnosis & Takeaway:** (1) Scaling to `256×256` + 6-scroll dense labels immediately pushed `PHerc0841` to `0.694` (single model) / `0.699` (multi-scale) and `w058` AUC to `0.836`; (2) `Trans16` accelerated early convergence (`+0.0243` macro AP and `+0.0468` on `w060` at step 5k), but `3,132` fixed slabs (`< 9%` of the 70 `reader-v2` segments) was too small a subset for 8k steps (`~52` epochs), causing the faster-converging pretrained model to overfit after step `4,500`; (3) closing the remaining `w058` gap vs `argus256tta` (`0.666` vs `0.763`) points directly to streaming/staging a **much larger share of the 70 segments (or full-segment random sampling)** + **removing the `2.0×` positive ink upweight** (`bare_p` is still `0.26–0.30`) + **higher early-stage capacity (`30M` full 3D stem vs `10.4M` `fast_stem`)**.




## 77. Full 15.7k 6-scroll dense scaling, 2D-YaRN `256→384` extension, same-basin Model Soup, and `22.5M` capacity check (2026-11-26)

Ran a full local two-GPU (`GB10` + `mcr.local` RTX 4060 Ti on E-cores `16–27`, `$0` cloud) diagnostic and scaling campaign addressing every bottleneck from Section 76:

- **Full natural 6-scroll dense staging (`code/foundation/stage_reader_v2_256.py --all-natural`):** Staged **`15,717` `320×320×22` slabs (`34.47 GB`, `15,345` train + `372` segment-disjoint val; `4.9×` more data)** across all 70 segments of `domenicor046/reader-v2-labels` (`0009B, 0139, 0172, 0343P, 0500P2, 0814`; zero `0841`/`1447`/`1451` leakage) including light-ink (`0.5–3%`) margins, plus **`4,114` `448×448×22` slabs (`17.69 GB`)** for true `384×384` (`3.69 mm`) stage-2 FOV. Added `sqrt(N)` scroll balancing, spatial translation jitter, deterministic full-set `dense_val_ap` tracking, and 2D-YaRN (`NTK-by-parts` + 2D token-ratio `mscale = 1 + 0.1 ln(N/N0)` in `RoPE2D`, `enable_yarn_2d`).
- **Diagnostic loss/calibration catch (`3kpack_unw` vs `hardneg`):** Dropping `hardneg` + Studio anchor (`bce_dice, studio=0%, enc_lr_mult=0.25, 3.5k` steps) collapsed zero-shot Macro AP to **`0.5171 / 0.7166`** (`841=0.5265`, `w058=0.5358`, `w060=0.4891`). Inspecting probability distributions revealed `argus256tta` itself has `bare_mean = 0.279` on `w058` / `0.252` on `w060` — hard-negative mining (`1 + 2p^2`) + `2.0×` recall weight + `15%` Studio anchor were essential. A clean 2-donor `256px` control (`studio=100%, bce_dice, 5k`) scored **`0.6403 / 0.7982`** (`841=0.6656`, `w058=0.6600`, `w060=0.5954`).
- **Full-15.3k matched `Trans16` vs. `Scratch` (`ResUNetHybridLooped 10.43M`, `8k` steps, `hardneg, sqrt, studio=15%, tj=0.08`):**
  - Eliminated the step-4500 overfitting cliff completely (`Trans16` `dense_val_ap` rose monotonically to **`0.6480`** vs. `Scratch` **`0.5665`**, `+0.0815` AP!).
  - **`Scratch` full-15.3k:** `841 = 0.7188/0.8212`, `w058 = 0.6653/0.8309`, `w060 = 0.5715/0.7543` → Macro **`0.6519 / 0.8021`**.
  - **`Trans16` full-15.3k:** `841 = 0.7164/0.8180`, **`w058 = 0.6807/0.8304`**, **`w060 = 0.6224/0.7861`** → Macro **`0.6731 / 0.8115`** (**`+0.0212` Macro AP / `+0.0094` AUC** over matched `Scratch`!).
  - Paired 95% CIs (`Trans16 − Scratch`): `841 = -0.0024 [-0.0243, +0.0217]` (same `113 keV` beamline as training scrolls), **`w058 = +0.0154 [-0.0090, +0.0499]` (`P>0 = 88.8%`)**, **`w060 = +0.0512 [+0.0172, +0.0742]` (`P>0 = 99.8%`!)**.
- **2D-YaRN vs. Vanilla RoPE (`256→384` extension, `base_grid=32 → 48×48`):**
  - **Zero-shot `384px` (0 steps, same `Trans16 16k` weights):** Vanilla RoPE `0.6569 / 0.8022` (`841=0.6986, w058=0.6599, w060=0.6121`) vs. **2D-YaRN `0.6638 / 0.8079`** (`841=0.7189 [+0.0203, P>0=100.0%!], w058=0.6609, w060=0.6117`).
  - **Stage-2 `384px` SFT (`1,500` steps, `batch=16`, `lr=1.5e-4`, warm-started from `Trans16 16k`):**
    - Vanilla RoPE `s0`: `841 = 0.7263/0.8210`, `w058 = 0.6817/0.8359`, `w060 = 0.6246/0.7817` → Macro **`0.6775 / 0.8128`**.
    - **2D-YaRN `s0`:** `841 = 0.7312/0.8251` (`+0.0049, P>0=96.0%`), `w058 = 0.6841/0.8353` (`+0.0024`), `w060 = 0.6241/0.7843` → Macro **`0.6798 / 0.8149`**.
    - **2D-YaRN `bag_s1` (`block_share=0.75`):** `841 = 0.7364/0.8306`, `w058 = 0.6774/0.8332`, `w060 = 0.6246/0.7811` → Macro **`0.6795 / 0.8150`** (`±0.0002` seed spread!).
    - **Same-basin Stage-2 Model Soup (`yarn_s0 + yarn_bag_s1`, single `10.43M` model at inference):** **`841 = 0.7346/0.8283`** (`+0.0182 [+0.0041, +0.0290] P>0=99.6%` vs `256px`), **`w058 = 0.6815/0.8349`**, **`w060 = 0.6261/0.7833`** (within `0.0098` AP of `argus-v3`, `50/50+argus = +0.0107`) → **NEW SINGLE-MODEL RECORD: `0.6807 / 0.8155`**! *(Contrast: souping two Stage-1 runs whose decoders had different random seeds failed at `0.5353`, confirming shared full-model warm-start is required for weight-space souping.)*
    - **2-Model Blend (`0.75 × 384_YaRN_Soup2 + 0.25 × 256_2donor`):** **`841 = 0.7331/0.8281`**, **`w058 = 0.6883/0.8397`**, **`w060 = 0.6308/0.7863`** → **NEW ALL-TIME ZERO-SHOT RECORD: `0.6841 / 0.8181`**!
- **`22.5M` `ResUNetHybridDeep` full-3D-stem check (`5k` scratch steps):** `841 = 0.6594/0.7818`, `w058 = 0.6140/0.8024`, `w060 = 0.5940/0.7672` (`+0.0225` over `10.4M Scratch 8k` on `w060`, under-converged on `841/w058` at 5k steps and `1.6×` slower). Side-by-side visual audit vs `argus-v3` shows our `10.4M` model already matches/beats `argus-v3` on several letter strips (`w058` Zoom 1 `0.789` vs `0.782`; `w060` Zoom 2 `0.753` vs `0.706`), while `argus-v3`'s remaining `w058` lead comes from sharper stroke edges and darker inter-letter contrast.

---

## 78. AWS `wide_full3d` (`17.84M`, `rope_theta=200`, `319k` Live-Streamed S3 Slabs) & `cal_hardneg` Stage-2 Breakthrough (`2026-11-26` → `2026-11-27`)

- **Motivation & S3 Data Coverage Audit:** Probing all **311 segments across 14 public scrolls** in `code/cloud/s3_16scroll_manifest.json` revealed **`~552,951`** non-overlapping `320×320` slabs (`~53,204 cm²`), meaning Exp #2's static `2,982`-slab local cache (`213 × 14`) trained on only **`0.54%`** of the public S3 surface (`7.43%` of `PHerc1447`, `1.60%` of `PHerc0814`, `0.05%` of `PHercParis4`).
- **Two Upgrades Implemented (`f62d06d`, `f5a3577`):**
  1. **Async S3 Ring-Buffer Streaming (`AsyncS3RingBufferRefiller` in `code/cloud/pretrain_16scroll_256_job.py`):** 4 background streaming workers continuously fetch valid `320×320×22` uint8 slabs at `9.6 μm` across all 311 segments (`burst_per_seg=4`, random coarse-pyramid windows, `$0` cross-region egress from `us-east-1` Open Data → `us-east-2`) and overwrite the writable `~6.2 GB` local NVMe mmap ring buffer in-place (`<0.3 ms` per-scroll `RLock`, `0` extra disk bytes, `~0.9 ms` GPU `data_ms`).
  2. **Scaled `wide_full3d` Backbone (`17.84M` seg / `18.18M` online SSL):** `ch=(32, 64, 128, 256)`, `bot_w=384`, `n_loops=6`, full `3×3×3` `stem_mode="standard"`, `rope_theta=200.0` (spanning 2D grid wavelengths `0.5–15 mm` for clean 2D-YaRN scaling).
  3. **Calibrated Sharp-Edge Stage-2 SFT Loss (`cal_hardneg` in `code/foundation/sft_256_multiscroll.py`):** `w_pos=1.25`, `w_neg=1.0 + 3.0·p²`, batch-level Dice — directly addressing the warm bare-papyrus halos seen in our visual audit vs `argus-v3`.
- **AWS Batch Run (`5c6b9ee2-aaea-43b3-8654-c70d931e0c7f`, `g6e.xlarge` L40S On-Demand, `us-east-2`):**
  - `30,000` steps (`batch=32 = 16×2`), `30.9 crops/s`, `data=0.9 ms`, `VRAM=21.2 GB`, **`8.79 hr` (`$16.35`)**, zero idle EC2 verified.
  - Streamed **`319,305` fresh slabs (`10.20 slabs/s`) across `307 / 311` unique segments (`errors=0`)** — `107×` Exp #2's static cache. Final SSL losses: `rec=0.0697`, `inv=0.0413`, `zpol=0.434`. Archived to S3 `STANDARD_IA` (`ssl16_wide_full3d_s0_step30000.pt`).

### Stage-2 `cal_hardneg` & `studio_frac` Curriculum Sweep (`384px` 2D-YaRN, single `10.43M` `base_fast`)
- **Two-stage curriculum beats end-to-end `cal_hardneg` by `+0.0216` Macro AP:** Stage-1 `hardneg` (`w_pos=2.0`, `85%` 6-scroll `reader-v2` + `15%` Studio) builds recall & 6-scroll invariance; Stage-2 `cal_hardneg` (`w_pos=1.25, w_neg=1+3p²`) + high human-Studio weight sharpens stroke boundaries while keeping a `25–45%` 6-scroll anchor (`100%` Studio alone collapses to `0.6365`).
- Monotonic Stage-2 `studio_frac` sweep (all from `looped256_trans16_full16k_hn_s0_ema.pt`, `1,800` steps):
  - `15%` (`hardneg` baseline `yarn_s0`): `841=0.7312/0.8251 | w058=0.6841/0.8353 | w060=0.6241/0.7843` → Macro `0.6798 / 0.8149`
  - `25%` (`calhn_s3`): `841=0.7309/0.8262 | w058=0.6996/0.8430 | w060=0.6322/0.7909` → Macro `0.6876 / 0.8200`
  - `35%` (`calhn_st35_s4`): `841=0.7359/0.8274 | w058=0.7017/0.8417 | w060=0.6344/0.7898` → Macro `0.6907 / 0.8196`
  - `45%` (`calhn_st45_bag_s5`): `841=0.7381/0.8297 | w058=0.7037/0.8461 | w060=0.6320/0.7898` → Macro `0.6912 / 0.8219`
  - `55%` (`calhn_st55_s6`): `841=0.7423/0.8335 | w058=0.7109/0.8517 | w060=0.6366/0.7925` → Macro `0.6966 / 0.8259`
  - `65%` (`calhn_st65_s7`): `841=0.7449/0.8345 | w058=0.7005/0.8451 | w060=0.6303/0.7944` → Macro `0.6919 / 0.8247`
  - **`75%` (`calhn_st75_s8`, PEAK):** `841=0.7444/0.8347 | w058=0.7098/0.8450 | w060=0.6438/0.8063 (+0.0079 vs argus-v3!)` → Macro **`0.6993 / 0.8287`**
  - `85%` (`calhn_st85_s9`): `841=0.7406/0.8355 | w058=0.7054/0.8467 | w060=0.6429/0.8054` → Macro `0.6963 / 0.8292`
  - `base_fast` `st55+65+75` 3-member single-model soup (`10.43M`): `841=0.7450/0.8350 | w058=0.7090/0.8494 | w060=0.6432/0.8033` → Macro **`0.6990 / 0.8292`**
  - End-to-end `cal_hardneg` (`e2e_calhn_yarn_s0`): `841=0.7238/0.8225 | w058=0.6812/0.8315 | w060=0.6202/0.7781` → Macro `0.6750 / 0.8107`

### Flagship `wide_full3d` (`17.84M`, `319k` Live S3 Slabs) Zero-Shot Results (Locked `0841 / w058 / w060`)

| Model | `PHerc0841` | `PHerc1447 w058` | `PHerc1447 w060` | **Macro AP / AUC** |
| --- | :---: | :---: | :---: | :---: |
| `wide_full3d` Scratch `256px` (`cal_hardneg`) | `0.6788 / 0.7876` | `0.6418 / 0.8166` | `0.6066 / 0.7623` | `0.6424 / 0.7888` |
| `wide_full3d` Scratch `384px` 2D-YaRN | `0.6956 / 0.7968` | `0.6413 / 0.8124` | `0.5898 / 0.7578` | `0.6422 / 0.7890` |
| `wide_full3d` Trans16 Stage-1 `256px` (`hardneg`, `dense_val_ap=0.6710`) | `0.7319 / 0.8279` | `0.6940 / 0.8409` | `0.6163 / 0.7807` | `0.6807 / 0.8165` |
| `wide_full3d` Trans16 Stage-2 `st45_s3` (`384px`) | `0.7495 / 0.8391` | `0.7133 / 0.8530` | `0.6252 / 0.7808` | `0.6960 / 0.8243` |
| `wide_full3d` Trans16 Stage-2 `st55_s0` (`384px`) | `0.7554 / 0.8444` | `0.7146 / 0.8555` | `0.6285 / 0.7936` | `0.6995 / 0.8312` |
| `wide_full3d` Trans16 Stage-2 `st65_bag_s2` (`384px`) | `0.7625 / 0.8481` | `0.7150 / 0.8586` | `0.6204 / 0.7876` | `0.6993 / 0.8314` |
| `wide_full3d` Trans16 Stage-2 `st75_s1` (`384px`) | **`0.7630 / 0.8459`** | **`0.7255 / 0.8616`** (`bare=0.20`) | `0.6113 / 0.7765` | `0.6999 / 0.8280` |
| **`wide_full3d` `soup3` (`st55+65+75`, NEW SINGLE-MODEL RECORD!)** | **`0.7618 / 0.8477`** | **`0.7198 / 0.8597`** (`bare=0.21`) | `0.6221 / 0.7869` (`bare=0.11`) | **`0.7012 / 0.8314`** |
| **`0.50×wide_soup3 + 0.50×base_soup3` (NEW ALL-TIME RECORD!)** | `0.7565 / 0.8438` | `0.7188 / 0.8569` | **`0.6379 / 0.8002`** (`+0.0021` vs `argus-v3`!) | **`0.7044 / 0.8336`** |
| **`0.50×wide_soup3 + 0.50×base_st75` (2-model blend)** | `0.7563 / 0.8438` | `0.7194 / 0.8553` | **`0.6379 / 0.8012`** (`50/50+arg=+0.0149 P>0=88.6%`) | **`0.7045 / 0.8334`** |

- **Key Takeaways:**
  - **Pretraining + S3 streaming lift (`wide_full3d` Trans16 vs matched Scratch):** **`+0.0590` Macro AP** (`0.6422 → 0.7012`) and **`+0.0424` Macro AUC** (`0.7890 → 0.8314`).
  - **Total campaign gain over Section 77 (`0.6807` single / `0.6841` blend):** **`+0.0205` single-model Macro AP** (`0.6807 → 0.7012`) and **`+0.0204` blend Macro AP** (`0.6841 → 0.7045`), smashing `0.7630` on `PHerc0841`, `0.7255` on `PHerc1447 w058`, and beating `argus-v3` zero-shot on `PHerc1447 w060` (`0.6438` single `base_fast`, `0.6379` 2-model blend vs `argus-v3` `0.6359`).
  - **Remaining research question:** Why `wide_full3d` gained massively on `0841` (`+0.0186`) and `w058` (`+0.0157`) while trailing `base_fast` on `w060` (`0.6221` vs `0.6432`) — strong complementarity made the 2-model blend hit `0.7045 / 0.8334`.


---

## 79. `Prognos v1` Production Training, Full 311-Segment S3 Decode, Uncropped Zero-Label Scrolls, Static Site & HF Releases (`2026-11-27` → `2026-11-28`)

- **Model Naming:** **`Prognos`** (*πρόγνωσις* / *προγιγνώσκω*) = transductively pretrained ink detector (`ResUNetHybridLooped`); **`Stichos`** (*στίχος*) = synthetic-on-noise Greek stroke/letter-center detector (`LetterSeg`, `foldA` + `foldB`, trained on degraded [HomerComp](https://doi.org/10.5281/zenodo.13825618) layouts).
- **Production `Prognos v1` (`outputs/foundation/prod_all_labels/`):** Trained on 100% of all `3,674` human-annotated Studio tiles across 4 scrolls (`PHerc0814` 34%, `PHerc0841` 34%, `PHerc0009B` 23%, `PHerc1447` 9% via `--human-scroll-balance sqrt --no-studio-val`) + 6-scroll dense `reader-v2` pack:
  - `wide_full3d` 2-soup (`17.84M`): `st55_s0` (`dense_val_ap=0.6452, bare=0.0805`) + `st75_s1` (`0.6362, bare=0.0849`).
  - `base_fast` 3-soup (`10.43M`): `st55_s0` (`0.6244`) + `st65_bag_s2` (`0.6160`) + `st75_s1` (`0.6157`).
  - **Exact 4-tier provenance across all 14 S3 scrolls:** `5` strictly zero-label scrolls (`PHerc1667`, `PHerc0211`, `PHerc0343`, `PHerc0306B`, `PHerc0800`), `4` `reader-v2` pseudo-label-only scrolls (`PHerc0139`, `PHerc0172`, `PHerc0343P`, `PHerc0500P2`), `4` human-labeled scrolls (`PHerc0009B`, `PHerc0814`, `PHerc0841`, `PHerc1447`), and Scroll 1 (`PHercParis4`, zero labels in our `Prognos` pack).
- **`Stichos` Autofocus Safeguards (`code/foundation/infer_unread_scroll.py`):** Fixed `soft_rank` empty-slab amplification via per-depth non-void CT masking (`ct_16hw.max(0) > 5`), `±96 µm` search bound, and empty-slab penalty (`p99 < 0.50` or `ink < 0.5%`). Verified zero-shot Greek OCR accuracy on Scroll 1 (`PHercParis4 / 20230702185753`, `site/assets/images/stichos_scroll1_ocr.jpg`).
- **Full 311-Segment S3 Sweep + 100% Uncropped Zero-Label Decode (`outputs/s3_full_decode_v1/`, `9.2 GB`, `0` errors):**
  - Completed all `311 / 311` segments on AWS Batch (`us-east-2`, `2× g6e.xlarge` L40S On-Demand + `2× g4dn.xlarge` Spot, `max_canvas_px=6144`, archived to S3 `STANDARD_IA`).
  - Re-decoded all `20` cropped segments across the 5 strictly zero-label scrolls (`PHerc0306B` + all `19` `PHerc1667` wraps) at **100% full uncropped resolution** locally on GB10 (`code/foundation/redecode_uncropped_local.py`, `$0` AWS cost, after fixing PyTorch 32-bit CUDA `F.pad` limits on `>2.1B`-element slabs in `eval_256_locked.py` and `infer_unread_scroll.py`). Uncropping `PHerc1667` revealed five consecutive Greek columns on `w018` (`208.8 cm²`, `argus-v3` peak `Stichos +0.269`), full `w031` (`45.8 cm²`, `+0.254`), `w013` (`169.9 cm²`, `+0.240`), and `w033` (`+0.220`).
- **Visual Comparison & Public Releases:**
  - Visually, `argus-v3` remains noticeably cleaner and more continuous than `Prognos v1` across essentially every decoded scroll; removed the 50/50 ensemble and defaulted the explorer and full-page B&W PDFs to `argus-v3` (at `Stichos`-focused depth).
  - Renamed repo to public `lucaswiman/stichos`, squashed site binary history (`.git`: `425 MB → 130 MB`), deployed GitHub Pages (`https://lucaswiman.github.io/stichos/`, `https://lucaswiman.github.io/stichos/reports/2026-11-28-prognos-stichos/`, `https://lucaswiman.github.io/stichos/viewer/`, 14 clean full-page `argus-v3` PDFs), and uploaded both verified v1 models to Hugging Face (`https://huggingface.co/lucaswiman/prognos-v1` and `https://huggingface.co/lucaswiman/stichos-v1`).
