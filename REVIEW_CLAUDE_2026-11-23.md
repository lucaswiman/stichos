# Review of sections 41–70 and gates for a larger pretrain (2026-11-23)

Claude's read of the work logged since the November 20 brief: sections 41–62 (pretraining, transfer and radar series) and 63–70
(dense 3D→2D ResUNet, pretraining gate, 384 px model, LetterSeg v3/v4, AWS Batch). Written for the user, Astra and Neon.
One new measurement was made for this review: argus-v3 scored on exactly the pixels the new models were scored on
(scripts in `code/review/`). Nothing else in the repo was changed.

## Summary

- The one real advance is the dense 3D→2D ResUNet (sections 64–65). Trained on two donor scrolls only, it reaches AP of about
  0.6 on the unseen test surfaces and beats the team's tequila and ink9um models on PHerc. 1447.
- No experiment yet shows that self-supervised pretraining pays for its compute once all labels are used. The scratch model
  given about the same GPU time scores slightly higher (0.617 against 0.607 macro AP).
- argus-v3 is still ahead by 0.06–0.12 AP on every test surface, scored on identical pixels.
- No model, ours or public, shows writing on PHerc. 1451.
- Recommendation: do not fund a larger pretrain yet. Cheaper steps come first (more labelled scrolls, a long-schedule baseline, an
  ensemble test with argus), then the gates below decide.

## What holds up

- **Dense per-pixel training on wide crops** (16 × 128 × 128, sections 64–65). The archived donor-only reader in Astra's
  benchmark averaged AP 0.384 / 0.357 (PHerc0841 w00 / PHerc. 1447; `outputs/foundation/experiment_summary.md`). The ResUNet
  reaches 0.63–0.65 on PHerc0841 tiles and 0.58–0.65 on w058.
- **Frozen DINOvol features are a poor basis for ink at 9.6 µm**: 0.40 against 0.62 AP on PHerc0841 (section 65).
- **The reversed-depth null stays at chance** for every supervised ResUNet (AUC 0.47–0.51 on PHerc. 1447).
- **The seam fix** (section 68) is a genuine bug fix and was applied to every model.
- **Per-crop robust normalisation matters**: anchoring to the donors' intensity baseline cost 0.07 macro AP (section 68).
- **Astra's controls (sections 41–62) are careful, and mostly negative**:
  - CT objectives that reconstruct well mostly stop helping ink once ink and bare sites are matched on intensity, contrast and
    groove response (section 55).
  - Including the target scroll's own CT in pretraining is worth about 0 AP (section 44).
  - Pretraining does help on exposed fragments with infrared tracings (sections 57–58). That is a different problem from rolled
    sheets.
  - The radar and navigation series (sections 59–62) does not lead toward ink images. I would stop it.

## Same-pixel comparison with argus-v3

argus-v3 run with 256 px tiles, stride 128, Hann blending and 8-fold test-time augmentation, on the same pixels as sections 65–69.
For PHerc. 1447 these are the label grid inside the certainty mask (`load_pherc1447_winding`); for PHerc0841, the 48 Studio tiles
chosen by `load_supervised_studio_tiles(("PHerc0841",), 48, seed=99)`, every labelled pixel (4.06 M, ink prevalence 0.316).

| Surface | argus-v3 AP / AUC | argus, reversed depth (AUC) | Best ResUNet AP / AUC (model) | tequila AP / AUC | ink9um AP / AUC |
|---|---|---|---|---|---|
| PHerc0841, 48 tiles | **0.758 / 0.853** | 0.604 | 0.654 / 0.794 (pretrained, 128 px, seamless) | – | – |
| PHerc. 1447 w058 | **0.763 / 0.872** | 0.468 | 0.646 / 0.800 (scratch 19M, seamless); AUC 0.809 (384 px) | 0.595 / 0.758 | 0.573 / 0.757 |
| PHerc. 1447 w060 | **0.636 / 0.792** | 0.496 | 0.572 / 0.748 (scratch 19M, seamless) | 0.433 / 0.657 | 0.370 / 0.586 |

Without augmentation argus scores 0.748 / 0.846 on PHerc0841 and 0.761 / 0.869 on w058. The PHerc. 1447 rows reproduce the
section 35 numbers. Code: `code/review/argus_same_pixels_1447.py` (stored maps, CPU only) and `code/review/argus_same_pixels_0841.py`
(runs argus on the GPU, about 25 minutes while shared with another job).

Two points from this table:

- **argus-v3 is a fair zero-shot comparator on both scrolls.** Its card and checkpoint config say PHerc. 841 and 1447 were never
  used in its training (section 35). The figure label "argus-v3 (trained WITH PHerc. 1447)" in
  `code/foundation/resunet_384_wholeletter.py` is wrong and should be corrected.
- **Depth reversal is a weak null on PHerc0841 tiles.** argus scores AUC 0.60 there with the planes reversed, against 0.47–0.50
  on PHerc. 1447. Section 41 found the same for Hecate on PHerc0841. Report each model's reversed score instead of assuming 0.5.

## Corrections needed in the log

1. **"New zero-shot high of 0.809 AUC on w058" (section 69 and the log header)** is a high among our own models only. argus
   scores 0.872 on the same pixels.
2. **"Decisively passing the +0.02 AP cloud-scaling gate" (section 67).** The gate written in `SCROLL_FOUNDATION_MODEL.md` asked
   for gains in 2 of 3 seeds and an equal-compute scratch control. One seed was run. A near compute-matched comparison exists in
   the results:

   | Model | GPU time | Macro AP, seamless evaluation |
   |---|---|---|
   | `scratch_scaled_100pct` (19.0M, 10,000 steps) | about 94 min | 0.617 |
   | `pretrained_base_100pct` (11.2M) | 52 min pretraining + about 39 min fine-tuning | 0.607 |

   At 100% labels the gate fails. At 10% labels pretraining wins on one seed (0.391 against 0.321), but both models are close to
   chance on PHerc. 1447 (AUC 0.54–0.62). Sources: `outputs/foundation/resunet_pretrain_gate/gate_results.json`,
   `pretrain_history.json`, `outputs/foundation/resunet_v3_combined/phase1_repro_seamless.json`.
3. **The 384 px model (section 69)** has the best w058 AUC (0.809), but its macro AP (0.594) is lower than the 128 px models'
   (0.607–0.617). It is one seed, and "LetterSeg nails 5/5 top-row letter centres" describes one 2 cm strip.
4. **The PHerc0841 test differs between series.** Sections 65–69 use 48 Studio tiles chosen to contain both ink and bare
   papyrus. Section 35 and Astra's benchmark use the w00 labels. The numbers cannot be compared across the two.
5. **LetterSeg v3 (section 70)** improved on the standard Scroll 1 map: letters found and identified rose from 97 to 107, and
   told-where from 98 to 108. On the weak map both fell: told-where from 22 to 18, identified from 11 to 9
   (`outputs/letterseg/eval_foldA.md`, `eval_foldA_v3_long.md`).
6. **Wording.** "Breakthrough", "decisively", "proving" and "strictly superior" describe single-seed differences of 0.01–0.02 AP.

## Structural problems

- **The test set has become a development set.** PHerc0841, w058 and w060 have now scored dozens of variants across sections
  42–69 and steered normalisation, window size, negatives and architecture. The 39 registered Paris pairs (sections 57–63) have the
  same problem.
- **Two donor scrolls, and a validation loss that does not predict transfer.** At 10% labels the scratch model has the better
  donor validation loss (0.671 against 0.687) but much worse transfer. Selecting checkpoints by donor validation loss is weak.
  In the 100% runs the best step was the last step, so the models were still improving when stopped.
- **No seed-to-seed spread on the dense line.** Most of the differences that drove decisions are 0.01–0.02 AP.
- **LetterSeg changes are judged on reading, not on refereeing.** The user has set machine reading aside. What matters for the
  letter prior is telling the right depth order from the wrong one, and better maps from worse ones (sections 35–36). LetterSeg v3
  has not been run on those tests.
- **The PHerc. 1451 trial with the ResUNet has little power.** On the PHerc. 1447 positive control its maps gave a mean letter score
  of +0.028 forward against −0.009 reversed on w058 (14 frames, none at 0.15), and +0.041 against −0.035 on w060 (one frame at
  0.15; `outputs/foundation/pherc1451_dryrun/summary.json`). argus on the published w058 surface gave +0.066, with 18% of frames at
  0.15 (section 36; a different frame set). A null on PHerc. 1451 from these maps says less than a null from argus.

## Before any larger pretrain (all on the Spark)

1. **One locked evaluation script.** The same pixels for every model, with an argus row, each model's reversed-order score, seam
   ratio, and letter score forward minus reversed on PHerc. 1447 frames. Record its hash with every result.
2. **A sealed test** that no variant has seen, scored once at the end. Candidates:
   - Labelled Paris 4 segments: not a donor scroll, and never scored by a ResUNet. argus trained on Paris 4, so there is no argus
     comparison there.
   - The infrared-traced fragments, as a check against photographed ink.
   - Leave whichever is chosen out of self-supervised pretraining, or report its results as transductive.
3. **More labels before pretraining.** Add argus's own training labels (`domenicor046/reader-v2-labels`: 70 segments from six
   scrolls, none of them PHerc0841 or 1447; licence to check) to the scratch ResUNet's donor pool. This tells whether the gap to
   argus comes from data or from architecture, and gives a third donor scroll for selecting checkpoints by transfer.
4. **A long-schedule baseline.** The Studio team's ResUNet was trained on this same donor data plus PHerc0841 for 74,250 updates
   (weights in `data/studio-training-data/donor-studio-resunet-scratch-20260926/hf-epoch-9/`). Our runs stopped at 5,000–10,000
   updates. Score it zero-shot on w058 / w060 (not on PHerc0841, which it trained on). Its package is downloaded code: read it
   before running it, and load the weights with safetensors.
5. **An ensemble test with argus.** Average the ResUNet's map with argus's on w058, w060 and the PHerc0841 tiles. If the average
   beats argus by at least 0.02 AP, the ResUNet carries information argus lacks.
6. **Three seeds** for every arm that a decision rests on.

## Gates for a larger pretrain

All on the sealed test with three seeds, unless stated. These are proposed decision rules.

| Gate | Requirement | Status today |
|---|---|---|
| **G1 Compute-matched** | Pretraining plus fine-tuning beats the best scratch model given the same total GPU time by at least 0.02 macro AP, at 100% of available labels; positive on every test scroll in at least 2 of 3 seeds | Fails: −0.010 (one seed) |
| **G2 Scaling** | At small scale, pretrain on about 5, 10 and 21 scrolls at fixed compute: transfer AP must rise from 10 to 21 scrolls by more than the seed-to-seed spread. Test 1× against 3× steps the same way | Not run |
| **G3 Labels against pretraining** | The gain from pretraining exceeds the gain from adding the reader-v2 labelled scrolls to a scratch model at equal cost | Not run |
| **G4 argus bar** | The projected end model reaches argus on identical pixels, or improves on it in an ensemble by at least 0.02 AP | −0.06 to −0.12 AP; ensemble not run |
| **G5 Legibility** | Letter score forward minus reversed on PHerc. 1447 at least argus's, and the maps are not judged worse than argus's in a blind side-by-side of matched crops | ResUNet below argus on letter score |
| **G6 Engineering** | The `AGENTS.md` checks: GPU saturated on the Spark, resume from checkpoint, itemised cost with a hard cap, the user's approval | Batch smoke test passed |

**For PHerc. 1451 itself, fix the success test before running.**

1. A positive control on PHerc. 1447 with the same model, depths and frames, showing clear forward-against-reversed separation.
2. On PHerc. 1451, the best letter score over the whole search must exceed the 95th percentile of the same search run on
   rearranged frames (the section 41 calibration).
3. The result must replicate on a contiguous stretch of surface held back for that purpose.
4. The candidate passes blind viewing of raw CT, predicted ink and controls side by side.

## Side notes

- **Neon's 384 px pretrained run** (section 69, arm 2) was still fine-tuning at the time of writing; pretraining had finished
  (`resunet384_enc_1500.pt`). Its comparison with the scratch 384 px run has the same gap as section 67: the scratch arm had 3,500
  steps and no extra compute.
- **PHerc. 1451's own CT** may legitimately go into pretraining for the final 1451 run, since it has no labels; only PHerc0841 and
  1447 must stay out while they are test scrolls. Section 44 found that target-scroll CT is worth about 0 AP, so this is not a lever.
- **AWS.** The Batch setup in section 70 follows the agreed rules (scale to zero, vCPU caps, auto-expiry, Standard-IA for kept
  objects). One correction to `AGENTS.md`: the open-data bucket is not requester-pays (we read it unsigned), so cross-region
  transfer is billed to the bucket owner ([S3 pricing](https://aws.amazon.com/s3/pricing/)). Streaming it to us-east-2 should cost
  us nothing, while copying shards into our bucket adds storage cost. I did not query the AWS account for this review.
