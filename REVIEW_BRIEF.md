# Review brief: where this project stands and where it is stuck (2026-11-20)

Written for a reviewer who has not followed the work. The full log is `EXPERIMENTS.md` (sections 1-40, oldest first, with a status
table at the top). This brief covers the last two days in enough detail to judge whether we are missing something.

## The question we want reviewed

We have a letter model that can tell whether an ink image contains writing. Every attempt to use it to *improve* ink detection or
surface geometry by optimisation has failed in the same way (it invents letters), while it works as a pass/fail test. On a scroll
where the best public ink model shows nothing (PHerc. 1451), we have no way to produce ink at all. Is there a use of the letter
prior, or of anything else here, that we have not tried and that could produce ink on such a scroll without labels?

## Goal (the user's)

Read carbonised Herculaneum scrolls from CT scans (Vesuvius Challenge). Specifically: use a handwriting / letter model as a strong
prior to rate and train ink-detection models, including on unread scrolls, and to unroll scrolls without manual labelling. The
product is ink images for people to read; machine transcription is not a goal. The score must not depend on mirroring.

## Terms

- **Surface / segment**: a flattened sheet of papyrus, stored as a grid of 3D points (`tifxyz`). Reading it means sampling the scan
  on 16 planes along the surface normal, 9.6 um apart, and running an ink model on that stack.
- **argus-v3**: the best public ink model for scans at 8.6-9.5 um (community model; weight average of four fine-tunes of Reader V3).
  Its training labels are ink maps from finer scans of the same papyri, not human annotation. Local copy `models/argus-v3/`.
- **Letter model (LetterSeg)**: our network trained on Greek handwriting pages; it marks letter centres in an ink image.
- **Letter score**: for a 1 cm frame of an ink map, letter-centre strength minus the same after shuffling the frame in 8 x 8 blocks.
  About +0.05 to +0.2 where letters are visible, about -0.02 +- 0.02 on images without writing. Mirror-invariant.
- **Depth order**: the stack can be fed to the ink model front-to-back or back-to-front. Only one order shows ink; the other is our
  main no-signal control ("null").
- **Plane**: 9.6 um along the surface normal.
- **Surface prediction**: a 3D map published by the Vesuvius team for almost every scan, in which a pretrained model marks sheet
  surfaces. No labels from the scroll in question are needed.

## What is established (numbers are AUC of an ink map against labels unless stated)

1. **The letter prior does not improve a good ink model on a correct surface** (sections 34-35). Label-free adaptation of argus with
   the letter model: no gain, and a no-signal run gains as much. As a post-processor: about +0.01.
2. **The letter score is a valid test of geometry** (section 36). Sliding the published surface of PHerc. 1447 through depth: AUC
   0.857 at the true surface, chance beyond +-115 um; letter score +0.066 at the surface in the right order against -0.019 +- 0.013
   over 74 null conditions (6.7 SD). Ink amount fails this test: argus paints 35% ink in the wrong order and 18% in the right one.
3. **Gradients of the letter score on geometry fail at fine scale** (section 37 b). A height field picks, per pixel, which depth's
   argus map is used. With about 4000 free heights the letter score rises as much on the null volume (+0.122) as on the real one
   (+0.087) and the surface does not move to the truth. With 4-30 heights it is valid, but maximising ink does as well or better.
4. **Depth from the team's surface prediction is good enough** (section 37 a): 0.862 against 0.860 on the hand-checked surface.
5. **Our own patch tracker is not good enough** (sections 37 c, 39). 1 cm patches grown on the prediction: 9 of 14 stay on their
   sheet on PHerc. 1447 (sheets 12-25 voxels apart), 0 of 88 on PHerc0841 (sheets 14 voxels apart, gaps in the prediction).
6. **A blind search with 30-60 random patches finds nothing, even where writing exists** (section 38). On published surfaces only
   1-12% of random 1 cm frames reach a letter score of 0.15, so small random samples have no power.
7. **A 2.4 um scan reduced to 9.6 um is a valid argus input** (section 40 a): PHerc0841 0.918, and 0.941 after shifting the published
   surface 29 um, against 0.918 on the native 9.4 um scan.
8. **PHerc. 1451: argus shows no letters** on the three community auto-grown surfaces we scanned (section 40 b; 59 cm2 in all), at any
   depth scanned (+-300 um on the largest, +-120 um on the others), in either order: mean letter score between -0.055 and +0.015
   everywhere, at most 3% of frames at 0.15. On the largest, argus marks 27-53% of the surface as ink at every depth, i.e. it responds
   to papyrus; on the other two 10-19%.

## Where we are stuck

- Where argus sees ink (PHerc0841, PHerc. 1447, the scrolls it was trained on), surfaces and ink already work without us; we add a
  geometry check and small depth gains.
- Where argus sees nothing (PHerc. 1451, and presumably most unread scrolls), we have no ink signal. The letter score can referee a
  candidate (model, surface, depth), but optimising against it with many free parameters invents letters, and with few free
  parameters it has not beaten plain ink amount.
- So the open problem is ink detection on a new scroll without labels, and our validated tool is a low-dimensional referee.

## Not yet tried (candidates, in rough order of cost)

1. **Referee a small discrete search on PHerc. 1451**: other public ink models (tequila and ink9um are on disk; reader-v3, hecate at
   9.6 um and the 2 um models for the full-resolution scan would need downloading), a few input normalisations and depth offsets, each judged by the letter
   score against the wrong-order null. This is the project's original purpose (rating models on an unread scroll) and has not been
   run on a scroll where argus fails.
2. **Check argus's input statistics on PHerc. 1451** (27-53% "ink" suggests the input is out of its range; a normalisation fix
   would be a few-parameter adaptation, the regime where the letter test is valid).
3. **Adaptation with very few parameters** (input gain / offset, a handful of normalisation scales), refereed by the letter test.
4. **Self-training gated by the letter test**: pseudo-labels only from frames that pass strictly, on scrolls with partial signal.
5. **Detecting drift between layers** in auto-grown surfaces from the depth scan (each sheet is its own ridge of ink response).
   Untested, and only possible where an ink model responds.
6. **Several frame sizes** for the letter score: PHerc. 1447's labelled letters are 4.4 mm tall and pass far more often at 1.5 cm
   frames (68%) than at 1 cm (40%).

## Weaknesses in our evidence

- **Labels are not physical ground truth** (dataset cards and catalogue metadata). PHerc. 1447: strokes painted as fine-tuning
  targets by the author of another ink model, with a certainty mask (2.9 cm2 around nine large letters); probably traced over model
  predictions, not stated. PHerc0841: team labels transferred from another render; method not recorded. Relative results (depth peak,
  wrong order at chance) do not depend on this; absolute AUCs do.
- One or two scrolls per claim; the PHerc. 1451 result rests on three surfaces.
- Our no-signal controls are imperfect: the tilted-surface control of section 38 scores slightly above real patches.
- argus is specified for 8.6-9.5 um scans; on PHerc. 1451 it was run on a reduced fine scan (validated on PHerc0841 only).

## Practical state

- **Compute**: one DGX Spark (argus about 82 tiles/s at 256 px; scan chunks stream from the public bucket at about 100 MB/s, so no
  whole-scan download is needed). AWS project exists (us-east-2, $300 spend limit) but its GPU quota is zero; a request for 32 vCPUs
  was denied and a smaller one has to go through the support case. Nothing has been created on AWS.
- **Data on disk** (not in git): `data/pherc1447_*`, `data/pherc0841_*`, `data/pherc1451_*`, `data/scout/`; catalogue snapshot
  `data/oda_metadata_20261119/metadata.json`. Labels are for evaluation only.
- **Code** (`code/depthscan/`, run with `.venv/bin/python -I`):

| File | What it does |
|---|---|
| `ds_vol.py` | Streaming reader: fetches only the scan chunks a computation touches, caches them, samples on the GPU |
| `ds_slab.py`, `ds_argus.py`, `ds_analyze.py` | Depth scan around the published PHerc. 1447 surface (section 36) |
| `ds_surf.py` | argus on the team's surface prediction (section 37 a) |
| `ds_grad.py` | Letter-score gradients through the depth volume (section 37 b) |
| `ds_patch.py`, `ds_patch_fig.py` | 1 cm patches grown on the prediction; step-by-step picture (section 37 c) |
| `ds_framesize.py` | Letter score against frame size (section 37 d) |
| `ds_scout.py`, `ds_scout_gallery.py` | Blind trial on random patches (section 38) |
| `ds_calib.py`, `ds_pred_offset.py` | Calibration on PHerc0841 (section 39) |
| `ds_fine_vs_native.py` | Reduced fine scan against native scan (section 40 a) |
| `ds_scan_any.py` | Depth scan around any `tifxyz` surface of the PHerc. 1451 release (section 40 b) |

- **Result tables**: `outputs/depthscan/*.md` and `*.json`. Pictures (not in git): `outputs/depthscan/*.png`, `outputs/viz/depthscan/`.
