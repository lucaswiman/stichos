# Joint unrolling + ink detection: Stage 1 report
Full tables, procedures and deviations: outputs/joint_unroll/S1/results.md (S1.1-S1.6). Code: code/joint_unroll/. S1.6 outputs/figures: outputs/joint_unroll/S1_6/ (sheet_*.png, s16_table.md, res_*.json).

| Experiment | Verdict |
|---|---|
| S1.1 seam visibility | NO-GO: best scorer D2 71% (needs 75%), B2 49%, T10 58%, B1 67%; D_anti control gives similar numbers. Seam detector (follow-up) not run |
| S1.2 depth response | Responsive on R0 (AP -0.04..-0.06 at +-12/24, 0 best); attention does NOT track depth (median slope -0.27, 0% of cells <= -0.7) |
| S1.3 two-sheet slab | Not sharp by the criteria (global width 17.4 layers, per-cell 50% <=16, t* reproducibility 0.03 on 6 cells); not broad either |
| S1.4 selection floor | D2 +1.88 logits (0.47 SD) real, null +1.70: manufactured; truth axes did not rise |
| S1.5 gradient sanity | FAIL: sign 45%, corr 0.18 vs +-4 layer difference (0.55 vs +-1) |
| S1.6 gradient geometry with letter/D2 loss | NEGATIVE: real gain <= null gain for both losses; injected offset not recovered (corr 0.21 / 0.32 vs 0.58 for the prior alone) |

Decision table: S1.5 fails -> no backprop through the ink model, use cost volumes or the 3D ink field only. S1.3 is not sharp -> Stage 2a is not triggered (data downloaded and left in place). S1.1 fails for D2/B2/T10 and the seam-detector follow-up was not run, so the 'stop the joint line' row is not formally met (needs S1.3 broad and a failed seam detector); S1.4 floor is 0.47 SD, just under the 0.5 SD trigger, but the null gets 90% of it.
Stage 2 data: data/s2_mesh (53 MB, tifxyz x/y/z/meta), data/s2_ink3d (445 MB, level-2 chunks within 3 mm of the 4096 px patch), data/s2_ct (21 GB, 10492 raw 128^3 chunks within ~1.3 mm of the patch), data/s2_misc/umbilicus.json. The recto-surface zarr was not fetched.
