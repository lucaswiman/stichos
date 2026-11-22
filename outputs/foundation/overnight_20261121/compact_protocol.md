# Compact ViT RTX overnight worker

The primary contrast is donor-only boundary-weighted BCE versus ordinary BCE, using the same six-block outpainting encoder pretrained with geometry-separated unlabelled CT from both target objects. Jobs 0–5 cover both objectives in three matched seeds. Jobs 6–11 repeat the comparison with reference CT slots in place of the two target slots. Each pair shares the crop sequence, initialization, training length, and donor-only checkpoint selection.

## Objective and scoring

Labels encode unknown pixels, marked background, and marked ink. Every training loss ignores unknown pixels. The primary weighting multiplies BCE by four at a marked pixel if its 3×3 window contains both ink and background. Secondary radius-three trials use a 7×7 window and a weight of two. A separate objective adds a pair ranking loss at horizontal and vertical neighboring marked ink/background pixels. The baseline for each experiment is identified by `reference_job` in results and in `--list`. Identical baselines are run once.

The main experiments fit the 496 adaptation crops on PHerc. 0009B and PHerc. 0814, sampling both donors equally. Single-donor runs use one donor and select checkpoints on that donor's disjoint held-out regions. Two-donor runs select by mean AP across the two objects on the 121 held-out donor crops. The selection looks at fixed 2,400-update checkpoints and keeps the first maximizing checkpoint. Lower-label variants sample 20% or 50% of crops per donor without consulting class marks during subset selection.

The primary localization metric is the fraction of adjacent, oppositely marked four-neighbor pairs inside the 64×64 evaluation core whose ink member scores higher, with half credit for ties. Each pair uses the same physical locations for both models. The result also includes core AP/AUROC, AP within the radius-one marked contrast band, and aligned AP minus the mean of four 16 px prediction shifts on the same marks. Report values by object. The two target label arrays are first used after the donor-selected checkpoint and target logits have been written. Target metrics do not select checkpoints, job order or conditions.

## Conditions and completion

Readers use the ordered signed-depth tokens. Variants include a point readout, a 3×3 neighboring-token readout, a native CT residual on the 16 ordered planes, and a residual combining native and 4× pooled CT. Additional comparisons fit a frozen encoder, unfreeze the last two or four blocks, train from scratch, use physically signed depth jitter, or train with one donor and reduced label budgets.

Early jobs interleave the two exposure arms, local CT, longer expanded pretraining, multiresolution, and fresh initialization. Long outpainting starts use the six registered base objects and the corresponding pair of reference or target slots from the existing seen-scroll audit. Expanded variants draw four registered and four native slabs per update, uniformly by source group within each arm. The 32 cached native groups exclude PHerc. 0841, PHerc. 1447 and PHerc. 1451. Existing archived native validation entries remain excluded from training. Pretraining validation measures reconstruction against aligned context, wrong same-object context and a zero prediction on the separate registered validation arrays. Long branches include 160,000-update warm continuations and 40,000- or 160,000-update fresh encoders. Fresh runs use seeds 3–5. Identical outpainting starts are computed once and stored atomically for reuse.

The finite queue has **308 distinct jobs, numbered 0–307**. It includes 14,352,000 supervised updates across all jobs and 2,640,000 distinct SSL updates across 21 starts. The RTX pilot ran 2,400 boundary-weighted updates in 10.26 seconds. At 3 ms per update for both stages the available compute is about 14.2 hours. The default queue supervisor owns the actual cutoff and starts jobs individually. Persistent storage for the full backlog is estimated below 11 GB. Do not use `--pilot-steps` in the production output tree.

## Run on mcr

```sh
cd ~/personal/scrollprize-transformer
.venv/bin/python -I code/foundation/overnight_compact.py --list
.venv/bin/python -I code/foundation/overnight_compact.py --job 0 \
  --out "$HOME/personal/scrollprize-transformer/outputs/foundation/overnight_20261121/mcr"
```

Inputs live in `/tmp/scrollprize-data`. They include the CT and label arrays, `manifest.json`, the four `seen_scroll_data` source slots and split file, registered validation CT and coordinates, six warm starts under `overnight_compact/checkpoints`, and 32 cached groups under `overnight_compact/outpaint_slabs`. The worker uses the existing `train_cubes.py`, `train_transformer.py`, `transformer_model.py` and `transformer_transfer.py` from the same project checkout.

The worker writes `<out>/jobs/NNNN/result.json` atomically after final donor and target evaluation. The per-job folder contains `progress.json`, the frozen checkpoint and the sealed target logits. Resume checkpoints record the exact update, optimizer state and training data fingerprints. Use the same command to resume an interrupted job. The result records data digests, target score and model digests, the chosen donor checkpoint, and winding-specific diagnostics. A changed worker or training input fails the resume fingerprint check.

[Worker verification](compact_verification.md)
