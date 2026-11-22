# Overnight ink experiments · November 21, 2026

Each host has its own 29,700-second budget (8 h 15 min). The supervisor credits elapsed time in successful experiment processes, including their data preparation, training and evaluation. It finishes the current job before stopping. Failed attempts and time between jobs earn zero credit. The two queues have independent data, models and schedules.

| Host | Service and start (Pacific) | Backlog | First experiments |
|---|---|---:|---|
| DGX Spark · GB10 | `scrollprize-night-dgx-20261121` · 01:25 | 320 | Frozen DINOvol reader, last-block adaptation with ordinary pixel loss, then matched last-block adaptation with a local ink/background ranking loss |
| mcr.local · RTX 4060 Ti | `scrollprize-night-mcr-20261121` · 01:28 | 308 | Six-block outpainting model pretrained on the two target scrolls. Paired ordinary and boundary-weighted losses for three seeds, followed by the matched target-exclusion control |

### DGX

Training uses native ~2.4 µm CT from PHerc0814, PHerc0841 and PHerc1667. The donor split reserves 23 regions for validation and leaves 55 for training. The queue tests the released DINOvol PS8 as a fully frozen encoder or with its last 1, 2, 4 or 8 blocks trainable. The boundary condition compares marked ink and background one or two positions apart on the same surface. Each pair of experiments shares a training sequence, initialization and budget. Preset later jobs vary seed, rotation and training duration.

Paris 4 was present in self-supervised pretraining. Ink marks from its 71 evaluation regions are opened by the worker after it saves the model and the registered target predictions. The report includes separate winding results, lateral displacement controls and local comparisons in mixed-label windows. The shared 23.6 GiB prefix cache avoids recomputing frozen layers. A measured last-block training pilot took about 0.18 s per update, or roughly ten minutes for a 3,200-update run before evaluation. Wider trainable suffixes cost more. [Worker protocol](../../../code/foundation/overnight_native.md)

### RTX

The compact-model queue tests transfer to PHerc0841 and PHerc1447. Ink supervision comes from PHerc0814 and PHerc0009B. It compares the ordinary pixel loss against boundary weighting and local ranking, checks the effect of including the target scrolls’ unlabeled CT in pretraining, and varies the spatial readout and number of unfrozen blocks. Earlier families include a direct CT feature path, a multiresolution readout and extended outpainting on registered data plus slabs from 32 additional scan groups. Later families test smaller donor budgets and source-specific transfer. Selection of training checkpoints uses donor validation.

The 308 distinct jobs span 14.352 million donor updates and 2.64 million pretraining updates, with shared starting checkpoints for paired comparisons. At 3 ms per update the entire backlog would take over 14 hours. The measured early adaptation pilot took about 4.3 ms per update. Only the portion reached by the time budget will run tonight. Large recopiable inputs are in `/tmp/scrollprize-data/` on mcr. Weights, predictions, receipts and logs are under `~/personal/scrollprize-transformer/outputs/foundation/overnight_20261121/mcr/`. [Worker protocol](compact_protocol.md) · [Pilot verification](compact_verification.md)

### Monitoring and recovery

Both queues run in detached systemd user services with an idle inhibitor, automatic restart on failure, rolling training checkpoints, and durable per-job results. The supervisor retries a failed job once, records repeated failures, and advances to the next independent condition. Completed results have checksummed receipts. The DGX collector `scrollprize-night-collect-20261121` mirrors small RTX records and refreshes the review every two minutes as new jobs complete. Each host can continue training through a network interruption.

[Live status](status.md) · [Completed results](review.md) · [Reference readers](reference.md)

The services are transient. A machine reboot requires relaunching the supervisor with its original output path. It verifies completed results and resumes the remaining time budget. The following commands show the running units.

```sh
systemctl --user status scrollprize-night-dgx-20261121 scrollprize-night-collect-20261121
ssh mcr.local systemctl --user status scrollprize-night-mcr-20261121
```
