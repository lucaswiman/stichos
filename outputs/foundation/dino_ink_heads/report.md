# Can a DINOvol attention head locate ink on Paris 4?

The best donor head reached AP 0.228 on the nominal Paris 4 surface, compared with 0.259 after shifting along the sheet. Its nominal AUROC was 0.493. Removing it changed AP of the frozen final-embedding ink readout by +0.0004 (intact minus ablated). The pooled localization and knockout comparisons both include zero in their spatial intervals.

The donor-only screen selected block 23, head 9 (one-based) from all 384 head outputs. Each head supplies a 54-dimensional weighted value vector before the block output projection. Each vector got its own donor-fitted linear ink direction. No Paris 4 labels entered that choice. The fitting split supplied 1,959 marked donor sites and selection supplied 821. The untouched target comparison used 9,760 marked sites in 71 patches and 71 spatial blocks, with ink prevalence 0.209. All depths and controls use the same sites.

PHerc0814, PHerc0841 and PHerc1667 supplied donor labels. At the nominal surface, the selected head's donor selection AP exceeded its within-object prevalence by +0.289 on average, versus +0.039 and -0.037 for the RMS-matched and random heads. Target acquisition was 2.4 µm; each 120³ window was queried at measured mesh coordinates with trilinear interpolation. All labels are released evaluation marks. The head vectors were stored as float16, with float32 readout calculations. Lateral controls moved 64 UV pixels in each direction.

| Readout | AP at −57.6 µm | AP at nominal surface | AP at +57.6 µm | Nominal AUROC | Lateral-shift AP | Aligned − shifted AP [95% spatial interval] |
|---|---:|---:|---:|---:|---:|---:|
| selected_head | 0.197 | 0.228 | 0.257 | 0.493 | 0.259 | -0.031 [-0.150, +0.106] |
| rms_matched_head | 0.216 | 0.240 | 0.185 | 0.542 | 0.205 | +0.035 [-0.056, +0.159] |
| random_head | 0.158 | 0.166 | 0.148 | 0.416 | 0.185 | -0.019 [-0.069, +0.023] |
| intact_readout | 0.180 | 0.229 | 0.203 | 0.550 | 0.207 | +0.022 [-0.053, +0.111] |
| raw_CT | 0.224 | 0.228 | 0.209 | 0.522 | 0.211 | +0.017 [-0.095, +0.113] |

### Mesh and within-patch checks

These secondary diagnostics were specified after donor selection and before target-class evaluation. The within-patch comparison gives each mixed-label 12 × 12 window equal weight and compares the ranking of ink against marked background within that same window. A positive difference favors exact registration.

| Head | Paris 4 mesh | Nominal AP | Shifted AP | Δ AP [95% interval] | Mixed patches | Within-patch AUROC, aligned / shifted | Within-patch Δ AUROC [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|
| selected_head | Paris4_w00 | 0.359 | 0.240 | +0.119 [-0.006, +0.275] | 4 | 0.636 / 0.520 | +0.116 [-0.237, +0.456] |
| selected_head | Paris4_w01 | 0.116 | 0.367 | -0.251 [-0.410, -0.051] | 3 | 0.159 / 0.327 | -0.168 [-0.242, -0.117] |
| rms_matched_head | Paris4_w00 | 0.278 | 0.247 | +0.031 [-0.105, +0.213] | 4 | 0.376 / 0.359 | +0.017 [-0.194, +0.499] |
| rms_matched_head | Paris4_w01 | 0.206 | 0.165 | +0.040 [-0.090, +0.188] | 3 | 0.283 / 0.215 | +0.067 [-0.235, +0.469] |
| random_head | Paris4_w00 | 0.200 | 0.191 | +0.008 [-0.048, +0.093] | 4 | 0.256 / 0.297 | -0.041 [-0.280, +0.161] |
| random_head | Paris4_w01 | 0.129 | 0.185 | -0.056 [-0.198, +0.012] | 3 | 0.215 / 0.287 | -0.072 [-0.211, +0.045] |

The following interventions zero the weighted value vector of one head at every patch, register and class token before its output projection, then rerun all later transformer blocks and the same donor-trained final-embedding ink direction. The classifier weights stay fixed. Positive AP drop means removal degraded this particular readout.

| Ablated block, head (one-based) | Role | Nominal AP after removal | Intact − ablated AP [95% spatial interval] | Mean absolute score change / intact score SD |
|---|---|---:|---:|---:|
| 23, 9 | selected | 0.228 | +0.0004 [-0.0003, +0.0015] | 0.008 |
| 23, 7 | rms_matched | 0.228 | +0.0003 [-0.0005, +0.0014] | 0.011 |
| 23, 6 | random | 0.229 | -0.0001 [-0.0004, +0.0002] | 0.005 |

The paired extra AP drop for removing the selected head versus the RMS-matched head was +0.000 [-0.001, +0.001], and versus the seeded random same-layer head was +0.001 [-0.000, +0.002]. The target head-only AP differences versus those same controls were -0.012 [-0.131, +0.143] and +0.062 [-0.013, +0.242].

This intervention identifies sensitivity of an explicit diagnostic readout on an exposed-to-pretraining object. The checkpoint has no native ink-output head. A successful probe can decode fibre geometry or acquisition features that covary with labels. Spatial shifts, signed depths and comparison heads limit which localization claims follow. Intervals resample target spatial blocks 500 times. The first intact CT batch was also run without hooks and required bit-identical final patch features. [Locked protocol](protocol.md) · [Donor selection](selection.json) · [Per-depth results and paired contrasts](results.json) · [Interventions on the native logistic reader](transfer_report.md) · [Released DINOvol model](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500)
