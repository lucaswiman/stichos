# idea2 letter detector (interim; det2 retrain still running when written)
det1: ResNet-18 (C_realbg init) + stride-8 FPN-ish head, 3000 steps (not 6000: ~1 s/step on shared GPU), batch 48, 2910 s, final loss EMA 2.14 (still falling).
## Validation (held-out manuscripts, conf>=0.3, 16 px) -- G0 FAILED (recall 0.19 at L=0.4)
| L | precision | recall | class-agnostic recall | #true | #det |
|---|---|---|---|---|---|
| 0 | 0.516 | 0.236 | 0.302 | 885 | 405 |
| 0.4 | 0.508 | 0.190 | 0.239 | 867 | 325 |
| 0.8 | 0.465 | 0.091 | 0.127 | 866 | 170 |
| 1.2 | 0.469 | 0.053 | 0.065 | 876 | 98 |
| 1.6 | 0.374 | 0.038 | 0.063 | 888 | 91 |

## Variants (det1): window AUROC (mean-of-S baseline 0.897)
V1 0.828, V2 0.829, V3 0.853, V4 0.754, V5 0.827.
Bench rows are in bench_results.json as idea2_V1..V5 (R192: s1 0.927/0.869, E4 0.888 4/5, E5 16, o3 0.779/0.626 1/5, L3 0.909/0.828, half-scale 47).
No variant beats R192 or the trivial baseline on any column except E5 (V4 30, V3/V1 24) which is a different, lower-is-not-better-defined column.
Overlay: real_overlay.png - detector fires on 0-3 isolated points per frame, mostly misses obvious letter-like shapes; not usable.
