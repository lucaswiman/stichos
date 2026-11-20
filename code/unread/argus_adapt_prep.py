"""Training sections for adapting argus-v3 on PHerc. 1447 (2026-11-20). Two 3 x 3 cm sections (3072 px at 9.6 um) from each of wraps w058
and w060, chosen by the largest non-empty share (stride 256, non-overlapping), written as outputs/scorer_loss/pilot_x1..x4/s1_ds4_16pl.npy
(the layout pool_trace.py reads) and the same with the depth order reversed as pilot_x1r..x4r (null control: no ink signal in that order).
Wrap w062 is never used for training (held out for judging).
usage: argus_adapt_prep.py"""
import os, numpy as np
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"; k = 0
for w in ("w058", "w060"):
    ct = np.load(f"{R}/data/pherc1447_{w}/ct96.npy", mmap_mode="r"); ne = np.asarray(ct[::16, ::16, 7]) > 0; H, W = ct.shape[:2]
    cand = [(float(ne[y // 16:(y + 3072) // 16, x // 16:(x + 3072) // 16].mean()), y, x) for y in range(0, H - 3071, 256) for x in range(0, W - 3071, 256)]
    pick = list(max(((a, b) for a in cand for b in cand if b[2] >= a[2] + 3072 or b[1] >= a[1] + 3072), key=lambda ab: ab[0][0] + ab[1][0]))   # best non-overlapping pair
    for s, y, x in pick:
        k += 1; sec = np.ascontiguousarray(ct[y:y + 3072, x:x + 3072])
        for suf, arr in (("", sec), ("r", np.ascontiguousarray(sec[:, :, ::-1]))):
            d = f"{S}/pilot_x{k}{suf}"; os.makedirs(d, exist_ok=True); np.save(f"{d}/s1_ds4_16pl.npy", arr)
            open(f"{d}/SOURCE.txt", "w").write(f"PHerc1447 wrap {w} (data/pherc1447_{w}/ct96.npy), rows {y}:{y + 3072}, cols {x}:{x + 3072}, non-empty share {s:.3f}" + (" ; DEPTH ORDER REVERSED (null control)" if suf else "") + ". Training section for adapting argus-v3; no labels.\n")
        print(f"x{k}: {w} rows {y}:{y + 3072} cols {x}:{x + 3072} non-empty {s:.3f}", flush=True)
