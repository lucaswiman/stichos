"""Scroll 1 training tiles for the weak ink model, labelled by the standard model's map (dense): for each listed region, the 36 tiles of
512 px (9.6 um, the same 16 planes as the adaptation experiments); label 2 = ink (standard map > 0.5), 1 = background (< 0.2), 0 = ignore
(in between, or empty CT). usage: s1_tiles.py OUTNAME r3 r4 ...  -> outputs/scoring_eval/L3/cache/OUTNAME_ct.npy, OUTNAME_lab.npy"""
import sys, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); import dense_lib as DL
C = "/home/lucaswiman/personal/scrollprize/outputs/scoring_eval/L3/cache"; name = sys.argv[1]; cts, labs = [], []
for reg in sys.argv[2:]:
    ct = np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r"); c = DL.canon(reg)
    for y in range(0, 3072, 512):
        for x in range(0, 3072, 512):
            t = np.asarray(ct[y:y + 512, x:x + 512]); ne = t.max(-1) > 0
            if ne.mean() < 0.5: continue
            w = c[y:y + 512, x:x + 512]; cts.append(t); labs.append(np.where(ne, np.where(w > 0.5, 2, np.where(w < 0.2, 1, 0)), 0).astype(np.uint8))
np.save(f"{C}/{name}_ct.npy", np.stack(cts)); np.save(f"{C}/{name}_lab.npy", np.stack(labs)); L = np.stack(labs); print(name, "tiles", len(L), "labelled share %.3f, ink share of labelled %.3f" % ((L > 0).mean(), (L == 2).sum() / (L > 0).sum()))
