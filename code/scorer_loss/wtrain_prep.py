"""Fibre-filtered copy of the weak model's training tiles (user idea: remove fibre structure from the CT before the ink model sees it).
Each 512 px tile, each of its 16 depth planes: the two fibre-axis ridges (+-5 degrees, periods under 170 um) are pulled down to the
off-axis level ('ridge' filter of ct_prefilter.py); the fibre-axis angle is estimated per tile from its middle plane over the full 0-90 degree range.
-> outputs/scoring_eval/L3/cache/ct_ridge.npy (same shape as ct.npy), tilts in ct_ridge_tilt.npy"""
import sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/weave")
import weave_index as WI, notch as NT
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import ct_prefilter_lib as PF
C = "/home/lucaswiman/personal/scrollprize/outputs/scoring_eval/L3/cache"; PITCH = 9.36
def ridge_tile(t):
    """t: uint8 [H,W,16] -> (filtered uint8, tilt)"""
    mid = t[..., 8].astype(np.float32); tilt = PF.fibre_tilt(mid, PITCH)[0] if mid.std() > 1 else 0.0; out = np.empty_like(t)   # full-range axis search (v2; v1 searched only +-8 degrees)
    for j in range(t.shape[-1]):
        x = t[..., j].astype(np.float32)
        if x.std() < 1: out[..., j] = t[..., j]; continue
        g = NT.ring_gain(x, PITCH, T=512, tilt=tilt)[0]; out[..., j] = np.clip(np.round(NT.apply_notch(x, PITCH, g, tilt=tilt, T=512)[0]), 0, 255).astype(np.uint8)
    return out, tilt
def job(i):
    ct = np.load(f"{C}/ct.npy", mmap_mode="r"); return ridge_tile(np.asarray(ct[i]))
if __name__ == "__main__":
    ct = np.load(f"{C}/ct.npy", mmap_mode="r"); N = len(ct); out = np.lib.format.open_memmap(f"{C}/ct_ridge.npy", "w+", np.uint8, ct.shape); tilts = np.zeros(N, np.float32)
    with Pool(16) as p:
        for i, (o, t) in enumerate(p.imap(job, range(N), chunksize=4)):
            out[i] = o; tilts[i] = t
            if i % 200 == 0: print(i, N, flush=True)
    out.flush(); np.save(f"{C}/ct_ridge_tilt.npy", tilts); a = np.asarray(ct[:50]).astype(np.float32); b = np.asarray(out[:50]).astype(np.float32)
    print("done; tilt percentiles", np.percentile(tilts, [5, 25, 50, 75, 95]), "variance removed on first 50 tiles: %.2f%%" % (100 * ((a - b) ** 2).mean() / a.var()))
