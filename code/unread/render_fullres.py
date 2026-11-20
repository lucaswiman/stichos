"""Render the 62 full-resolution layers (2.4 um, official layers 23..84, i.e. level-0 offsets -31..30 with sign -1) of one segment's valid
bounding box from its tifxyz mesh and the scan's LEVEL-0 zarr, for the full-resolution ink model (code/infer_crop.py, ink_canonical_2um).
render_tifxyz.py reproduces the official Scroll 1 layers at correlation 0.99-1.00 with these settings.
usage: render_fullres.py SEGDIR VOLUME_LEVEL0_URL CHUNK_CACHE_DIR [MAX_ROWS_MM MAX_COLS_MM]  -> SEGDIR/layers62.npy [62, H, W], layers62.json"""
import sys, os, json, time, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/unread"); import render_tifxyz as RT
D, vol_url, cache = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3]; t0 = time.time()
P, valid, sc, meta = RT.load_tifxyz(f"{D}/tifxyz"); ys, xs = np.nonzero(valid); r0, r1, c0, c1 = int(ys.min() / sc), int((ys.max() + 1) / sc), int(xs.min() / sc), int((xs.max() + 1) / sc)
if len(sys.argv) > 5:   # centred sub-window of at most the given size
    mr, mc = int(float(sys.argv[4]) / 0.0024), int(float(sys.argv[5]) / 0.0024); cr, cc = (r0 + r1) // 2, (c0 + c1) // 2; r0, r1, c0, c1 = max(r0, cr - mr // 2), min(r1, cr + mr // 2), max(c0, cc - mc // 2), min(c1, cc + mc // 2)
H, W = (r1 - r0) // 256 * 256, (c1 - c0) // 256 * 256; print("canvas window rows", r0, r0 + H, "cols", c0, c0 + W, f"= {H * 0.0024:.1f} x {W * 0.0024:.1f} mm; output {62 * H * W / 2**30:.1f} GiB", flush=True)
vol = RT.ChunkVol(cache, url=vol_url, threads=160)
out = RT.render(vol, P, valid, sc, r0, c0, H, W, 1, list(range(-31, 31)), level=0, sign=-1.0, tile=512, log=lambda s: print(s, f"{time.time() - t0:.0f}s", flush=True))
np.save(f"{D}/layers62.npy", out); json.dump(dict(r0=r0, c0=c0, H=H, W=W, volume=vol_url, offsets=[-31, 30], sign=-1), open(f"{D}/layers62.json", "w"))
print("done", out.shape, "non-empty share %.3f" % float((out[31] > 0).mean()), f"{time.time() - t0:.0f}s", flush=True)
