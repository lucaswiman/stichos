"""Render a whole segment to the ink models' input from its tifxyz mesh and the scan's level-2 zarr (render_tifxyz.py; validated on Scroll 1:
level-2 render vs the Scroll 1 model input, per-plane correlation 0.983-0.991; official layer order = sign -1).
Output in DIR: ct96.npy [H, W, 16] uint8 (9.6 um in-plane for a 2.4 um scan: step 4 canvas px; 16 planes at level-0 offsets 4j - 30.5, as the
Scroll 1 preparation; clipped at 200), valid96.npy, overview.png, render.json.
usage: render_segment.py DIR MESH_URL_PREFIX VOLUME_LEVEL2_URL CHUNK_CACHE_DIR"""
import sys, os, json, time, numpy as np, requests, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/unread"); import render_tifxyz as RT
D, mesh_url, vol_url, cache = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/"), sys.argv[4]; os.makedirs(f"{D}/tifxyz", exist_ok=True); t0 = time.time()
for f in ("meta.json", "x.tif", "y.tif", "z.tif"):
    if not os.path.exists(f"{D}/tifxyz/{f}"):
        r = requests.get(f"{mesh_url}/{f}", timeout=900); r.raise_for_status(); open(f"{D}/tifxyz/{f}", "wb").write(r.content)
P, valid, sc, meta = RT.load_tifxyz(f"{D}/tifxyz"); gh, gw = P.shape[:2]; H, W = int(gh / sc) // 4, int(gw / sc) // 4
print("grid", P.shape, "scale", sc, "valid share %.3f" % valid.mean(), "-> output", (H, W), "px at 9.6 um =", f"{H * 0.0096:.1f} x {W * 0.0096:.1f} mm", flush=True)
vol = RT.ChunkVol(cache, url=vol_url, threads=128); offs = [4 * j - 30.5 for j in range(16)]
out = RT.render(vol, P, valid, sc, 0, 0, H, W, 4, offs, level=2, sign=-1.0, tile=256, log=lambda s: print(s, f"{time.time() - t0:.0f}s", flush=True))
ct = np.minimum(out, 200).transpose(1, 2, 0).copy(); v = ct[:, :, 7] > 0
np.save(f"{D}/ct96.npy", ct); np.save(f"{D}/valid96.npy", v); json.dump(dict(mesh=mesh_url, volume=vol_url, offsets_level0_voxels=offs, sign=-1, step=4, shape=list(ct.shape), secs=time.time() - t0), open(f"{D}/render.json", "w"), indent=1)
plt.figure(figsize=(14, 14 * H / W)); plt.imshow(cv2.resize(ct[:, :, 8], (W // 4, H // 4), interpolation=cv2.INTER_AREA), cmap="gray")
for y in range(0, H, 1024): plt.axhline(y / 4, color="r", lw=0.4)
for x in range(0, W, 1024): plt.axvline(x / 4, color="r", lw=0.4)
plt.title(f"{D}: plane 8 at 9.6 um (red grid = 1 cm), non-empty share {v.mean():.2f}"); plt.tight_layout(); plt.savefig(f"{D}/overview.png", dpi=80)
print("done", ct.shape, "non-empty share %.3f" % v.mean(), f"{time.time() - t0:.0f}s", flush=True)
