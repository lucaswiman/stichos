"""Where do the neighbouring wraps lie relative to w058? For every 8th mesh point of w058: nearest point of w060 / w062 (KD-tree), its
signed distance along the w058 normal and its sideways miss. Also the radial direction: sign of normal . (point - scroll axis).
usage: ds_geom.py -> prints, writes outputs/depthscan/geom.json"""
import sys, os, json, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/depthscan"); import ds_lib as L
os.makedirs(f"{L.R}/outputs/depthscan", exist_ok=True)
P, V, sc = L.mesh("w058"); N = L.normals(P, V); print("w058 mesh", P.shape, "valid %.3f" % V.mean(), "scale", sc, "| grid spacing (native voxels): rows %.2f cols %.2f" % (np.median(np.linalg.norm(np.diff(P, axis=0)[V[1:] & V[:-1]], axis=-1)), np.median(np.linalg.norm(np.diff(P, axis=1)[V[:, 1:] & V[:, :-1]], axis=-1))))
sub = np.zeros_like(V); sub[::8, ::8] = True; m = V & sub; p = P[m].astype(np.float64); n = N[m].astype(np.float64)
ax = np.array([np.median(P[V][:, 0]), np.median(P[V][:, 1])])   # crude axis: not used for decisions, the volume centre is better
ctr = np.array([8343 / 2, 8343 / 2]); rad = p[:, :2] - ctr; rad /= np.linalg.norm(rad, axis=1, keepdims=True); print("normal . outward radial (volume centre): median %.3f, share > 0: %.3f | radius median %.0f voxels" % (np.median((n[:, :2] * rad).sum(1)), ((n[:, :2] * rad).sum(1) > 0).mean(), np.median(np.linalg.norm(p[:, :2] - ctr, axis=1))))
out = {}
for w in ("w060", "w062"):
    Q, VQ, _ = L.mesh(w); q = Q[VQ].astype(np.float64); d, i = cKDTree(q).query(p, workers=16); dv = q[i] - p; along = (dv * n).sum(1); side = np.linalg.norm(dv - along[:, None] * n, axis=1); ok = side < 12
    pct = np.percentile(along[ok], [1, 10, 50, 90, 99]); out[w] = dict(share_matched=float(ok.mean()), along_native_voxels=[float(v) for v in pct])
    print(f"{w}: nearest point within 12 voxels sideways for {ok.mean():.3f} of w058 points; signed distance along the w058 normal (native voxels, 8.64 um): 1/10/50/90/99 pct = " + " / ".join(f"{v:+.0f}" for v in pct), "| in um: median %+.0f" % (pct[2] * 8.64))
json.dump(out, open(f"{L.R}/outputs/depthscan/geom.json", "w"), indent=1)
