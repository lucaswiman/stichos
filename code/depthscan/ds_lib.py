"""Shared helpers for the depth scan on PHerc. 1447 (2026-11-20): published surface meshes (tifxyz, 1/4 density, XYZ in native 8.64 um
voxels of volume 20250521151220), surface normals, and the mapping from our 9.6 um map grid (prep_unread.py convention) to mesh points."""
import json, numpy as np, tifffile, cv2
R = "/home/lucaswiman/personal/scrollprize"; MESH = f"{R}/data/pherc1447_mesh"; PITCH = 8.64; S96 = PITCH / 9.6   # 9.6 um grid px per native px
def mesh(w):
    """-> P [h, w, 3] float32 (x, y, z in native voxels), valid [h, w], scale (grid points per native surface px)."""
    x, y, z = [tifffile.imread(f"{MESH}/{w}_flat/{c}.tif").astype(np.float32) for c in "xyz"]; sc = json.load(open(f"{MESH}/{w}_flat/meta.json"))["scale"][0]
    P = np.stack([x, y, z], -1); return P, (z > 0) & (x > 0) & (y > 0), sc
def normals(P, valid, sigma=2.0):
    """Unit normals from the cross product of the grid derivatives of the (lightly smoothed) mesh; invalid points get 0."""
    Q = np.where(valid[..., None], P, 0).astype(np.float32); wgt = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    Q = cv2.GaussianBlur(Q, (0, 0), sigma) / np.maximum(wgt, 1e-3)[..., None]
    n = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n[~valid] = 0; return n.astype(np.float32)
def grid96_to_mesh(y0, x0, h, w, sc):
    """Mesh-grid coordinates (row, col as float32 maps) of the 9.6 um map pixels [y0:y0+h, x0:x0+w] (pixel centres, as cv2.resize)."""
    r = ((np.arange(y0, y0 + h) + 0.5) / S96 - 0.5) * sc; c = ((np.arange(x0, x0 + w) + 0.5) / S96 - 0.5) * sc
    return np.repeat(r[:, None], w, 1).astype(np.float32), np.repeat(c[None], h, 0).astype(np.float32)
