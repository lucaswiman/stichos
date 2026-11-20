"""Render surface layers from a 3-D scan and a tifxyz mesh (2026-11-20), for segments that have no published surface volume.
tifxyz = three float32 images x.tif / y.tif / z.tif on a coarse grid of the flattened sheet (meta.json 'scale', e.g. 0.05: one grid point per
20 canvas pixels; invalid points are <= 0) giving each grid point's position in the scan's level-0 voxel coordinates.
For an output pixel at canvas position (row, col): position P by bilinear interpolation of the grid, unit normal n from the grid's finite
differences, and layer t sampled trilinearly at P + sign * t * n (t in level-0 voxels) from zarr level LEVEL (uncompressed v2 chunks,
array order z, y, x), fetched over HTTP on demand (cached as raw files) or read from a local chunk folder.
Library: load_tifxyz, ChunkVol, render. The data is untrusted: bytes are only interpreted as uint8 arrays."""
import os, json, numpy as np, torch, torch.nn.functional as F, tifffile, requests
from concurrent.futures import ThreadPoolExecutor

def load_tifxyz(d):
    X, Y, Z = [tifffile.imread(f"{d}/{c}.tif").astype(np.float32) for c in "xyz"]; meta = json.load(open(f"{d}/meta.json")); sc = meta["scale"]; sc = sc[0] if isinstance(sc, (list, tuple)) else sc
    P = np.stack([X, Y, Z], -1); valid = (P > 0).all(-1)
    return P, valid, float(sc), meta

class ChunkVol:
    """Uncompressed zarr v2 level with chunks [C,C,C]; local folder <root>/<z>/<y>/<x> and/or URL prefix .../<level>/ (missing chunk = zeros)."""
    def __init__(self, root, url=None, shape=None, C=128, threads=96):
        self.root, self.url, self.C, self.shape, self.cache = root, url, C, shape, {}; os.makedirs(root, exist_ok=True)
        self.s = requests.Session(); self.s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=threads)); self.threads = threads
    def _path(self, k): return f"{self.root}/{k[0]}/{k[1]}/{k[2]}"
    def _fetch(self, k):
        p = self._path(k)
        if os.path.exists(p) or os.path.exists(p + ".none") or self.url is None: return
        for _ in range(10):
            try:
                r = self.s.get(f"{self.url}/{k[0]}/{k[1]}/{k[2]}", timeout=600)
                if r.status_code in (403, 404): os.makedirs(os.path.dirname(p), exist_ok=True); open(p + ".none", "w").close(); return
                if r.status_code == 200 and len(r.content) == self.C ** 3:
                    os.makedirs(os.path.dirname(p), exist_ok=True); open(p + ".tmp", "wb").write(r.content); os.replace(p + ".tmp", p); return
            except requests.RequestException: pass
        raise RuntimeError(f"chunk {k} failed")
    def ensure(self, keys):
        keys = [k for k in keys if not (os.path.exists(self._path(k)) or os.path.exists(self._path(k) + ".none"))]
        if keys and self.url is not None:
            with ThreadPoolExecutor(self.threads) as ex: list(ex.map(self._fetch, keys))
        return len(keys)
    def chunk(self, k):
        if k not in self.cache:
            p = self._path(k); self.cache[k] = np.fromfile(p, np.uint8).reshape(self.C, self.C, self.C) if os.path.exists(p) else None
            if len(self.cache) > 600: self.cache.pop(next(iter(self.cache)))
        return self.cache[k]
    def keys_for(self, lo, hi):
        C = self.C; return [(a, b, c) for a in range(lo[0] // C, hi[0] // C + 1) for b in range(lo[1] // C, hi[1] // C + 1) for c in range(lo[2] // C, hi[2] // C + 1) if min(a, b, c) >= 0]
    def block(self, lo, hi):   # inclusive voxel bounds (z, y, x) -> uint8 array
        C = self.C; out = np.zeros([hi[i] - lo[i] + 1 for i in range(3)], np.uint8)
        for k in self.keys_for(lo, hi):
            ch = self.chunk(k)
            if ch is None: continue
            a0 = [max(lo[i], k[i] * C) for i in range(3)]; a1 = [min(hi[i], k[i] * C + C - 1) for i in range(3)]
            out[a0[0] - lo[0]:a1[0] - lo[0] + 1, a0[1] - lo[1]:a1[1] - lo[1] + 1, a0[2] - lo[2]:a1[2] - lo[2] + 1] = ch[a0[0] - k[0] * C:a1[0] - k[0] * C + 1, a0[1] - k[1] * C:a1[1] - k[1] * C + 1, a0[2] - k[2] * C:a1[2] - k[2] * C + 1]
        return out

def _grids(P, valid):
    """position grid and unit normals (cross of the column and row derivatives) as torch tensors [1,3,h,w]; invalid points get zero weight."""
    Pt = torch.from_numpy(P).permute(2, 0, 1)[None].cuda(); Vt = torch.from_numpy(valid.astype(np.float32))[None, None].cuda()
    dc = torch.zeros_like(Pt); dr = torch.zeros_like(Pt); dc[..., 1:-1] = (Pt[..., 2:] - Pt[..., :-2]) / 2; dr[..., 1:-1, :] = (Pt[..., 2:, :] - Pt[..., :-2, :]) / 2
    n = torch.cross(dc, dr, dim=1); n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)
    ok = Vt.clone(); ok[..., 1:-1] *= Vt[..., 2:] * Vt[..., :-2]; ok[..., 1:-1, :] *= Vt[..., 2:, :] * Vt[..., :-2, :]
    return Pt, n, ok

def render(vol, P, valid, scale, r0, c0, H, W, step, offsets, level=0, sign=1.0, tile=256, prefetch=True, log=None):
    """-> uint8 [len(offsets), H, W]; output pixel (i, j) is canvas position (r0 + (i + .5) * step, c0 + (j + .5) * step); offsets in level-0 voxels."""
    Pt, Nt, Ok = _grids(P, valid); gh, gw = P.shape[:2]; f = 2 ** level; out = np.zeros((len(offsets), H, W), np.uint8); off = torch.tensor(offsets, dtype=torch.float32, device="cuda") * sign
    def tile_geo(i0, j0, h, w):
        rr = (r0 + (torch.arange(i0, i0 + h, device="cuda") + .5) * step) * scale; cc = (c0 + (torch.arange(j0, j0 + w, device="cuda") + .5) * step) * scale
        g = torch.stack(torch.meshgrid(2 * cc / (gw - 1) - 1, 2 * rr / (gh - 1) - 1, indexing="xy"), -1)[None]   # x = column, y = row
        p = F.grid_sample(Pt, g, mode="bilinear", align_corners=True)[0]; n = F.grid_sample(Nt, g, mode="bilinear", align_corners=True)[0]; ok = F.grid_sample(Ok, g, mode="bilinear", align_corners=True)[0, 0] > 0.999
        n = n / n.norm(dim=0, keepdim=True).clamp(min=1e-6); q = (p[None] + off[:, None, None, None] * n[None] + 0.5) / f - 0.5   # [T,3,h,w] in level voxels, order x, y, z
        return q, ok
    tiles = [(i0, j0, min(tile, H - i0), min(tile, W - j0)) for i0 in range(0, H, tile) for j0 in range(0, W, tile)]
    def bounds(q, ok):
        qq = q.permute(1, 0, 2, 3)[:, :, ok]; lo = torch.floor(qq.amin(dim=(1, 2))).long().cpu().numpy() - 1; hi = torch.ceil(qq.amax(dim=(1, 2))).long().cpu().numpy() + 1
        return [int(max(0, lo[2])), int(max(0, lo[1])), int(max(0, lo[0]))], [int(hi[2]), int(hi[1]), int(hi[0])]   # (z, y, x)
    if prefetch and vol.url is not None:
        keys = set()
        for t in tiles:
            q, ok = tile_geo(*t)
            if bool(ok.any()): keys.update(vol.keys_for(*bounds(q, ok)))
        n_new = vol.ensure(sorted(keys))
        if log: log(f"chunks needed {len(keys)}, fetched {n_new}")
    for ti, (i0, j0, h, w) in enumerate(tiles):
        q, ok = tile_geo(i0, j0, h, w)
        if not bool(ok.any()): continue
        lo, hi = bounds(q, ok); B = torch.from_numpy(vol.block(lo, hi)).cuda().float()[None, None]   # [1,1,Dz,Dy,Dx]
        size = torch.tensor([hi[2] - lo[2], hi[1] - lo[1], hi[0] - lo[0]], dtype=torch.float32, device="cuda").clamp(min=1); org = torch.tensor([lo[2], lo[1], lo[0]], dtype=torch.float32, device="cuda")
        g = (2 * (q.permute(0, 2, 3, 1) - org) / size - 1)[None]   # [1,T,h,w,3] (x, y, z) normalised
        s = F.grid_sample(B, g, mode="bilinear", align_corners=True, padding_mode="zeros")[0, 0]; s = torch.where(ok[None], s, torch.zeros_like(s))
        out[:, i0:i0 + h, j0:j0 + w] = s.round().clamp(0, 255).byte().cpu().numpy()
        if log and (ti + 1) % 50 == 0: log(f"tile {ti + 1}/{len(tiles)}")
    return out
