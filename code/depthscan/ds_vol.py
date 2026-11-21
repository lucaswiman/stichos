"""Streaming access to a public scan (or a surface prediction) of the open-data bucket: chunk files are fetched over HTTPS only where
needed, cached under a local directory, and sampled trilinearly on the GPU (2026-11-20). No whole-volume download.
Vol(url, shape, chunk, cache, blosc=False).sample(pts)   pts [..., 3] float tensor (x, y, z in voxels of that array) -> values float [...]"""
import os, numpy as np, torch, torch.nn.functional as F, requests
from concurrent.futures import ThreadPoolExecutor
class Vol:
    def __init__(s, url, shape, chunk, cache, blosc=False, fetch=True):
        s.url, s.shape, s.C, s.cache, s.fetch = url, tuple(shape), chunk, cache, fetch; s.ses = requests.Session(); s.ses.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64)); s.fetched = 0
        if blosc:
            import numcodecs
            bl = numcodecs.Blosc(); s.dec = lambda b: np.frombuffer(bl.decode(b), np.uint8)
        else: s.dec = lambda b: np.frombuffer(b, np.uint8)
    def _get(s, key):
        p = f"{s.cache}/{key}"
        if os.path.exists(p) or os.path.exists(p + ".404") or not s.fetch: return
        for _ in range(6):
            try: r = s.ses.get(s.url + key, timeout=120)
            except Exception: continue
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if r.status_code == 200: open(p + ".tmp", "wb").write(r.content); os.rename(p + ".tmp", p); s.fetched += 1; return
            if r.status_code in (403, 404): open(p + ".404", "w").close(); return
    def box(s, lo, hi):
        """uint8 array [z, y, x] covering chunks c0..c1 that contain voxels lo..hi (z, y, x); -> (array, origin z y x)."""
        C = s.C; c0 = np.maximum(np.asarray(lo) // C, 0); c1 = np.minimum((np.asarray(hi) - 1) // C + 1, (np.asarray(s.shape) + C - 1) // C); keys = [(cz, cy, cx) for cz in range(c0[0], c1[0]) for cy in range(c0[1], c1[1]) for cx in range(c0[2], c1[2])]
        with ThreadPoolExecutor(32) as ex: list(ex.map(lambda k: s._get("/".join(map(str, k))), keys))
        out = np.zeros(tuple(np.maximum(c1 - c0, 1) * C), np.uint8)
        for cz, cy, cx in keys:
            p = f"{s.cache}/{cz}/{cy}/{cx}"
            if os.path.exists(p): out[(cz - c0[0]) * C:(cz - c0[0] + 1) * C, (cy - c0[1]) * C:(cy - c0[1] + 1) * C, (cx - c0[2]) * C:(cx - c0[2] + 1) * C] = s.dec(open(p, "rb").read()).reshape(C, C, C)
        return out, c0 * C
    def sample(s, pts, block=None):
        """Trilinear values at pts [..., 3] (x, y, z), cuda float. Loads the bounding box of the points (keep calls local: ~<= 1500^3)."""
        q = pts.reshape(-1, 3); lo = torch.floor(q.min(0).values).long().clamp_min(0).cpu().numpy()[[2, 1, 0]]; hi = (torch.floor(q.max(0).values).long() + 2).cpu().numpy()[[2, 1, 0]]
        b, org = s.box(lo, np.minimum(hi, s.shape)); B = torch.from_numpy(b).cuda().float()[None, None]; o = torch.tensor(org[[2, 1, 0]].astype(np.float32), device="cuda"); dim = torch.tensor(np.array(b.shape)[[2, 1, 0]].astype(np.float32), device="cuda")
        out = torch.empty(q.shape[0], device="cuda")
        for i in range(0, q.shape[0], 1 << 24): out[i:i + (1 << 24)] = F.grid_sample(B, ((q[i:i + (1 << 24)] - o) / (dim - 1) * 2 - 1)[None, None, None], mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0, 0]
        return out.reshape(pts.shape[:-1])
BKT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; R = "/home/lucaswiman/personal/scrollprize"
def pherc1447(fetch=True):
    sh = (24297, 8343, 8343)
    return (Vol(BKT + "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/", sh, 128, f"{R}/data/pherc1447_vol/0", fetch=fetch),
            Vol(BKT + "PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/", sh, 192, f"{R}/data/pherc1447_surf/0", blosc=True, fetch=fetch))
def from_catalogue(sample, pixel_um=8.64, fetch=True):
    """(scan, surface prediction, shape, z_top_to_bottom) for a sample of the open-data catalogue snapshot: the volume at pixel_um that has a surface prediction."""
    import json
    m = json.load(open(f"{R}/data/oda_metadata_20261119/metadata.json"))["samples"][sample]; out = None
    for vid, v in m["volumes"].items():
        t = {d["type"]: d["origins"][0]["path"] for d in v["data"]}
        if abs((v["properties"].get("pixel_size_um") or 0) - pixel_um) < 0.01 and "surface-prediction-zarr" in t and "ome-zarr" in t: out = (v, t)
    v, t = out; vols = []
    for key, name in (("ome-zarr", "vol"), ("surface-prediction-zarr", "surf")):
        za = requests.get(BKT + t[key] + "0/.zarray", timeout=60).json(); vols.append(Vol(BKT + t[key] + "0/", za["shape"], za["chunks"][0], f"{R}/data/scout/{sample}_{name}/0", blosc=za["compressor"] is not None, fetch=fetch))
    return vols[0], vols[1], tuple(vols[0].shape), v["properties"].get("z_direction_is_top_to_bottom")
