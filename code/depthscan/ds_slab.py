"""Depth-scan slab around the published w058 surface of PHerc. 1447 (2026-11-20). For a window of our 9.6 um map grid (the grid of
data/pherc1447_ymn_w058: human labels, argus maps) sample the raw scan at  p(u, v) + k * 9.6 um * n(u, v)  for k = KMIN..KMAX, where p is
the published surface and n its normal: plane k = 0 is the published surface, plane k lies k * 9.6 um along +n. Values clipped at 200
(as prep_unread.py). The scan chunks (128^3, uncompressed, public bucket) are fetched only where the slab needs them.
usage: ds_slab.py window            choose the window (largest labelled area), write outputs/depthscan/window.json
       ds_slab.py plan              exact list of scan chunks the slab touches -> data/pherc1447_scan/chunks_<src>.txt
       ds_slab.py fetch             download them -> data/pherc1447_vol/0/z/y/x
       ds_slab.py render            -> data/pherc1447_scan/w058_slab.npy [K, h, w] uint8, valid.npy [h, w]
env DS_SRC=surf: the same for the published surface prediction -> w058_surfslab.npy (chunks in data/pherc1447_surf)"""
import sys, os, json, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/depthscan"); import ds_lib as L
R = L.R; O = f"{R}/outputs/depthscan"; SC = f"{R}/data/pherc1447_scan"; VOL = f"{R}/data/pherc1447_vol/0"; os.makedirs(O, exist_ok=True); os.makedirs(SC, exist_ok=True)
SRC = os.environ.get("DS_SRC", "ct"); B_ = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/"   # DS_SRC=surf: the published surface prediction (pretrained model m7, threshold 0.2) instead of the scan
if SRC == "ct": URL = B_ + "volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/"; C = 128; NAME = "slab"; dec = lambda b: np.frombuffer(b, np.uint8)
else:
    import numcodecs
    URL = B_ + "representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"; C = 192; NAME = "surfslab"; VOL = f"{R}/data/pherc1447_surf/0"; _bl = numcodecs.Blosc(); dec = lambda b: np.frombuffer(_bl.decode(b), np.uint8)
SHAPE = (24297, 8343, 8343); KMIN, KMAX = -84, 53; STEP = 9.6 / L.PITCH; T = 512   # planes k = -84..+53 (16-plane windows centred -76..+45)
mode = sys.argv[1]
if mode == "window":
    m = np.load(f"{R}/data/pherc1447_ymn_w058/mask96.npy"); H, W = m.shape; w = 4096; col = m.sum(0).astype(np.float64); cs = np.concatenate([[0], np.cumsum(col)])
    x0 = int(np.argmax(cs[w:] - cs[:-w])) // 128 * 128; json.dump(dict(y0=0, x0=x0, h=H, w=w), open(f"{O}/window.json", "w"))
    print("map grid", m.shape, "| labelled px total", int(m.sum()), "| window cols", x0, x0 + w, "labelled px inside", int(m[:, x0:x0 + w].sum())); sys.exit()
wj = json.load(open(f"{O}/window.json")); y0, x0, h, w = wj["y0"], wj["x0"], wj["h"], wj["w"]
P, V, sc = L.mesh("w058"); N = L.normals(P, V); Pt = np.where(V[..., None], P, 0)
ks = torch.arange(KMIN, KMAX + 1, device="cuda", dtype=torch.float32) * STEP
def tile_points(ty, tx):
    """-> pts [K, th, tw, 3] (x, y, z native voxels, cuda), ok [th, tw] for map tile at (ty, tx)."""
    th, tw = min(T, h - ty), min(T, w - tx); mr, mc = L.grid96_to_mesh(y0 + ty, x0 + tx, th, tw, sc)
    p = cv2.remap(Pt, mc, mr, cv2.INTER_LINEAR); n = cv2.remap(N, mc, mr, cv2.INTER_LINEAR); ok = cv2.remap(V.astype(np.float32), mc, mr, cv2.INTER_LINEAR) > 0.999
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9); p = torch.from_numpy(p).cuda(); n = torch.from_numpy(n.astype(np.float32)).cuda()
    return p[None] + ks[:, None, None, None] * n[None], ok
tiles = [(ty, tx) for ty in range(0, h, T) for tx in range(0, w, T)]
if mode == "plan":
    keys = set()
    for ty, tx in tiles:
        pts, ok = tile_points(ty, tx)
        if not ok.any(): continue
        q = pts[:, torch.from_numpy(ok).cuda()].reshape(-1, 3)[:, [2, 1, 0]]   # z, y, x
        for d in (0.0, 1.0):
            ci = torch.unique((torch.floor(q) + d).clamp_min(0).long() // C, dim=0).cpu().numpy(); keys.update(map(tuple, ci[(ci < (np.array(SHAPE) + C - 1) // C).all(1)]))
    keys = sorted(keys); open(f"{SC}/chunks_{SRC}.txt", "w").write("\n".join("/".join(map(str, k)) for k in keys) + "\n"); print("chunks", len(keys), "= %.1f GB" % (len(keys) * C ** 3 / 1e9))
elif mode == "fetch":
    import requests, time
    from concurrent.futures import ThreadPoolExecutor
    keys = open(f"{SC}/chunks_{SRC}.txt").read().split(); s = requests.Session(); s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64)); done = [0, 0, 0]; t0 = time.time()
    def get(k):
        p = f"{VOL}/{k}"
        if not os.path.exists(p) and not os.path.exists(p + ".404"):
            for _ in range(6):
                try: r = s.get(URL + k, timeout=120)
                except Exception: continue
                if r.status_code == 200 and (SRC != "ct" or len(r.content) == C ** 3):
                    os.makedirs(os.path.dirname(p), exist_ok=True); open(p + ".tmp", "wb").write(r.content); os.rename(p + ".tmp", p); done[1] += 1; break
                if r.status_code in (403, 404): os.makedirs(os.path.dirname(p), exist_ok=True); open(p + ".404", "w").close(); done[2] += 1; break
        done[0] += 1
        if done[0] % 250 == 0: print(f"{done[0]}/{len(keys)} fetched {done[1]} absent {done[2]} {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(32) as ex: list(ex.map(get, keys))
    print("done", done, f"{time.time() - t0:.0f}s")
elif mode == "render":
    K = KMAX - KMIN + 1; out = np.lib.format.open_memmap(f"{SC}/w058_{NAME}.npy", mode="w+", dtype=np.uint8, shape=(K, h, w)); valid = np.zeros((h, w), bool); miss = 0
    for it, (ty, tx) in enumerate(tiles):
        pts, ok = tile_points(ty, tx); th, tw = ok.shape
        if not ok.any(): continue
        okc = torch.from_numpy(ok).cuda(); q = pts[:, okc]; lo = torch.floor(q.reshape(-1, 3).min(0).values).long().clamp_min(0); hi = torch.floor(q.reshape(-1, 3).max(0).values).long() + 2
        lo = lo.cpu().numpy()[[2, 1, 0]]; hi = np.minimum(hi.cpu().numpy()[[2, 1, 0]], SHAPE); c0 = lo // C; c1 = (hi - 1) // C + 1; box = np.zeros(tuple((c1 - c0) * C), np.uint8)
        for cz in range(c0[0], c1[0]):
            for cy in range(c0[1], c1[1]):
                for cx in range(c0[2], c1[2]):
                    f = f"{VOL}/{cz}/{cy}/{cx}"
                    if os.path.exists(f): box[(cz - c0[0]) * C:(cz - c0[0] + 1) * C, (cy - c0[1]) * C:(cy - c0[1] + 1) * C, (cx - c0[2]) * C:(cx - c0[2] + 1) * C] = dec(open(f, "rb").read()).reshape(C, C, C)
        B = torch.from_numpy(box).cuda().float()[None, None]; org = torch.tensor((c0 * C)[[2, 1, 0]].astype(np.float32), device="cuda"); dim = torch.tensor(np.array(box.shape)[[2, 1, 0]].astype(np.float32), device="cuda")
        g = (pts - org) / (dim - 1) * 2 - 1   # x, y, z order as grid_sample expects (x -> last dim)
        res = torch.zeros(K, th, tw, device="cuda")
        for k in range(K): res[k] = F.grid_sample(B, g[k][None, None], mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0]
        res = res.clamp(0, 200 if SRC == "ct" else 255).round().byte() * okc[None]; out[:, ty:ty + th, tx:tx + tw] = res.cpu().numpy(); valid[ty:ty + th, tx:tx + tw] = ok
        if it % 8 == 0: print(f"tile {it}/{len(tiles)} box {box.shape}", flush=True)
    out.flush(); np.save(f"{SC}/valid.npy", valid) if SRC == "ct" else None; print("slab", out.shape, "valid share %.3f" % valid.mean())
