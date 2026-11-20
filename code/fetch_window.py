"""Download a window of a surface-volume zarr level (uncompressed v2, full-depth chunks) from the open-data bucket with parallel connections.
usage: fetch_window.py ZARR_URL LEVEL Y0 X0 H W OUT.npy [THREADS=128]   (Y0, X0, H, W multiples of the chunk size) -> OUT.npy [L, H, W] uint8"""
import sys, json, numpy as np, requests, time
from concurrent.futures import ThreadPoolExecutor
base, lvl, y0, x0, H, W, out = sys.argv[1].rstrip("/"), sys.argv[2], *map(int, sys.argv[3:7]), sys.argv[7]; T = int(sys.argv[8]) if len(sys.argv) > 8 else 128
s = requests.Session(); s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=T)); z = json.loads(s.get(f"{base}/{lvl}/.zarray", timeout=120).text)
L, Y, X = z["shape"]; cz, cy, cx = z["chunks"]; sep = z.get("dimension_separator", "."); assert z["compressor"] is None and cz == L and y0 % cy == 0 and x0 % cx == 0 and H % cy == 0 and W % cx == 0, z
vol = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(L, H, W)); keys = [(a, b) for a in range(H // cy) for b in range(W // cx)]; done = [0]; t0 = time.time()
def get(k):
    a, b = k; url = f"{base}/{lvl}/0{sep}{y0 // cy + a}{sep}{x0 // cx + b}"
    for _ in range(10):
        try:
            r = s.get(url, timeout=600)
            if r.status_code in (403, 404): break
            if r.status_code == 200 and len(r.content) == cz * cy * cx: vol[:, a * cy:(a + 1) * cy, b * cx:(b + 1) * cx] = np.frombuffer(r.content, np.uint8).reshape(cz, cy, cx); break
        except requests.RequestException: time.sleep(2)
    else: raise RuntimeError(url)
    done[0] += 1
    if done[0] % 500 == 0: print(f"{done[0]}/{len(keys)} chunks, {time.time() - t0:.0f}s", flush=True)
with ThreadPoolExecutor(T) as ex: list(ex.map(get, keys))
vol.flush(); print("done", vol.shape, f"{time.time() - t0:.0f}s", flush=True)
