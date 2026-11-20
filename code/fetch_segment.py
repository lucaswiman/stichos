"""Download a whole surface-volume zarr level (uncompressed v2 chunks) of one segment from the Vesuvius open-data bucket, with many
parallel connections (the bucket gives ~5-15 KB/s per connection from this machine on 2026-11-19). Data is untrusted: only written to OUT.
usage: fetch_segment.py ZARR_URL_PREFIX LEVEL OUT.npy [THREADS=128]     e.g. https://.../surface-volumes/<name>.zarr 0 data/x/sv_l0.npy"""
import sys, json, numpy as np, requests, time
from concurrent.futures import ThreadPoolExecutor
base, lvl, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]; T = int(sys.argv[4]) if len(sys.argv) > 4 else 128
s = requests.Session(); s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=T))
z = json.loads(s.get(f"{base}/{lvl}/.zarray", timeout=120).text); assert z["compressor"] is None and z["dtype"] == "|u1", z
Z, Y, X = z["shape"]; cz, cy, cx = z["chunks"]; assert cz == Z, "expects full-depth chunks"
vol = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(Z, Y, X)); sep = z.get("dimension_separator", ".")
keys = [(a, b) for a in range((Y + cy - 1) // cy) for b in range((X + cx - 1) // cx)]; done = [0]; t0 = time.time()
def get(k):
    a, b = k; url = f"{base}/{lvl}/0{sep}{a}{sep}{b}"
    for _ in range(10):
        try:
            r = s.get(url, timeout=600)
            if r.status_code == 404: break
            if r.status_code == 200:
                c = np.frombuffer(r.content, np.uint8).reshape(cz, cy, cx); h, w = min(cy, Y - a * cy), min(cx, X - b * cx)
                vol[:, a * cy:a * cy + h, b * cx:b * cx + w] = c[:, :h, :w]; break
        except requests.RequestException: time.sleep(2)
    else: raise RuntimeError(url)
    done[0] += 1
    if done[0] % 50 == 0: print(f"{done[0]}/{len(keys)} chunks, {time.time() - t0:.0f}s", flush=True)
with ThreadPoolExecutor(T) as ex: list(ex.map(get, keys))
vol.flush(); print("done", vol.shape, f"{time.time() - t0:.0f}s")
