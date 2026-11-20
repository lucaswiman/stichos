"""Download one public file from the Vesuvius open-data bucket in parallel byte ranges (the bucket gives ~5-15 KB/s per connection from
this machine on 2026-11-19, but parallel connections add up). The data is treated as untrusted: only written to OUT, never executed.
usage: fetch_parallel.py URL OUT [THREADS=96] [PART_BYTES=200000]"""
import sys, requests
from concurrent.futures import ThreadPoolExecutor
url, out = sys.argv[1], sys.argv[2]; T = int(sys.argv[3]) if len(sys.argv) > 3 else 96; P = int(sys.argv[4]) if len(sys.argv) > 4 else 200000
s = requests.Session(); s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=T))
n = int(s.head(url, timeout=60).headers["Content-Length"]); parts = [(a, min(a + P, n) - 1) for a in range(0, n, P)]
def get(r):
    for _ in range(8):
        try:
            x = s.get(url, headers={"Range": f"bytes={r[0]}-{r[1]}"}, timeout=300, stream=True); b = x.raw.read(decode_content=False)   # stored bytes (some files are gzip-encoded)
            if x.status_code in (200, 206) and len(b) == r[1] - r[0] + 1: return b
        except requests.RequestException: pass
    raise RuntimeError(f"range {r} failed")
with ThreadPoolExecutor(T) as ex: data = b"".join(ex.map(get, parts))
import gzip
if data[:2] == b"\x1f\x8b": data = gzip.decompress(data); print("gzip-encoded on the server; decompressed")
open(out, "wb").write(data); print("wrote", out, len(data), "bytes (server size", n, ")")
