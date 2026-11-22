"""Cache the public exposed-fragment scans and Handmer's registration references."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/crackle"
OUT = ROOT / "outputs/foundation/crackle"
FRAGMENTS = {1: "PHercParis2Fr47", 3: "PHercParis1Fr34"}
PLANES = (24, 28, 32, 36, 40)
FIGURES = {"overview": "25bde", "yk": "db73d", "right": "8898e", "k": "556e9"}


def fragment_url(frag):
    return f"https://dl.ash2txt.org/fragments/Frag{frag}/{FRAGMENTS[frag]}.volpkg/working/54keV_exposed_surface/"


def download(item):
    url, path = item
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for block in r.iter_content(1024 * 1024):
                        f.write(block)
                if "Content-Length" in r.headers and not r.headers.get("Content-Encoding"):
                    assert tmp.stat().st_size == int(r.headers["Content-Length"])
            tmp.replace(path)
            print(path.name, flush=True)
            return
        except (OSError, requests.RequestException, AssertionError):
            if attempt == 2:
                raise


if __name__ == "__main__":
    jobs = [(f"https://caseyhandmer.wordpress.com/wp-content/uploads/2023/08/{prefix}-unnamed.png",
             CACHE / "handmer" / f"{key}.png") for key, prefix in FIGURES.items()]
    for frag in (3, 1):
        for name in ("inklabels.png", "mask.png", "ir.png", *(f"surface_volume/{z:02}.tif" for z in PLANES)):
            jobs.append((fragment_url(frag) + name, CACHE / str(frag) / Path(name).name))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, jobs))
