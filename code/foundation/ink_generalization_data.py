"""Prepare registered CT slabs for the optical transfer experiment. Label access is explicit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/crackle"

DATA = Path(os.environ.get("INK_GENERALIZATION_DATA", ROOT / "data/ink_generalization"))
RUN = ROOT / "outputs/foundation/ink_generalization"
Z = list(range(14, 48, 3))
NAMES = {1: "PHercParis2Fr47", 2: "PHercParis2Fr143", 3: "PHercParis1Fr34", 4: "PHercParis1Fr39", 5: "PHerc1667Cr1Fr3", 6: "PHerc51Cr4Fr8"}
SCALE = 3.24 / 8


def url(i, item):
    if i in (5, 6):
        frag = i
        scan = {5: "PHerc1667Cr01Fr03_70keV", 6: "PHerc0051Cr04Fr08_53keV"}[i]
        return f"https://dl.ash2txt.org/fragments/Frag{frag}/{NAMES[i]}.volpkg/working/{scan}_3.24um/surface_processing/{item}"
    base = f"https://dl.ash2txt.org/fragments/Frag{i}/{NAMES[i]}.volpkg/working/54keV_exposed_surface/"
    prefix = f"{NAMES[i]}_54keV_" if i == 4 else ""
    return base + prefix + item


def prepare(i, labels=False):
    import cv2
    import tifffile
    from crackle_data import download
    dest = DATA / str(i)
    dest.mkdir(parents=True, exist_ok=True)
    if labels:
        for key in ("mask", "inklabels"):
            name = key + ".png"
            original = CACHE / str(i) / name
            if not original.exists():
                original = dest / name
                download((url(i, name), original))
            im = cv2.imread(str(original), 0)
            result = cv2.resize(im, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
            np.save(dest / (key + ".npy"), result)
        return
    def plane(z):
        name = f"{z:02}.tif"
        file = dest / f"{z:02}.npy"
        if file.exists():
            return
        original = CACHE / str(i) / name
        if not original.exists():
            original = dest / name
            download((url(i, "surface_volume/" + name), original))
        im = tifffile.imread(original)
        sm = cv2.resize(im, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        np.save(file, sm)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(plane, [*Z, 28]))
    print("prepared", i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("id", nargs="+", type=int)
    p.add_argument("--labels", action="store_true")
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    for i in args.id:
        prepare(i, args.labels)
