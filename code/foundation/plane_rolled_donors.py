"""Match donor and evaluation scale using measured surface CT and rolled-scroll ink annotations."""

import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import cv2
import numcodecs
import numpy as np
import torch
import zarr
from ct_cubes import BUCKET, CAT
from extended_texture_sites import fetch
from original_crackle_evaluate import baseline
from plane_probe import CACHE, OUT, infer, load_net, probe, score, write
from plane_ssl import normalized
from sklearn.metrics import average_precision_score

DONORS = ("PHerc0814", "PHerc0841", "PHerc1667")
STORE = CACHE / "rolled_donors"


def resources(objects=DONORS):
    cat = json.loads(CAT.read_text())["samples"]
    for obj in objects:
        for seg in cat[obj]["segments"].values():
            items = seg["data"] or []
            labels_available = [
                d["origins"][0]["path"] for d in items if d["type"] == "ink-labels"
            ]
            label = next(
                (
                    q
                    for q in labels_available
                    if "2.399um-volume" in q or "2.403um-volume" in q
                ),
                None,
            )
            if not label and obj not in DONORS and labels_available:
                label = min(
                    labels_available,
                    key=lambda q: abs(
                        float(q.split("/ink-labels/")[1].split("um-")[0]) - 2.4
                    ),
                )
            if not label:
                continue
            scan = label.split("volume-")[-1].split("/")[0]
            vol = next(
                d["origins"][0]["path"]
                for d in items
                if d["type"] == "layers-zarr" and scan in d["origins"][0]["path"]
            )
            yield obj, seg["id"], label, vol


def labels(url, path):
    path.mkdir(parents=True, exist_ok=True)

    def stage(key):
        f = path / key
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(fetch(url + key))

    stage("zarr.json")
    meta = json.loads((path / "zarr.json").read_text())
    shards = np.ceil(
        np.array(meta["shape"]) / meta["chunk_grid"]["configuration"]["chunk_shape"]
    ).astype(int)
    for i, j in np.ndindex(*shards):
        stage(f"c/{i}/{j}")
    return zarr.open_array(str(path), mode="r")[:]


def material_statistics(lower, center, upper):
    value = center.astype("float32")
    mu = cv2.blur(value, (9, 9))
    sd = np.maximum(0, cv2.blur(value**2, (9, 9)) - mu**2) ** 0.5
    normal = cv2.blur(value - (lower.astype("float32") + upper) / 2, (9, 9))
    return np.stack((mu, np.log1p(sd), baseline(value), normal), axis=-1)


def prepare(job, store=STORE, dense=False):
    obj, seg, label, vol = job
    path = store / (obj + "_" + seg + ".npz")
    if path.exists():
        return
    lab, known = [
        labels(BUCKET + label.rstrip("/") + f"/{k}.zarr/2/", store / "labels" / seg / k)
        for k in ("inklabels", "supervision")
    ]
    base = BUCKET + vol.rstrip("/") + "/2/"
    meta = json.loads(fetch(base + ".zarray"))
    depth = meta["shape"][0]
    assert (
        meta["chunks"] == [depth, 128, 128]
        and meta["dtype"] == "|u1"
        and list(lab.shape) == meta["shape"][1:]
    )
    scales = json.loads(fetch(BUCKET + vol.rstrip("/") + "/.zattrs"))["multiscales"][0][
        "datasets"
    ][2]["coordinateTransformations"][0]["scale"]
    center = (depth - 1) // 2 - 2
    slices = np.rint(
        center + np.array([-38.4, -19.2, 0, 19.2, 38.4]) / scales[0]
    ).astype(int)
    first, last = slices[[0, -1]]
    assert 0 <= first < last < depth and min(scales) > 0
    fg = (known == known.max()) & (lab == lab.max())
    bg = (known == known.max()) & (lab == 0)
    if known.max() == 0 or lab.max() == 0:
        raise ValueError(f"Empty {seg}")
    rng = np.random.default_rng(int(seg) % 2**32)
    tiles = [(i, j) for i, j in np.ndindex(lab.shape[0] // 128, lab.shape[1] // 128)]
    # Prefer tiles containing both labels. Reserve room for single-class neighborhoods.
    cats = [[], [], []]
    for h in rng.permutation(len(tiles)):
        i, j = tiles[h]
        s = np.s_[i * 128 + 26 : i * 128 + 102, j * 128 + 26 : j * 128 + 102]
        a, b = fg[s].sum() >= 30, bg[s].sum() >= 100
        if a or b:
            cats[0 if a and b else (1 if a else 2)].append((i, j))
    selected = cats[0][:150] if dense else cats[0][:70] + cats[1][:30] + cats[2][:30]
    u, v = np.mgrid[-12:12, -12:12].astype("float32")

    def tile(key):
        i, j = key
        codec = meta["compressor"]
        byte_range = None if codec else (first * 128**2, (last + 1) * 128**2 - 1)
        key = meta.get("dimension_separator", ".").join(map(str, (0, i, j)))
        raw = fetch(base + key, byte_range, missing_ok=True)
        if raw is None:
            return [], [], [], [], [], []
        if codec:
            raw = memoryview(numcodecs.get_codec(codec).decode(raw)).cast("B")[
                first * 128**2 : (last + 1) * 128**2
            ]
        planes = np.frombuffer(raw, np.uint8).reshape(last - first + 1, 128, 128)[
            slices - first
        ]
        f = fg[i * 128 : i * 128 + 128, j * 128 : j * 128 + 128]
        b = bg[i * 128 : i * 128 + 128, j * 128 : j * 128 + 128]
        f = cv2.erode(f.astype("uint8"), np.ones((5, 5), np.uint8)).astype(bool)
        b = cv2.erode(b.astype("uint8"), np.ones((7, 7), np.uint8)).astype(bool)
        yy, xx = np.mgrid[25:103:4, 25:103:4].reshape(2, -1)
        quality = material_statistics(planes[1], planes[2], planes[3])
        groove = quality[:, :, 2]
        neg = b[yy, xx]
        hard = (
            neg & (groove[yy, xx] >= np.quantile(groove[yy[neg], xx[neg]], 0.7))
            if neg.any()
            else neg
        )
        pts = []
        ys = []
        tiles = []
        locations = []
        grooves = []
        gen = np.random.default_rng(int(seg) + i * 100003 + j)
        for mask, y, n in ((f[yy, xx], 1, 18), (hard, 0, 12), (neg & ~hard, 0, 6)):
            if dense:
                n = 80 if y or mask is hard else 0
            ids = np.flatnonzero(mask)
            for k in gen.choice(ids, min(n, len(ids)), replace=False):
                patches = []
                for spacing, z in ((8, [1, 2, 3]), (16, [0, 2, 4])):
                    maps = [
                        (xx[k] + v * spacing / scales[2]).astype("float32"),
                        (yy[k] + u * spacing / scales[1]).astype("float32"),
                    ]
                    patch = np.stack(
                        [cv2.remap(planes[t], *maps, cv2.INTER_LINEAR) for t in z]
                    )
                    if (patch > 0).mean() < 0.95:
                        break
                    patches.append(
                        normalized(torch.from_numpy(patch[None].astype("float32")))[0]
                        .half()
                        .numpy()
                    )
                if len(patches) == 2:
                    pts.append(np.concatenate(patches))
                    ys.append(y)
                    tiles.append((i, j))
                    locations.append((yy[k], xx[k]))
                    grooves.append(bool(hard[k]))
        return pts, ys, tiles, locations, grooves, [quality[a, b] for a, b in locations]

    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(tile, selected))
    x = [u for row in results for u in row[0]]
    if not x:
        raise ValueError(f"No labeled material {obj} {seg}")
    np.savez_compressed(
        path,
        x=np.stack(x),
        y=[u for row in results for u in row[1]],
        tile=[u for row in results for u in row[2]],
        yx=[u for row in results for u in row[3]],
        groove=[u for row in results for u in row[4]],
        material=[u for row in results for u in row[5]],
    )
    print(obj, seg, len(x), len(selected), flush=True)


def regression(tags, destination="surface_dev.json"):
    files = sorted(STORE.glob("PHerc*.npz"))
    X, Y, group = [], [], []
    for p in files:
        with np.load(p) as d:
            X.append(d["x"])
            Y.append(d["y"])
            group.extend([p.name.split("_")[0]] * len(Y[-1]))
    x, y, group = np.concatenate(X), np.concatenate(Y), np.array(group)
    dev = {}
    for tag in tags:
        net = load_net(tag)
        inputs = x if tag.startswith("dual+") else x[:, :3]
        if tag.startswith("flat+"):
            inputs = np.repeat(x[:, 1:2], 3, axis=1)
        f = infer(net, inputs, np.arange(len(x)))
        dev[tag] = {}
        for g in DONORS:
            test = group == g
            model = probe(f[~test], y[~test], group[~test])
            dev[tag][g] = float(average_precision_score(y[test], score(model, f[test])))
        model = probe(f, y, group)
        folder = OUT / "probes" / tag
        folder.mkdir(exist_ok=True, parents=True)
        with open(folder / "rolled_surface.pkl", "wb") as h:
            pickle.dump(model, h)
        if tag == "topology_all_31_9600":
            scaler, logistic = model
            weight = logistic.coef_[0] / scaler.scale_
            bias = float(logistic.intercept_[0] - weight @ scaler.mean_)
            head = {
                "weight": torch.tensor(weight[None], dtype=torch.float32),
                "bias": torch.tensor([bias], dtype=torch.float32),
            }
            torch.save(
                {"net": net.cpu().state_dict(), "head": head, "rank_input": True},
                OUT / "rolled_texture.pt",
            )
        print(tag, dev[tag], flush=True)
    write(
        OUT / destination,
        {
            "donors": {
                g: {"n": int((group == g).sum()), "ink": int(y[group == g].sum())}
                for g in DONORS
            },
            "folds": dev,
        },
    )


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    STORE.mkdir(parents=True, exist_ok=True)
    for row in resources():
        prepare(row)
    regression(sys.argv[1:])
