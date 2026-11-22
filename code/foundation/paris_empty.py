"""Audit the locked fixed3 donor readouts on measured Paris 4 air and sparse tissue."""

import itertools
import json
from collections import Counter

import cv2
import numpy as np
import torch
from paris_visible_align import (
    COARSE,
    LocalVolume,
    catalogue,
    grid,
    open_volume,
    xy_axis,
)
from paris_visible_align import DEPTH as SLAB_DEPTH
from paris_visible_compare import (
    DATA,
    DEPTH,
    ROOT,
    SEEDS,
    fixed3_input,
    plane_features,
    select_depths,
    sha256,
)
from plane_depth_train import make_model
from scipy.ndimage import maximum_filter1d
from scipy.special import expit
from skimage.filters import threshold_otsu

OUT = ROOT / "outputs/foundation/paris_empty"
SURFACE = ROOT / "data/crop_20230702185753_r2/vol_y18432_x12288_12288.npy"
SCANS = {"coarse": (ROOT / "data/s2_ct", 2.4), "fine": (DATA / "20260608103018", 1.129)}
QUANTILES = [0.05, 0.50, 0.95, 1.0]


def area_planes(slab):
    return np.stack(
        [
            cv2.resize(s.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
            for s in slab
        ]
    )


def blocks_at(base):
    counts = Counter(
        tuple(int(v) // 2 for v in p.relative_to(base).parts)
        for p in base.glob("*/*/*")
        if p.name.isdigit()
    )
    return np.array(sorted(k for k, count in counts.items() if count == 8))


def volume_block(base, block):
    cube = np.empty((256, 256, 256), np.uint8)
    for offset in itertools.product((0, 1), repeat=3):
        chunk = 2 * block + offset
        path = base.joinpath(*map(str, chunk))
        target = tuple(slice(i * 128, (i + 1) * 128) for i in offset)
        cube[target] = np.fromfile(path, dtype=np.uint8).reshape((128,) * 3)
    return cube


def measured(raw, pitch):
    if raw.min() > 0:
        return True
    if (raw.max(axis=0) == 0).any():
        return False
    # The paired-scan audit accepts isolated clipped zero intensities when
    # nearby CT exists within 7.2 µm in all three axes. Apply the same rule.
    planes = np.ascontiguousarray(np.moveaxis(raw, 0, -1))
    width = 2 * round(7.2 / pitch) + 1
    has_signal = cv2.dilate(planes, np.ones((width, width), np.uint8)) > 0
    candidates = has_signal[~has_signal.all(axis=-1)]
    if not len(candidates):
        return True
    return maximum_filter1d(candidates, size=width, axis=-1).all()


def measure(raw, pitch, cut):
    if not measured(raw, pitch):
        return None
    planes = area_planes(raw)
    z = (np.arange(len(raw)) - len(raw) // 2) * pitch
    ix = np.abs(z) < 19.2 + 1e-5
    desired = np.array([-19.2, 0.0, 19.2])
    indices = np.interp(desired, z, np.arange(len(z)))
    low, high = np.floor(indices).astype(int), np.ceil(indices).astype(int)
    gap = (indices - low)[:, None, None].astype(np.float32)
    inputs = planes[low] * (1 - gap) + planes[high] * gap
    if inputs.std() < 0.1:
        return None
    slab = planes[ix]
    occupancies = [(slab > t).mean() for t in (cut - 10, cut, cut + 10)]
    center_occ = (slab[:, 9:15, 9:15] > cut).mean()
    return inputs, [*occupancies, center_occ, slab.mean(), slab.std(), slab.max()]


def cube_sites(cube, pitch, rng, count):
    side = round(192 / pitch)
    half_z = int(np.ceil(19.2 / pitch))
    for i in range(count):
        axis = i % 3
        data = np.moveaxis(cube, axis, 0)
        z, y, x = rng.integers((half_z, 0, 0), (256 - half_z, 257 - side, 257 - side))
        yield (
            (axis, z, y, x),
            data[z - half_z : z + half_z + 1, y : y + side, x : x + side],
        )


def calibration(base, blocks, pitch, rng):
    # Separate cache blocks for choosing the CT boundary, with no detector scores or ink labels.
    hist = np.zeros(256, np.int64)
    for block in blocks:
        for _, slab in cube_sites(volume_block(base, block), pitch, rng, 12):
            if measured(slab, pitch):
                data = area_planes(slab[::4])
                hist += np.bincount(
                    np.rint(data).astype(np.uint8).ravel(), minlength=256
                )
    cut = int(threshold_otsu(hist=(hist, np.arange(256))))
    return cut, hist


def cartesian(name, rng):
    base, pitch = SCANS[name]
    blocks = rng.permutation(blocks_at(base))
    cut, hist = calibration(base, blocks[:24], pitch, rng)
    rows, inputs, rejected = [], [], 0
    for block in blocks[24:168]:
        group = "/".join(map(str, block))
        for loc, slab in cube_sites(volume_block(base, block), pitch, rng, 18):
            observation = measure(slab, pitch, cut)
            if observation is None:
                rejected += 1
                continue
            image, stats = observation
            rows.append((group, ",".join(map(str, loc)), *stats))
            inputs.append(image)
    return (
        rows,
        inputs,
        {
            "threshold": cut,
            "histogram": hist.tolist(),
            "rejected": rejected,
            "evaluation_blocks": len(blocks[24:168]),
            "calibration_blocks": blocks[:24].tolist(),
        },
    )


def surface(cut, rng):
    # One nonoverlapping chart footprint per 256² cell. At the same XY take one surface
    # patch and one random normal displacement. Associate both with the same spatial block.
    volume = np.load(SURFACE, mmap_mode="r")
    records = {"mesh": ([], []), "off_mesh": ([], [])}
    for y0 in range(0, volume.shape[1] - 255, 256):
        for x0 in range(0, volume.shape[2] - 255, 256):
            y, x = np.array((y0, x0)) + rng.integers(0, 177, size=2)
            delta = rng.choice([-1, 1]) * rng.integers(18, 45)
            block = f"{y0 // 1024},{x0 // 1024}"
            for group, z in (("mesh", 54), ("off_mesh", 54 + delta)):
                raw = volume[z - 8 : z + 9, y : y + 80, x : x + 80]
                obs = measure(raw, 2.4, cut)
                if obs is not None:
                    image, stats = obs
                    records[group][0].append((block, f"{z},{y},{x}", *stats))
                    records[group][1].append(image)
    return records


def tangent_gaps(cut):
    # Keep the registered physical coordinate frame and move orthogonally away
    # from the mesh. Evaluate every accepted anchor without inspecting model scores.
    audit = json.loads(
        (ROOT / "outputs/foundation/paris_visible/registration.json").read_text()
    )
    chart = {
        r["site_id"]: r["region"]
        for r in json.loads((DATA / "candidate_coordinates.json").read_text())
    }
    volume = open_volume(catalogue()[COARSE], COARSE)
    volume.fetch = False
    xy = xy_axis(80)
    rows, images = [], []
    attempted = 0
    for entry in audit["rows"]:
        if entry["status"] != "accepted":
            continue
        sid = entry["site_id"]
        origin, axes = [
            np.asarray(entry[k]) for k in ("xyz_coarse", "tangent_frame_dyx")
        ]
        bounds = grid(origin, axes, [-116, 116], [-96, 96], [-288, 288]).reshape(-1, 3)
        local = LocalVolume(volume, bounds.min(0), bounds.max(0))
        coords = grid(origin, axes, SLAB_DEPTH, xy, xy)
        for dx, dz in itertools.product((-192, 0, 192), (-96, -48, 48, 96)):
            attempted += 1
            points = coords + (dx * axes[2] + dz * axes[0]) / 2.4
            if not local.valid(points).all():
                continue
            observation = measure(local.sample(points), 2.4, cut)
            if observation is not None:
                image, stats = observation
                rows.append((chart[sid], f"{sid},{dx},{dz}", *stats))
                images.append(image)
    print("raw tangent", len(rows), "of", attempted, flush=True)
    return rows, images


def reference():
    grades = json.loads(
        (ROOT / "outputs/foundation/paris_visible/reader_agreement.json").read_text()
    )
    key = {
        x["site_id"]: x["label"]
        for x in json.loads((DATA / "published_sites.json").read_text())
    }
    with np.load(DATA / "registered_patches.npz") as p:
        eligible, sites = p["valid"], p["site_ids"]
        shared = p["ct24"][eligible]
        images = np.stack([select_depths(shared[:, i], p["depth_um"]) for i in (0, 1)])
    return images, sites[eligible], key, grades["all_four_agreed_bare"]


def score(images, device):
    scaled = fixed3_input(np.asarray(images, np.float32))
    predictions = []
    for seed in SEEDS:
        folder = DEPTH / f"seed_{seed}"
        net = make_model("fixed3").to(device).eval()
        net.load_state_dict(
            torch.load(
                folder / "fixed3_19200.pt", map_location=device, weights_only=True
            )
        )
        with (
            torch.inference_mode(),
            np.load(folder / "readout_fixed3_19200.npz") as head,
        ):
            features = plane_features(net, scaled, "legacy_joint", device, 96)
            predictions.append(features @ head["site_weights"] + head["site_bias"])
    return np.stack(predictions, axis=1)


def rates(logits, groups):
    if len(logits) == 0:
        return {"n": 0}
    return {
        "n": len(logits),
        "spatial_blocks": len(set(groups)),
        "per_seed_calls": (logits >= 0).sum(0).tolist(),
        "both_call": int((logits >= 0).all(1).sum()),
        "either_calls": int((logits >= 0).any(1).sum()),
        "mean_of_seed_call_fractions": float((logits >= 0).mean()),
        "per_seed_sigmoid_quantiles": np.quantile(
            expit(logits), QUANTILES, axis=0
        ).T.tolist(),
        "per_seed_calls_at_075": (expit(logits) >= 0.75).sum(0).tolist(),
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    # Use the archived Paris reference run's CPU backend for identical decision margins.
    device = "cpu"
    samples, calibration_info = {}, {}
    for name, seed in (("coarse", 7041), ("fine", 7042)):
        rows, inputs, meta = cartesian(name, np.random.default_rng(seed))
        samples[name] = (rows, inputs)
        calibration_info[name] = meta
        print(name, len(rows), meta["threshold"], flush=True)
    samples.update(
        surface(calibration_info["coarse"]["threshold"], np.random.default_rng(7043))
    )
    print(
        "mesh and off-mesh",
        len(samples["mesh"][0]),
        len(samples["off_mesh"][0]),
        flush=True,
    )
    samples["raw_tangent_off_mesh"] = tangent_gaps(
        calibration_info["coarse"]["threshold"]
    )
    summary = {
        "calibration": calibration_info,
        "seeds": SEEDS,
        "score_quantiles": QUANTILES,
        "device": device,
        "sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for seed in SEEDS
            for p in (DEPTH / f"seed_{seed}").glob("*fixed3_19200.*")
        },
        "cohorts": {},
    }
    per_patch = {}
    for name, (rows, images) in samples.items():
        logits = score(images, device)
        stats = np.array([r[2:] for r in rows], float)
        group = np.array([r[0] for r in rows])
        masks = {
            "empty": stats[:, 1] == 0,
            "near_0_to_1pct": (stats[:, 1] > 0) & (stats[:, 1] <= 0.01),
            "near_1_to_5pct": (stats[:, 1] > 0.01) & (stats[:, 1] <= 0.05),
            "near_0_to_5pct": (stats[:, 1] > 0) & (stats[:, 1] <= 0.05),
            "strict_empty": stats[:, 0] == 0,
            "central_48um_empty": stats[:, 3] == 0,
            "material_gt_5pct": stats[:, 1] > 0.05,
        }
        summary["cohorts"][name] = {
            k: rates(logits[m], group[m]) for k, m in masks.items()
        }
        per_patch.update(
            {
                name + "_stats": stats,
                name + "_logits": logits,
                name + "_group": group,
                name + "_loc": np.array([r[1] for r in rows]),
            }
        )
    summary["constant_scores"] = expit(
        score(np.stack([np.full((3, 24, 24), v) for v in (0, 40, 120)]), device)
    ).tolist()
    images, sites, key, bare = reference()
    summary["references"] = {}
    for name, scan in zip(SCANS, images, strict=True):
        logits = score(scan, device)
        per_patch[name + "_registered_logits"] = logits
        masks = {
            "archived_positive": [key[s] == 1 for s in sites],
            "archived_negative": [key[s] == 0 for s in sites],
            "visually_bare_both_scans": np.isin(sites, bare),
        }
        summary["references"][name] = {
            k: rates(logits[m], sites[m]) for k, m in masks.items()
        }
    per_patch["registered_ids"] = sites
    with np.load(
        ROOT / "outputs/foundation/paris_visible/published/compare_scores.npz"
    ) as prior:
        index = {site: i for i, site in enumerate(sites)}
        pairs = np.array([[index[s] for s in row] for row in prior["sites"]])
        for dest, name in enumerate(SCANS):
            scores = per_patch[name + "_registered_logits"]
            observed = (scores[pairs[:, 0]] - scores[pairs[:, 1]]).T
            np.testing.assert_allclose(
                observed, prior[f"frozen_binned__-1_{dest}"], atol=1e-5, rtol=1e-5
            )
    np.savez_compressed(OUT / "scores.npz", **per_patch)
    (OUT / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
