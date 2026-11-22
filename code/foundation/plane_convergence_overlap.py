"""Measure physical separation of historical Paris pairs from the local readout's training sites."""

import json

import numpy as np
import requests
import tifffile
from paris_visible_align import COARSE, ROOT
from plane_angles import OUT as ANGLES
from plane_convergence import OUT
from plane_depth_probe import CACHE, stack
from plane_depth_sites import paris_rows
from plane_scale_train import write_json
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def geometry(segment, metadata):
    candidates = [
        d["origins"][0]["path"]
        for d in metadata["data"]
        if d["type"] == "tifxyz-transformed"
        and f"-on-{COARSE}-" in d["origins"][0]["path"]
    ]
    (base,) = candidates
    local = ROOT / "data/plane_convergence_mesh" / segment
    local.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        path = local / name
        if not path.exists():
            response = requests.get(
                "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
                + base
                + name,
                timeout=90,
            )
            response.raise_for_status()
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(response.content)
            tmp.replace(path)
    scale = np.array(json.loads((local / "meta.json").read_text())["scale"])[::-1]
    xyz = np.stack([tifffile.imread(local / f"{s}.tif") for s in "xyz"], axis=0)
    return xyz, scale, base


def run():
    centers = [
        r["xyz_coarse"] for r in json.loads((ANGLES / "new_regions.json").read_text())
    ]
    tree = cKDTree(centers)
    metadata = json.loads(
        (ROOT / "data/oda_metadata_20261119/metadata.json").read_text()
    )["samples"]["PHercParis4"]["segments"]
    geometries, result = {}, {}
    for row in paris_rows():
        segment, tile = row["segment"], row["tile"]
        if segment not in geometries:
            geometries[segment] = geometry(segment, metadata[segment])
        xyz, scale, _ = geometries[segment]
        path = CACHE / "paris_crackle" / f"{tile}.npz"
        with np.load(path) as d:
            eligible = d["known"].reshape(3, -1, 2)[0].all(1)
        coords = np.array(row["pairs"])[eligible][:, [0, 2]]
        _, valid = stack(path, 2 * len(coords))
        coords = coords[valid.reshape(-1, 2).all(1)]
        if not len(coords):
            continue
        yx = np.array(row["origin_yx"]) + coords.reshape(-1, 2)
        uv = ((yx + 0.5) * 4 - 0.5) * scale
        valid_mesh = (
            map_coordinates(
                (xyz > 0).all(0).astype(np.float32), uv.T, order=1, mode="constant"
            )
            > 0.99999
        )
        sites = np.stack([map_coordinates(axis, uv.T, order=1) for axis in xyz], 1)
        dist = tree.query(sites)[0] * 2.4
        result["Paris4_" + tile] = {
            "pairs": len(coords),
            "mesh_valid": int(valid_mesh.sum()),
            "sites": len(yx),
            "min_um": float(dist[valid_mesh].min()) if valid_mesh.any() else None,
        }
    assert sum(v["pairs"] for v in result.values()) == 861
    print(
        "mesh sites",
        sum(r["mesh_valid"] for r in result.values()),
        "of",
        2 * 861,
        flush=True,
    )
    write_json(
        OUT / "historical_separation.json",
        {"tiles": result, "source": {k: v[2] for k, v in geometries.items()}},
    )


if __name__ == "__main__":
    run()
