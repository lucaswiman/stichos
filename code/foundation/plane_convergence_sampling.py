"""Change only point versus area sampling at the same physical centers in raw Paris CT."""

import json

import numpy as np
from paris_visible_align import (
    COARSE,
    FINE,
    LocalVolume,
    area_bin,
    catalogue,
    open_volume,
    xy_axis,
)
from paris_visible_compare import match_pairs
from plane_angles import CACHE, DEPTH, jobs
from plane_angles import OUT as ANGLES
from plane_convergence import OUT, SIZES, SOURCE
from plane_convergence_ink import angle_inputs, encode, ranks
from plane_scale_probe import load_net
from plane_scale_train import write_json


def compare():
    selectors = jobs()
    groups = {s: selectors[s] for s in ("coarse", "fine")}
    for group in ("new_regions", "holdout"):
        rows = json.loads((ANGLES / f"{group}.json").read_text())
        groups[group] = [
            (r["site_id"], r["xyz_coarse"], np.asarray(r["tangent_frame_dyx"]) / 2.4)
            for r in rows
        ]
    acquisitions = {k: open_volume(catalogue()[k], k) for k in (COARSE, FINE)}
    for v in acquisitions.values():
        v.fetch = False
    key = json.loads(
        (ANGLES.parents[2] / "data/paris_visible/published_sites.json").read_text()
    )
    output = {}
    for group, centers in groups.items():
        acq = FINE if group == "fine" else COARSE
        side = 170 if acq == FINE else 80

        def coordinates(n):
            return np.stack(
                np.meshgrid(DEPTH, xy_axis(n), xy_axis(n), indexing="ij"), -1
            )

        fine, sparse = coordinates(side), coordinates(24)
        points, binned, ids = [], [], []
        for sid, center, axes in centers:
            a, p = fine @ axes + center, sparse @ axes + center
            local = LocalVolume(acquisitions[acq], a.min((0, 1, 2)), a.max((0, 1, 2)))
            if not local.present.all() and not (
                local.valid(p).all() and local.valid(a).all()
            ):
                raise ValueError(f"Missing source coverage at {sid}")
            points.append(local.sample(p))
            binned.append(area_bin(local.sample(a)))
            ids.append(sid)
        points, binned = np.stack(points), np.stack(binned)
        with np.load(CACHE / f"{group}.npz") as cache:
            np.testing.assert_array_equal(cache["ids"], ids)
            np.testing.assert_allclose(binned, cache["images"][:, 0], atol=0.012)
        if group in ("coarse", "fine"):
            pairs, blocks, _ = match_pairs(key, ids, np.ones(len(ids), bool))
        else:
            _, pairs, blocks, _, _ = angle_inputs(group)
        output[group] = {}
        for size in SIZES:
            net = load_net(size, SOURCE / f"{size}_76800.pt", "cuda")
            with np.load(SOURCE / f"readout_{size}.npz") as head:
                scores = [
                    encode(x, net) @ head["site_weights"] + head["site_bias"]
                    for x in (binned, points)
                ]
            output[group][size] = dict(
                zip(
                    ("area", "point"),
                    (ranks(v, pairs, blocks) for v in scores),
                    strict=True,
                )
            )
        print(
            group,
            {
                k: [v[h]["mean"] for h in ("area", "point")]
                for k, v in output[group].items()
            },
            flush=True,
        )
    write_json(OUT / "sampling.json", output)


if __name__ == "__main__":
    compare()
