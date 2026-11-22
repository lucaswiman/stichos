"""Score independently drawn orientations at each physical CT site."""

import hashlib
import json

import numpy as np
import torch
from paris_visible_align import COARSE
from paris_visible_compare import fixed3_input
from plane_angles import GAPS, NativeSampler, jobs, orientations
from plane_angles import OUT as PREVIOUS
from plane_depth_probe import features
from plane_scale_probe import load_net
from scipy.spatial.transform import Rotation

OUT = PREVIOUS.parent / "plane_footprint"
TRAIN = PREVIOUS.parent / "plane_convergence/patient"
SEEDS = (71437, 39293, 95287)
VIEWS = 12
POLICIES = ("near_tangent", "unrestricted")


def frames_for(key):
    seq = [np.eye(3)[None]]
    identity = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    for policy in range(len(POLICIES)):
        for seed in SEEDS:
            rng = np.random.default_rng([seed, policy, identity])
            if policy == 1:
                seq.append(
                    Rotation.random(VIEWS, random_state=rng)
                    .as_matrix()
                    .transpose(0, 2, 1)
                )
                continue
            tilt = np.arccos(rng.uniform(np.cos(np.deg2rad(30)), 1, VIEWS))
            bearing, roll = rng.uniform(0, 2 * np.pi, (2, VIEWS))
            hinge = np.stack((np.zeros(VIEWS), np.cos(bearing), np.sin(bearing)), 1)
            tipped = Rotation.from_rotvec(hinge * tilt[:, None]).as_matrix()
            spun = Rotation.from_rotvec(np.eye(3)[0] * roll[:, None]).as_matrix()
            seq.append((tipped @ spun).transpose(0, 2, 1))
    return np.concatenate(seq)


def sites():
    rows = []
    for group in ("new_regions", "holdout", "holdout_gap"):
        name = "holdout_gap_sites" if group == "holdout_gap" else group
        for row in json.loads((PREVIOUS / f"{name}.json").read_text()):
            rows.append({**row, "group": group})
    with np.load(GAPS) as z:
        lookup = dict(
            zip(
                z["raw_tangent_off_mesh_loc"],
                z["raw_tangent_off_mesh_stats"][:, 1],
                strict=True,
            )
        )
    for sid, center, axes in jobs()["gap"]:
        rows.append(
            {
                "site_id": str(sid),
                "group": "old_gap",
                "occupancy": float(lookup[sid]),
                "xyz_coarse": center.tolist(),
                "tangent_frame_dyx": (2.4 * axes).tolist(),
            }
        )
    return rows


def key(r):
    return f"{r['group']}/{r['site_id']}"


def frame_banks(row):
    return np.concatenate([orientations(), frames_for(key(row))[1:]])


def score():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sampler = NativeSampler(COARSE, 80)
    models = {}
    for size in ("medium", "large"):
        net = load_net(size, TRAIN / f"{size}_decay_100800.pt", "cuda")
        with np.load(TRAIN / f"readout_{size}_plateau.npz") as h:
            models[size] = net, h["site_weights"], h["site_bias"]
    torch.set_float32_matmul_precision("highest")
    rows = sites()
    values = {k: [] for k in models}
    coverage = []
    for i, row in enumerate(rows):
        frames = frames_for(key(row))
        raw, valid = sampler.sample(
            row["xyz_coarse"], np.array(row["tangent_frame_dyx"]) / 2.4, frames
        )
        coverage.append(valid)
        x = fixed3_input(raw)
        for size, (net, weights, bias) in models.items():
            values[size].append(
                features(net, x, "legacy_joint", "cuda", 96) @ weights + bias
            )
        if (i + 1) % 100 == 0:
            print("scored", i + 1, flush=True)
    np.savez_compressed(
        OUT / "random_views.npz",
        ids=[key(r) for r in rows],
        valid=coverage,
        frames=[frames_for(key(r)) for r in rows],
        **values,
    )


if __name__ == "__main__":
    score()
