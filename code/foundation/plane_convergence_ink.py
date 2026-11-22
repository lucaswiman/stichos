"""Separate CT objective information, donor readout transfer and local ink supervision."""

import argparse
import json

import numpy as np
import torch
from paris_empty import reference
from paris_visible_align import DATA
from paris_visible_compare import fixed3_input, match_pairs
from plane_angles import CACHE as ANGLE_CT
from plane_angles import OUT as ANGLE_OUT
from plane_convergence import OUT, SIZES, SOURCE
from plane_depth_probe import THIN, cohort, features
from plane_joint_report import grouped, tile_layout
from plane_probe import probe, score
from plane_scale_probe import load_net, transfer
from plane_scale_train import (
    equalized,
    model_for,
    relief_target,
    topology_target,
    write_json,
)
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from torch.nn import functional as F


def angle_inputs(group):
    with np.load(ANGLE_CT / f"{group}.npz") as z:
        raw, ids = z["images"][:, 0], z["ids"].tolist()
        assert z["valid"][:, 0].all()
    key = json.loads((ANGLE_OUT / f"{group}.json").read_text())
    labels = {r["site_id"]: r for r in key}
    pairs, blocks, _ = match_pairs(key, ids, np.ones(len(ids), bool))
    return (
        raw,
        pairs,
        blocks,
        np.array([labels[s]["label"] for s in ids]),
        np.array([labels[s]["region"] for s in ids]),
    )


@torch.inference_mode()
def encode(raw, net):
    result = []
    for a in np.array_split(raw, (len(raw) + 255) // 256):
        if net is not None:
            result.append(features(net, fixed3_input(a), "legacy_joint", "cuda", 96))
        else:
            # Evaluate the actual clean targets, without the encoder or its reconstruction error.
            raw_gpu = torch.from_numpy(np.ascontiguousarray(a)).cuda().float()
            scaled = torch.from_numpy(fixed3_input(a)).cuda()
            views = []
            for k in range(4):
                curv = topology_target(equalized(raw_gpu.rot90(k, (-2, -1))))
                relief = relief_target(scaled.rot90(k, (-2, -1)))
                f = F.avg_pool2d(torch.cat((curv, relief), 1), 2)
                views.append(
                    torch.cat(
                        [
                            f[:, :, 5:7, 5:7].mean((2, 3)),
                            f[:, :, 3:9, 3:9].mean((2, 3)),
                            f.mean((2, 3)),
                        ],
                        1,
                    )
                )
            result.append(torch.stack(views).mean(0).cpu().numpy())
    return np.concatenate(result)


def ranks(logits, pairs, blocks, historical=False):
    d = logits[..., pairs[:, 0]] - logits[..., pairs[:, 1]]
    wins = (d > 0) + 0.5 * (d == 0)
    keys = np.unique(blocks)
    means = np.array([wins[..., blocks == b].mean() for b in keys])
    return {
        "mean": grouped(means, tile_layout(keys))
        if historical
        else float(means.mean()),
        "blocks": dict(zip(keys, means.tolist(), strict=True)),
        "pairs": len(d.T),
    }


def study(tag, net, data, folder=OUT):
    standard, _, _, paris, _ = data
    x, _, y, owners = standard
    donor = (
        features(net, x, "fixed3", "cuda", 96)
        if net is not None
        else encode(x[:, THIN], net)
    )
    donor_head = probe(donor, y, owners)
    result = {
        "donors": {},
        "donor_solver_iterations": int(donor_head[1].n_iter_[0]),
        "assays": {},
    }
    for owner in np.unique(owners):
        held = owners == owner
        h = probe(donor[~held], y[~held], owners[~held])
        result["donors"][owner] = {
            "sites": int(held.sum()),
            "prevalence": float(y[held].mean()),
            "ap": average_precision_score(y[held], score(h, donor[held])),
            "iterations": int(h[1].n_iter_[0]),
        }
    result["donor_ap"] = np.mean([v["ap"] for v in result["donors"].values()])
    train, _, _, labels, regions = angle_inputs("new_regions")
    local_head = probe(encode(train, net), labels, regions)
    hold, hp, hb, _, _ = angle_inputs("holdout")
    reg, ids, _, _ = reference()
    key = json.loads((DATA / "published_sites.json").read_text())
    rp, rb, _ = match_pairs(key, ids.tolist(), np.ones(len(ids), bool))
    old_x, _, old_blocks = paris
    assays = {
        "holdout44": ([hold], hp, hb),
        "registered39": (reg, rp, rb),
        "historical861": (
            [old_x[:, THIN]],
            np.arange(len(old_x)).reshape(-1, 2),
            old_blocks,
        ),
    }
    for name, (images, pairs, groups) in assays.items():
        z = (
            [features(net, old_x, "fixed3", "cuda", 96)]
            if name == "historical861" and net is not None
            else [encode(scan, net) for scan in images]
        )
        donor_pred = np.stack([score(donor_head, v) for v in z])
        local_pred = np.stack([score(local_head, v) for v in z])
        record = {
            "donor": ranks(donor_pred, pairs, groups, name == "historical861"),
            "local": ranks(local_pred, pairs, groups, name == "historical861"),
            "readout_correlation": spearmanr(
                donor_pred.ravel(), local_pred.ravel()
            ).statistic,
        }
        if name == "registered39" and tag.endswith("_76800"):
            with np.load(SOURCE / f"scores_{tag.split('_')[0]}.npz") as ref:
                np.testing.assert_array_equal(ids, ref["registered_sites"])
                np.testing.assert_allclose(
                    donor_pred, ref["registered_logits"], atol=0.002
                )
        result["assays"][name] = record
    write_json(folder / f"ink_{tag}.json", result)
    print(
        tag,
        result["donor_ap"],
        {
            k: [r[h]["mean"] for h in ("donor", "local")]
            for k, r in result["assays"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("before", "after", "patient"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = cohort()
    if args.phase == "before":
        study("exact_targets", None, data)
        study("medium_random", model_for("medium").cuda().eval(), data)
        for size in SIZES:
            study(
                size + "_76800",
                load_net(size, SOURCE / f"{size}_76800.pt", "cuda"),
                data,
            )
    else:
        folder = OUT / "patient" if args.phase == "patient" else OUT
        stops = json.loads((folder / "continuation.json").read_text())["stops"]
        for size in SIZES:
            step = stops[size]
            net = load_net(size, folder / f"{size}_decay_{step}.pt", "cuda")
            study(size + "_plateau", net, data, folder)
            transfer(size + "_plateau", net, data, "cuda", folder)
