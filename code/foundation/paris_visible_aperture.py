"""Compare disjoint, equally sized views of the center and surrounding papyrus."""

import itertools
import json

import numpy as np
import torch
from paris_visible_compare import (
    DATA,
    OUT,
    descriptors,
    fit_local,
    match_pairs,
    select_depths,
)


def summarize(scores, blocks):
    # Inputs are views by directions by pairs. A pair and its repeated scans stay together.
    wins = (scores > 0).astype(float) + 0.5 * (scores == 0)
    return np.array(
        [wins[..., blocks == region].mean() for region in np.unique(blocks)]
    )


def contrast(a, b, draws):
    diff = a - b
    signs = np.array(list(itertools.product((-1, 1), repeat=len(diff))))
    return {
        "difference": float(diff.mean()),
        "region_bootstrap_95": np.quantile(
            diff[draws].mean(1), [0.025, 0.975]
        ).tolist(),
        "paired_region_sign_flip_two_sided": float(
            (np.abs((signs * diff).mean(1)) >= abs(diff.mean()) - 1e-12).mean()
        ),
    }


def main():
    torch.set_num_threads(2)
    with np.load(DATA / "registered_patches.npz") as src:
        ids = src["site_ids"]
        packed = src["ct24"]
        depths = src["native_depth_coarse_um"]
        valid = src["valid"]
    reference = json.loads((DATA / "published_sites.json").read_text())
    pairs, blocks, _ = match_pairs(reference, list(ids), valid)
    used, remap = np.unique(pairs, return_inverse=True)
    pairs = remap.reshape(-1, 2)
    scans = [select_depths(packed[used, i], depths) for i in range(2)]
    starts = {
        "center": (8, 8),
        "nw": (0, 0),
        "ne": (0, 16),
        "sw": (16, 0),
        "se": (16, 16),
    }
    margins = {}
    for name, (y, x) in starts.items():
        # Crop before normalizing, differentiating or pooling. Corner features cannot see the center.
        features = [descriptors(ct[..., y : y + 8, x : x + 8], 8.0)[1] for ct in scans]
        scores = fit_local(features, pairs, blocks, use_svm=True)
        margins[name] = np.stack([scores[0, 1], scores[1, 0]])
    groups = np.unique(blocks)
    draws = np.random.default_rng(11873).integers(
        len(groups), size=(10000, len(groups))
    )
    center = summarize(margins["center"], blocks)
    corners = summarize(
        np.stack([margins[k] for k in ("nw", "ne", "sw", "se")]), blocks
    )
    with np.load(OUT / "published/compare_scores.npz") as scores:
        if not np.array_equal(scores["sites"], ids[used][pairs]):
            raise ValueError("Full-field results use a different pair ordering")
        means = {
            name: summarize(
                np.stack([scores[f"{name}__{i}_{1 - i}"] for i in (0, 1)]), blocks
            )
            for name in ("supervised_binned", "pretrained_binned", "random_binned")
        }
    results = {
        "reference": "Archived Paris surface marks",
        "registered_pairs": len(pairs),
        "crop_width_um": 64,
        "corner_center_offset_um": 64 * 2**0.5,
        "regions": groups.tolist(),
        "center_region_wins": center.tolist(),
        "mean_corner_region_wins": corners.tolist(),
        "individual_corner_mean_wins": {
            name: float(summarize(margins[name], blocks).mean())
            for name in starts
            if name != "center"
        },
        "full_field": float(means["supervised_binned"].mean()),
        "center_mean": float(center.mean()),
        "corner_mean": float(corners.mean()),
        "center_minus_corners": contrast(center, corners, draws),
        "full_minus_center": contrast(means["supervised_binned"], center, draws),
        "pretrained_minus_random": contrast(
            means["pretrained_binned"], means["random_binned"], draws
        ),
    }
    (OUT / "aperture.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
