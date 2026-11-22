"""Compare the saved plane models with local CT averages on the original test protocols."""

import copy
import json

import numpy as np
import torch
from torch.nn import functional as F

from plane_conditional import fit, tile_values
from plane_joint import BATCH, OUT, batch, losses
from plane_joint_probe import material, wins
from plane_joint_report import OBJECTS, SEEDS, grouped, macro_comparison, tile_layout
from plane_probe import CACHE
from plane_ssl import ROOT, Bank, PlaneEncoder, equalized, init, relief_target, topology_target


def neighboring_mean(x):
    # The closest sampled voxels are the four in-plane neighbors. Depth spacing is twice lateral spacing.
    p = F.pad(x, (1, 1, 1, 1), mode="reflect")
    horizontal = p[:, :, 1:-1, :-2] + p[:, :, 1:-1, 2:]
    vertical = p[:, :, :-2, 1:-1] + p[:, :, 2:, 1:-1]
    return (horizontal + vertical) / 4


def texture_error(x, target):
    pred = (topology_target(equalized(x)), relief_target(x))
    return torch.stack([
        F.smooth_l1_loss(F.avg_pool2d(y, 2), t, beta=0.15)
        for y, t in zip(pred, target, strict=True)
    ])


def scalar_count(module):
    return sum(p.numel() for p in module.parameters())


@torch.inference_mode()
def ct_experiment():
    bank = Bank(ROOT / "data/plane_corpus", "all")
    bank.boundaries()
    models, nulls = {}, []
    for seed in SEEDS:
        net = PlaneEncoder().cuda().eval()
        net.relief_head = copy.deepcopy(net.head)
        folder = OUT / f"seed_{seed}"
        state = torch.load(folder / "last.pt", weights_only=False, map_location="cpu")
        assert state["step"] == 19200
        net.load_state_dict(state["nets"]["joint"])
        models[seed] = net
        nulls.append(json.loads((folder / "curve.json").read_text())["null"])
    sizes = dict(
        feature_extractor=scalar_count(net) - scalar_count(net.project) - 2 * scalar_count(net.head),
        jointly_trained=scalar_count(net) - scalar_count(net.project),
        transformer_blocks=scalar_count(net.blocks),
        all_declared=scalar_count(net),
    )
    null = np.mean(nulls, axis=0)

    # A stronger local smoother can keep some of the observed center voxel.
    # Select its mixing weight on training chunks, before any validation comparisons.
    torch.manual_seed(8196)
    rng = np.random.default_rng(8196)
    fractions = np.linspace(0, 1, 21).tolist()
    grid = []
    for _ in range(24):
        x, target = batch(bank, False, rng)
        mean = neighboring_mean(x)
        grid.append(torch.stack([texture_error(x.lerp(mean, f), target) for f in fractions]).cpu().numpy())
    best = fractions[int((np.mean(grid, axis=0) / null).mean(1).argmin())]

    panels = {}
    for panel in (73917, 58320, 90264):
        torch.manual_seed(panel)
        rng = np.random.default_rng(panel)
        rows = []
        for _ in range(12):
            x, target = batch(bank, True, rng)
            mean = neighboring_mean(x)
            rows.append(torch.stack([
                texture_error(mean, target),
                texture_error(x.lerp(mean, best), target),
                texture_error(x, target),
                *[losses(net, x, target, (0, 1)) for net in models.values()],
            ]).cpu().numpy())
        metrics = np.mean(rows, axis=0)
        metrics = np.vstack([metrics, metrics[-2:].mean(0)])
        names = ("four_neighbors", "center_plus_neighbors", "observed", "joint31", "joint79", "joint")
        panels[panel] = {
            key: dict(curvature=float(v[0]), relief=float(v[1]), normalized=float((v / null).mean()))
            for key, v in zip(names, metrics, strict=True)
        }

    # Also compare on the earlier, distinct task of predicting a fully hidden center plane.
    blind = PlaneEncoder().cuda().eval()
    ckpt = ROOT / "outputs/foundation/plane_ssl/sheetblind_all_31/encoder_9600.pt"
    blind.load_state_dict(torch.load(ckpt, weights_only=True))
    blind_panels = {}
    for panel in panels:
        torch.manual_seed(panel)
        rng = np.random.default_rng(panel)
        rows = []
        for _ in range(12):
            view = bank.batch(BATCH, True, rng)
            lo, hi = view[:, :1], view[:, 2:3]
            visible = torch.cat([lo, hi], 1)
            mu = visible.mean((1, 2, 3), keepdim=True)
            scale = visible.std((1, 2, 3), keepdim=True).clamp_min(1.0)
            src = (torch.cat([lo, (lo + hi) / 2, hi], 1) - mu) / scale
            target = F.avg_pool2d(((view[:, 1:2] - mu) / scale).clamp(-6, 6), 2)
            preds = (F.avg_pool2d(src[:, 1:2], 2), blind.head(blind.features(src))[:, :1])
            rows.append([F.smooth_l1_loss(y, target, beta=0.3).item() for y in preds])
        blind_panels[panel] = dict(zip(("two_flanking_planes", "sheetblind_model"), np.mean(rows, axis=0).tolist()))
    return dict(
        parameters=sizes,
        chosen_neighbor_fraction=best,
        null=null.tolist(),
        patches_per_panel=BATCH * 12,
        texture=panels,
        blind_plane=blind_panels,
    )


INK_MEANS = ("pooled_3x3x3", "per_plane_3x3", "raw_surface_9x9")


def ink_examples(folder, training):
    differences, tiles, groups = {key: [] for key in INK_MEANS}, [], []
    for p in sorted(folder.glob("PHerc*.npz")):
        with np.load(p) as d:
            ij, t = material(d, p, training)
            if not len(ij):
                continue
            # The annotated location in these registered patches is at index (12, 12).
            per_plane = d["x"][:, :3, 11:14, 11:14].mean((2, 3), dtype=np.float32)
            seg = p.stem.split("_")[1]
            raw = d["material"] if training else np.load(p.parent / f"{seg}_material.npy")
            values = (per_plane.mean(1, keepdims=True), per_plane, raw[:, :1])
            for name, v in zip(INK_MEANS, values, strict=True):
                differences[name].append(v[ij[:, 0]] - v[ij[:, 1]])
        tiles.extend(t)
        groups.extend([p.stem.split("_")[0]] * len(t))
    return {k: np.concatenate(v) for k, v in differences.items()}, np.array(tiles), np.array(groups)


def ink_experiment():
    features, t, g = ink_examples(CACHE / "conditional_donors", True)
    assert len(t) == 10896
    # Use the same pairwise readout and donor-only regularization selection as the transformer.
    weights = {}
    for name, f in features.items():
        cv = {}
        for c in (0.001, 0.01, 0.1, 1.0):
            folds = []
            for donor in np.unique(g):
                train = g != donor
                beta = fit(f[train], g[train], t[train], c)
                folds.append(tile_values(f[~train] @ beta > 0, t[~train])[1].mean())
            cv[c] = np.mean(folds)
        weights[name] = fit(f, g, t, max(cv, key=cv.get))
    specimens, rows = [], {}
    for obj in OBJECTS:
        folder = CACHE / ("confirmation_0139" if obj == "PHerc0139" else obj)
        test, tiles, _ = ink_examples(folder, False)
        keys = sorted(set(tiles))
        groups = tile_layout(keys)
        scores = {"chance": np.full(len(keys), 0.5)}
        for name, f in test.items():
            result = wins(f @ weights[name], tiles)
            scores[name] = np.array([result[k] for k in keys])
        joint = []
        for seed in SEEDS:
            run = json.loads((OUT / f"seed_{seed}/ink_joint_19200.json").read_text())
            rec = run["specimens"][obj]["material"]
            assert sorted(rec["tiles"]) == keys and rec["pairs"] == len(tiles)
            joint.append([rec["tiles"][k] for k in keys])
        scores["joint"] = np.mean(joint, axis=0)
        specimens.append((groups, scores))
        rows[obj] = dict(pairs=len(tiles), scores={k: grouped(v, groups) for k, v in scores.items()})
    return dict(
        donor_pairs=len(t),
        specimens=rows,
        macro=macro_comparison(specimens, ("chance", *INK_MEANS, "joint")),
    )


if __name__ == "__main__":
    init(31)
    result = ct_experiment()
    result["ink"] = ink_experiment()
    (OUT / "neighbor_baseline.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
