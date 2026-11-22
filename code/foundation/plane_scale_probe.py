"""Select model size on donor-only ink labels, then test frozen encoders on rolled CT."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ct_cubes import save_npz
from paris_empty import OUT as EMPTY
from paris_empty import cartesian, reference, surface, tangent_gaps
from paris_visible_compare import DATA as PARIS
from paris_visible_compare import fixed3_input, match_pairs, sha256
from plane_depth_corpus import Bank
from plane_depth_probe import OBJECTS, cohort, donor_sites, evaluate, features, paris4
from plane_depth_train import OUT as OLD
from plane_depth_train import losses
from plane_joint_report import grouped, tile_layout
from plane_probe import probe, score
from plane_scale_train import (
    BANK,
    BATCH,
    OUT,
    ROOT,
    SIZES,
    batch,
    init,
    model_for,
    write_json,
)
from sklearn.metrics import average_precision_score

GAPS = ROOT / "data/plane_scale_gap_inputs.npz"


def prepare_gaps():
    source = EMPTY / "scores.npz"
    known = json.loads((EMPTY / "results.json").read_text())["calibration"]
    with np.load(source) as archived:
        result = {}

        def keep(name, records):
            rows, inputs = records
            loc = np.array([r[1] for r in rows])
            if not np.array_equal(loc, archived[name + "_loc"]):
                raise ValueError(f"{name} gap coordinates changed")
            np.testing.assert_allclose(
                [r[2:] for r in rows], archived[name + "_stats"], rtol=1e-6
            )
            result[name] = np.stack(inputs)

        for name, seed in (("coarse", 7041), ("fine", 7042)):
            rows, images, meta = cartesian(name, np.random.default_rng(seed))
            if meta["threshold"] != known[name]["threshold"]:
                raise ValueError("Material threshold changed")
            keep(name, (rows, images))
        threshold = known["coarse"]["threshold"]
        for name, rec in surface(threshold, np.random.default_rng(7043)).items():
            keep(name, rec)
        keep("raw_tangent_off_mesh", tangent_gaps(threshold))
    save_npz(GAPS, **result, reference_sha256=sha256(source))


def load_net(size, checkpoint, device):
    net = model_for(size)
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return net.to(device).eval()


@torch.inference_mode()
def reference_loss():
    bank = Bank(BANK)
    bank.fixed = torch.tensor([-19.2, 0.0, 19.2], device=bank.device)
    init(73917)
    rng = np.random.default_rng(73917)
    valid = [batch(bank, True, rng, BATCH) for _ in range(24)]
    result = {}
    for name, path in (
        ("fresh_small_400", OUT / "small_400.pt"),
        ("old_seed31", OLD / "seed_31/fixed3_19200.pt"),
        ("old_seed79", OLD / "seed_79/fixed3_19200.pt"),
    ):
        net = load_net(
            "small", path, "cuda"
        ).train()  # Match the training run's zero-dropout validation path.
        result[name] = (
            torch.stack([losses(net, x, targets) for x, targets in valid])
            .mean(0)
            .tolist()
        )
    history = json.loads((OUT / "curve.json").read_text())["history"]
    row = next(r for r in history if r["step"] == 400)
    np.testing.assert_allclose(
        result["fresh_small_400"], row["validation"]["small"], rtol=1e-4, atol=1e-6
    )
    write_json(OUT / "reference_loss.json", result)


def donor_check(net, standard, device):
    x, _, y, owners = standard
    f = features(net, x, "fixed3", device, 96)
    ap = {}
    for held in np.unique(owners):
        test = owners == held
        model = probe(f[~test], y[~test], owners[~test])
        ap[str(held)] = float(average_precision_score(y[test], score(model, f[test])))
    return {"donor_ap": ap, "macro_ap": float(np.mean(list(ap.values())))}


def random_controls(device):
    # Repeat the unexpected 39-pair result with the same donor fitting rule and no CT pretraining.
    (x, _, y, owners), _, _ = donor_sites()
    images, sites, _, _ = reference()
    pairs, regions, _ = match_pairs(
        json.loads((PARIS / "published_sites.json").read_text()),
        sites.tolist(),
        np.ones(len(sites), bool),
    )
    historical, _ = paris4()
    raw, _, tiles = historical
    result = {}
    for seed in (0, 1, 2, 3, 4, 31, 79):
        net = model_for("medium", seed).to(device).eval()
        fitted = probe(features(net, x, "fixed3", device, 96), y, owners)
        scores = np.stack(
            [
                score(
                    fitted, features(net, fixed3_input(im), "legacy_joint", device, 96)
                )
                for im in images
            ]
        )
        delta = scores[:, pairs[:, 0]] - scores[:, pairs[:, 1]]
        old = score(fitted, features(net, raw, "fixed3", device, 96)).reshape(-1, 2)
        wins = margin_result(old[:, 0] - old[:, 1], tiles)["by_region"]
        result[seed] = {
            "registered": margin_result(delta, regions),
            "historical": grouped(
                np.array(list(wins.values())), tile_layout(list(wins))
            ),
        }
        print("untrained", seed, result[seed]["registered"]["mean"], flush=True)
    write_json(OUT / "random_repeats.json", result)


def select(folder, device, budgets, names=SIZES):
    standard, _, _ = donor_sites()
    rows = {}
    for name in names:
        for budget in budgets:
            tag = f"{name}_{budget}"
            ck = folder / f"{tag}.pt"
            dest = folder / f"donor_{tag}.json"
            if dest.exists():
                row = json.loads(dest.read_text())
                if row["sha256"] != sha256(ck):
                    raise ValueError(f"{tag} changed after evaluation")
            else:
                row = donor_check(load_net(name, ck, device), standard, device)
                row["sha256"] = sha256(ck)
                write_json(dest, row)
            rows[tag] = row
            print("donor", tag, row["macro_ap"], flush=True)
    return rows


def margin_result(delta, groups):
    wins = (delta > 0) + 0.5 * (delta == 0)
    by_region = {r: float(wins[..., groups == r].mean()) for r in np.unique(groups)}
    return {"by_region": by_region, "mean": float(np.mean(list(by_region.values())))}


def transfer(name, net, sets, device, folder):
    standard, strict, tests, paris, counts = sets

    def encode(x, old):
        if net is None:
            # Existing baseline is the per-plane mean after shared patch normalization.
            return old[:, :3, 11:14, 11:14].mean((2, 3), dtype=np.float32)
        return features(net, x, "fixed3", device, 96)

    result, head = evaluate(encode, standard, strict, tests, paris)
    save_npz(folder / f"readout_{name}.npz", **head)

    def logits(raw):
        x = fixed3_input(raw)
        f = (
            x[:, :, 11:14, 11:14].mean((2, 3))
            if net is None
            else features(net, x, "legacy_joint", device, 96)
        )
        return f @ head["site_weights"] + head["site_bias"]

    images, sites, key, bare = reference()
    pairs, regions, _ = match_pairs(
        json.loads((PARIS / "published_sites.json").read_text()),
        sites.tolist(),
        np.ones(len(sites), bool),
    )
    values = np.stack([logits(scan) for scan in images])
    margins = values[:, pairs[:, 0]] - values[:, pairs[:, 1]]
    result["registered"] = margin_result(margins, regions)
    result["registered"]["pairs"] = len(pairs)
    labels = np.array([key[s] for s in sites])
    for label, mask in (
        ("archived_positive", labels == 1),
        ("archived_negative", labels == 0),
        ("visually_bare", np.isin(sites, bare)),
    ):
        result["registered"][label] = {
            "n_each_scan": int(mask.sum()),
            "calls": (values[:, mask] >= 0).sum(1).tolist(),
        }
    result["cohort"] = counts
    scores = {
        "registered_margins": margins,
        "registered_region": regions,
        "registered_logits": values,
        "registered_sites": sites,
    }
    result["gaps"] = {}
    with np.load(GAPS) as controls, np.load(EMPTY / "scores.npz") as archive:
        if controls["reference_sha256"].item() != sha256(EMPTY / "scores.npz"):
            raise ValueError("Archived empty benchmark changed")
        for src in ("coarse", "fine", "mesh", "off_mesh", "raw_tangent_off_mesh"):
            scores[src] = logits(controls[src])
            occ = archive[src + "_stats"][:, 1]
            result["gaps"][src] = {}
            for k, mask in (
                ("empty", occ == 0),
                ("near_empty", (occ > 0) & (occ <= 0.05)),
            ):
                result["gaps"][src][k] = {
                    "n": int(mask.sum()),
                    "calls": int((scores[src][mask] >= 0).sum()),
                }
    for obj, rec in result["specimens"].items():
        keys = ("hard",) if obj == "Paris4" else ("material", "histogram")
        for kind in keys:
            table = rec[kind]["tiles"]
            rec[kind]["mean"] = grouped(
                np.array(list(table.values())), tile_layout(list(table))
            )
    result["material_macro"] = float(
        np.mean([result["specimens"][o]["material"]["mean"] for o in OBJECTS])
    )
    save_npz(folder / f"scores_{name}.npz", **scores)
    write_json(folder / f"transfer_{name}.json", result)
    print(
        "transfer",
        name,
        result["registered"]["mean"],
        result["material_macro"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare-gaps", action="store_true")
    p.add_argument("--reference-loss", action="store_true")
    p.add_argument("--random-controls", action="store_true")
    p.add_argument("--donor-only", nargs="+")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--length-study", action="store_true")
    args = p.parse_args()
    if args.random_controls:
        random_controls(args.device)
        return
    if args.reference_loss:
        reference_loss()
        return
    if args.prepare_gaps:
        prepare_gaps()
        return
    if args.donor_only:
        select(args.out, args.device, args.donor_only)
        return
    final = json.loads((args.out / "config.json").read_text())["steps"]
    if args.length_study:
        sizes = json.loads((args.out / "config.json").read_text())["sizes"]
        select(args.out, args.device, [str(final)], sizes)
        sets = cohort()
        for size in sizes:
            ck = args.out / f"{size}_{final}.pt"
            transfer(size, load_net(size, ck, args.device), sets, args.device, args.out)
        return
    dev = select(args.out, args.device, ["timed", "14400", str(final)])
    winner = max(SIZES, key=lambda k: dev[f"{k}_{final}"]["macro_ap"])
    write_json(
        args.out / "selection.json",
        {"size": winner, "budget": final, "donor_scores": dev},
    )
    sets = cohort()
    # One archived seed provides a like-for-like reference for the single new seed.
    jobs = [("old_small", "small", OLD / "seed_31/fixed3_19200.pt")]
    jobs += [(k, k, args.out / f"{k}_{final}.pt") for k in SIZES]
    for size in dict.fromkeys(("medium", winner)):
        jobs.append((f"{size}_matched_tokens", size, args.out / f"{size}_14400.pt"))
    for tag, size, checkpoint in jobs:
        transfer(
            tag, load_net(size, checkpoint, args.device), sets, args.device, args.out
        )
    for size in dict.fromkeys(("medium", winner)):
        transfer(
            f"{size}_random",
            model_for(size).to(args.device).eval(),
            sets,
            args.device,
            args.out,
        )
    transfer("three_means", None, sets, args.device, args.out)


if __name__ == "__main__":
    main()
