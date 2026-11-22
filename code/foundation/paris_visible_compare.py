"""Region-held-out ink versus grooved bare ranking across Paris 4 acquisitions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from plane_depth_probe import features as plane_features
from plane_depth_train import OUT as DEPTH
from plane_depth_train import make_model, normalize_depth
from plane_ssl import init

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/paris_visible"
OUT = ROOT / "outputs/foundation/paris_visible"
SEEDS = (31, 79)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fixed3_input(x, natively_sampled=False):
    if natively_sampled:
        side = x.shape[-1]
        coords = (np.arange(24) - 11.5) * (side / 24) + (side - 1) / 2
        y, x_coord = np.meshgrid(coords, coords, indexing="ij")
        x = np.stack([
            np.stack([map_coordinates(plane.astype(np.float32), [y, x_coord], order=1) for plane in item])
            for item in x
        ])
    return normalize_depth(torch.from_numpy(x).float()).numpy()


def descriptors(x, pitch):
    """Rotation-robust site descriptors and aligned spatial detail for the local SVM."""
    x = normalize_depth(torch.from_numpy(x).float()).numpy()
    y, dx = [v / pitch for v in np.gradient(x, axis=(-2, -1))]
    gradient = np.hypot(y, dx)
    broad = gaussian_filter(x, (0, 0, 12 / pitch, 12 / pitch))
    fine = gaussian_filter(x, (0, 0, 4 / pitch, 4 / pitch))
    residue = x - fine
    band = fine - broad
    fields = (x, gradient, np.abs(residue), np.abs(band))
    texture = []
    xy = np.abs((np.arange(x.shape[-1]) + 0.5 - x.shape[-1] / 2) * pitch)
    for radius in (24, 48, 96):
        keep = (xy[:, None] < radius) & (xy[None, :] < radius)
        for field in fields:
            values = field[..., keep]
            texture.extend((values.mean(-1), values.std(-1)))
            texture.extend(np.quantile(values, [0.1, 0.5, 0.9], axis=-1))
        profile = (x[:, 0] + x[:, 2]) / 2 - x[:, 1]
        texture.extend((profile[:, keep].mean(-1)[:, None], profile[:, keep].std(-1)[:, None]))
    texture = np.concatenate(texture, axis=1)
    spatial = []
    # Fractional pixel coverage gives eight exactly matched 24 µm cells per axis.
    side = x.shape[-1]
    low = np.arange(8)[:, None] * side / 8
    high = low + side / 8
    pixel = np.arange(side)[None, :]
    coverage = np.maximum(0, np.minimum(high, pixel + 1) - np.maximum(low, pixel))
    coverage /= coverage.sum(axis=1, keepdims=True)
    coverage = coverage.astype(np.float32)
    for field in fields:
        spatial.append(((coverage @ field) @ coverage.T).reshape(len(x), -1))
    return texture, np.concatenate([texture, *spatial], axis=1)


def match_pairs(reference, site_ids, valid):
    index = {key: i for i, key in enumerate(site_ids)}
    groups = {}
    used = set()
    for row in reference:
        key = str(row["site_id"])
        if key in used:
            raise ValueError(f"Repeated site ID in reference: {key}")
        used.add(key)
        groups.setdefault(row["pair"], []).append(row)
    pairs, blocks, excluded = [], [], []
    for pair, rows in groups.items():
        if len(rows) != 2 or {row["label"] for row in rows} != {0, 1}:
            raise ValueError(f"Need one ink and one grooved-bare site in pair {pair}")
        if rows[0]["region"] != rows[1]["region"]:
            raise ValueError(f"Pair {pair} crosses regions")
        ordered = sorted(rows, key=lambda row: -row["label"])
        ids = [str(row["site_id"]) for row in ordered]
        if all(key in index and valid[index[key]] for key in ids):
            pairs.append([index[key] for key in ids])
            blocks.append(rows[0]["region"])
        else:
            excluded.append({"pair": pair, "unregistered": [
                key for key in ids if key not in index or not valid[index[key]]
            ]})
    if not pairs:
        raise ValueError("No valid within-region ink versus grooved-bare pairs")
    return np.asarray(pairs), np.asarray(blocks), excluded


def fit_local(arrays, pairs, blocks, use_svm=False, target_arrays=None, held_regions=None):
    """Return out-of-region pair margins, keyed by (train acquisition, test acquisition)."""
    result = {(src, dst): np.full(len(pairs), np.nan) for src in range(2) for dst in range(2)}
    if len(np.unique(blocks)) < 2:
        return {}
    if target_arrays is None:
        target_arrays = arrays
    for held in np.unique(blocks) if held_regions is None else held_regions:
        test = blocks == held
        train = ~test
        train_blocks = blocks[train]
        _, inverse, counts = np.unique(train_blocks, return_inverse=True, return_counts=True)
        weight = np.repeat(1 / counts[inverse], 2)
        weight *= len(weight) / weight.sum()
        labels = np.tile([1, 0], int(train.sum()))
        for src in range(2):
            observed = arrays[src][pairs[train].ravel()]
            scaler = StandardScaler().fit(observed, sample_weight=weight)
            if use_svm:
                detector = SVC(C=1.0, gamma="scale")
            else:
                detector = LogisticRegression(C=0.01, max_iter=600)
            detector.fit(scaler.transform(observed), labels, sample_weight=weight)
            for dst in range(2):
                samples = scaler.transform(target_arrays[dst][pairs[test].ravel()])
                margins = detector.decision_function(samples).reshape(-1, 2)
                result[src, dst][test] = margins[:, 0] - margins[:, 1]
    return result


def frozen_encodings(grids, device):
    frozen, pretrained, random, assets = {}, {}, {}, {}
    for seed in SEEDS:
        run = DEPTH / f"seed_{seed}"
        weights = run / "fixed3_19200.pt"
        readout = run / "readout_fixed3_19200.npz"
        assets[str(seed)] = {p.name: sha256(p) for p in (weights, readout)}
        init(seed)
        model = make_model("fixed3").to(device).eval()

        def encode():
            return {
                grid: np.stack([plane_features(model, acquisition, "legacy_joint", device, 128)
                                for acquisition in inputs])
                for grid, inputs in grids.items()
            }

        random[seed] = encode()
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        pretrained[seed] = encode()
        with np.load(readout, allow_pickle=False) as loaded:
            frozen[seed] = {
                grid: inputs @ loaded["site_weights"] + loaded["site_bias"]
                for grid, inputs in pretrained[seed].items()
            }
    return frozen, pretrained, random, assets


def report(margins, blocks, acquisitions):
    regions = np.unique(blocks)
    rng = np.random.default_rng(11873)
    draws = rng.integers(len(regions), size=(10000, len(regions)))

    def wins(values):
        a = np.array(values)
        return (a > 0) + 0.5 * (a == 0)

    def summary(values):
        return {
            "mean": float(values.mean()),
            "ci95": np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            "by_region": dict(zip(regions.tolist(), values.tolist(), strict=True)),
        }

    by_method, crossscan = {}, {}
    for method, directions in margins.items():
        result = {}
        vectors = {}
        for (src, dst), values in sorted(directions.items()):
            hit = wins(values)
            # Average matched-pair wins by seed before aggregating regions.
            tile = np.array([hit[..., blocks == region].mean() for region in regions])
            name = acquisitions[dst] if src < 0 else f"{acquisitions[src]}→{acquisitions[dst]}"
            result[name] = summary(tile)
            if src != dst:
                vectors[dst] = tile
        if len(vectors) == 2:
            crossscan[method] = np.mean(list(vectors.values()), axis=0)
            result["two_acquisition_mean"] = summary(crossscan[method])
        by_method[method] = result
    planned = [
        ("supervised_native", "supervised_binned"),
        ("texture_native", "texture_binned"),
        ("frozen_native_sampled", "frozen_binned"),
        ("random_native_sampled", "random_binned"),
        ("supervised_native", "texture_native"),
        ("supervised_binned", "texture_binned"),
        ("supervised_binned", "frozen_binned"),
        ("supervised_native", "frozen_native_sampled"),
        ("pretrained_binned", "random_binned"),
        ("pretrained_native_sampled", "random_native_sampled"),
        ("pretrained_native_sampled", "pretrained_binned"),
    ]
    contrasts = {
        f"{left} minus {right}": summary(crossscan[left] - crossscan[right])
        for left, right in planned if left in crossscan and right in crossscan
    }
    return by_method, contrasts


def shift_report(aligned, shifted, masks, blocks):
    result = {}
    rng = np.random.default_rng(11873)
    for shift, methods in shifted.items():
        keep = masks[shift]
        groups = np.unique(blocks[keep])
        record = {"pairs": int(keep.sum()), "regions": len(groups), "methods": {}}
        if groups.size:
            draws = rng.integers(len(groups), size=(10000, len(groups)))
            for method, values in methods.items():
                fixed = aligned[method][-1 if method.startswith("frozen") else 0, 1]
                before = (fixed > 0) + 0.5 * (fixed == 0)
                after = (values > 0) + 0.5 * (values == 0)
                diffs = before - after
                region_mask = [keep & (blocks == region) for region in groups]
                observed = np.array([diffs[..., mask].mean() for mask in region_mask])
                record["methods"][method] = {
                    "aligned_mean": float(np.mean([before[..., mask].mean() for mask in region_mask])),
                    "shifted_mean": float(np.mean([after[..., mask].mean() for mask in region_mask])),
                    "aligned_minus_shifted": float(observed.mean()),
                    "ci95": np.quantile(observed[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                }
        result[shift] = record
    return result


def select_depths(samples, offsets):
    targets = [-19.2, 0, 19.2]
    indices = np.abs(offsets[:, None] - targets).argmin(axis=0)
    if not np.allclose(offsets[indices], targets, atol=0.025):
        raise ValueError("Missing physical planes needed by the archived encoder")
    return samples[:, indices]


def run(args):
    reference = json.loads(args.labels.read_text())
    with np.load(args.patches, allow_pickle=False) as pack:
        sites, binned, valid, acquisitions = (pack[k] for k in ("site_ids", "ct24", "valid", "acquisitions"))
        depth = pack["native_depth_coarse_um"]
        native_coarse = select_depths(pack["native_coarse"], depth)
        native_fine = select_depths(pack["native_fine"], pack["native_depth_fine_um"])
        shifted = {
            float(um): select_depths(pack["shifted_fine_ct24"][:, j], depth)
            for j, um in enumerate(pack["shifted_fine_um"])
        } if "shifted_fine_ct24" in pack else {}
    if binned.shape != (len(sites), 2, len(depth), 24, 24):
        raise ValueError("Inconsistent shape for the binned patches")
    s = ((len(sites), 3, 80, 80), (len(sites), 3, 170, 170))
    if (native_coarse.shape, native_fine.shape) != s:
        raise ValueError("Inconsistent shape for the native patches")
    if valid.shape != (len(sites),) or len(np.unique(sites)) != len(sites):
        raise ValueError("Invalid paired patch metadata")
    native = (native_coarse, native_fine)
    binned = [select_depths(binned[:, dst], depth) for dst in range(2)]
    for raw in (*native, *binned):
        valid &= np.isfinite(raw).all(axis=(1, 2, 3))
    print(len(sites), "sites,", valid.sum(), "valid registrations", flush=True)
    rows = reference["sites"] if isinstance(reference, dict) else reference
    pairs, blocks, rejected = match_pairs(rows, sites.tolist(), valid)
    keep, inverse = np.unique(pairs, return_inverse=True)
    pairs = inverse.reshape(-1, 2)
    arrays = {"native": [raw[keep] for raw in native], "binned": [raw[keep] for raw in binned]}
    margins, local_binned = {}, {}
    for name, arrays_by_scan in arrays.items():
        description = [descriptors(raw, 192.0 / raw.shape[-1]) for raw in arrays_by_scan]
        texture, spatial = zip(*description, strict=True)
        margins[f"texture_{name}"] = fit_local(texture, pairs, blocks)
        margins[f"supervised_{name}"] = fit_local(spatial, pairs, blocks, use_svm=True)
        if name == "binned":
            local_binned = {"texture": texture, "supervised": spatial}

    grids = {
        "binned": [fixed3_input(raw) for raw in arrays["binned"]],
        "native_sampled": [fixed3_input(raw, True) for raw in arrays["native"]],
    }
    shifted_valid, shifted_local = {}, {}
    for delta, raw in shifted.items():
        name = f"shift_{delta:g}"
        raw = raw[keep]
        available = np.isfinite(raw).all(axis=(1, 2, 3))
        shifted_valid[name] = available[pairs].all(axis=1)
        # Substitute aligned values where the relocated support is missing. These
        # rows are excluded from each shift contrast and never change its fit.
        raw[~available] = arrays["binned"][1][~available]
        grids[name] = [fixed3_input(raw)]
        shifted_local[name] = dict(zip(("texture", "supervised"), descriptors(raw, 8.0), strict=True))
    frozen, pretrained, random, assets = frozen_encodings(grids, args.device)
    for grid in ("binned", "native_sampled"):
        margins[f"frozen_{grid}"] = {
            (-1, dst): np.stack([
                frozen[seed][grid][dst, pairs[:, 0]] - frozen[seed][grid][dst, pairs[:, 1]]
                for seed in SEEDS
            ])
            for dst in range(2)
        }
        # Both encoders get the same Paris-local fit on training regions only.
        for kind, features_by_seed in (("pretrained", pretrained), ("random", random)):
            runs = [fit_local(features_by_seed[seed][grid], pairs, blocks) for seed in SEEDS]
            margins[f"{kind}_{grid}"] = {
                direction: np.stack([run[direction] for run in runs]) for direction in runs[0]
            }
    shift_margins = {}
    for name, source in shifted_local.items():
        values = {}
        for kind, descriptors_by_scan in local_binned.items():
            fit = fit_local(descriptors_by_scan, pairs, blocks, use_svm=kind == "supervised",
                            target_arrays=(descriptors_by_scan[0], source[kind]))
            if fit:
                values[f"{kind}_binned"] = fit[0, 1]
        for kind, features_by_seed in (("pretrained", pretrained), ("random", random)):
            runs = [
                fit_local(features_by_seed[seed]["binned"], pairs, blocks,
                          target_arrays=(features_by_seed[seed]["binned"][0], features_by_seed[seed][name][0]))
                for seed in SEEDS
            ]
            if runs[0]:
                values[f"{kind}_binned"] = np.stack([run[0, 1] for run in runs])
        values["frozen_binned"] = np.stack([
            frozen[seed][name][0, pairs[:, 0]] - frozen[seed][name][0, pairs[:, 1]]
            for seed in SEEDS
        ])
        shift_margins[name] = values

    regions = np.unique(blocks)
    chart_coordinates = {str(row["site_id"]): row.get("yx") for row in rows}
    separation = {
        region: [
            float(np.linalg.norm(np.subtract(*[chart_coordinates[str(s)] for s in pair])) * 2.4)
            for pair in sites[keep][pairs[blocks == region]]
            if all(chart_coordinates[str(s)] is not None for s in pair)
        ]
        for region in regions
    }
    result, contrasts = report(margins, blocks, acquisitions)
    outputs = {
        "reference": args.reference,
        "labels_sha256": sha256(args.labels), "patches_sha256": sha256(args.patches),
        "program_sha256": sha256(Path(__file__)), "checkpoint_sha256": assets,
        "pairs": len(pairs), "regions": {region: int((blocks == region).sum()) for region in regions},
        "reference_pairs_excluded_for_registration": rejected,
        "pair_chart_distance_um_approximate_by_region": separation,
        "seeds": SEEDS, "acquisitions": acquisitions.tolist(),
        "pair_wins": {method: values for method, values in result.items() if values},
        "paired_differences": contrasts,
        "fine_scan_shift_controls": shift_report(margins, shift_margins, shifted_valid, blocks),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    saved = {
        f"{method}__{src}_{dst}": values
        for method, directions in margins.items() for (src, dst), values in directions.items()
    }
    for shift, directions in shift_margins.items():
        saved[f"{shift}__valid"] = shifted_valid[shift]
        for method, values in directions.items():
            saved[f"{shift}__{method}"] = np.where(shifted_valid[shift], values, np.nan)
    np.savez_compressed(args.output / "compare_scores.npz", sites=sites[keep][pairs], region=blocks,
                        acquisitions=acquisitions, **saved)
    (args.output / "compare_results.json").write_text(json.dumps(outputs, indent=2, allow_nan=False) + "\n")
    write_markdown(args.output / "compare_results.md", outputs)
    print(args.output / "compare_results.md", flush=True)


def write_markdown(path, outputs):
    counts = ", ".join(f"{reg} ({n})" for reg, n in outputs["regions"].items())
    acq_a, acq_b = outputs["acquisitions"]

    def cell(value):
        m = value["mean"]
        lo, hi = value["ci95"]
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

    names = {
        "supervised_native": "Local supervised, native",
        "supervised_binned": "Local supervised, binned",
        "texture_native": "Local texture, native",
        "texture_binned": "Local texture, binned",
        "frozen_native_sampled": "Frozen donor, native point-sampled",
        "frozen_binned": "Frozen donor, binned",
        "pretrained_native_sampled": "Pretrained encoder + local readout, native point-sampled",
        "pretrained_binned": "Pretrained encoder + local readout, binned",
        "random_native_sampled": "Random encoder + local readout, native point-sampled",
        "random_binned": "Random encoder + local readout, binned",
    }
    lines = [
        "# Paris 4 paired-acquisition detector comparison",
        "",
        outputs["reference"],
        f"The evaluation includes {outputs['pairs']} eligible matched pairs across {len(outputs['regions'])} regions. {counts}.",
        f"Coverage and registration checks excluded {len(outputs['reference_pairs_excluded_for_registration'])} reference pairs.",
        "",
        "Each reference pair matches an ink site to a nearby grooved-bare site in the same region. "
        "Each local detector trains on one acquisition of all other regions, then ranks the held region's "
        "pair in the other acquisition. Same-acquisition tests use the same held regions. "
        "The frozen readouts use no Paris labels. Scores count ties as half a win and weight each region equally. "
        "Intervals resample whole regions, preserving acquisition, method and seed pairing. "
        "With few regions they describe these regions and can be unstable.",
        "",
        f"| Detector | Acquisition {acq_a} → {acq_b} | Acquisition {acq_b} → {acq_a} | "
        f"Same scan {acq_a} | Same scan {acq_b} | Two-acquisition mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, label in names.items():
        row = outputs["pair_wins"].get(method)
        if row is None:
            continue
        if method.startswith("frozen"):
            values = [row[acq_b], row[acq_a], None, None, row["two_acquisition_mean"]]
        else:
            values = [
                row[f"{acq_a}→{acq_b}"], row[f"{acq_b}→{acq_a}"],
                row[f"{acq_a}→{acq_a}"], row[f"{acq_b}→{acq_b}"], row["two_acquisition_mean"],
            ]
        lines.append("| " + " | ".join([label, *(cell(v) if v else "—" for v in values)]) + " |")
    lines.extend([
        "",
        "The supervised model is a fixed RBF SVM on multiscale intensity and spatial texture features. "
        "The texture baseline uses logistic regression on pooled local intensities, gradients and band-pass summaries. "
        "These two arms use the same 192 µm lateral support, at 2.4 or 1.129 µm native-scale sampling and 8 µm area-averaged "
        "sampling, with planes at −19.2, 0 and +19.2 µm. "
        "The frozen fixed3 and random encoders require 24×24 inputs. Their native point-sampled arm takes "
        "unbinned interpolated intensities on the same 8 µm lattice as the binned input. "
        "Frozen entries in the transfer columns are predictions on the destination scan from the archived rolled readout. "
        "Fixed3 and random encoder results average seed 31 and 79 pair wins.",
        "",
        "| Paired difference in two-acquisition mean | Win-rate difference and 95% region bootstrap interval |",
        "|---|---:|",
    ])
    for comparison, value in outputs["paired_differences"].items():
        for method, label in names.items():
            comparison = comparison.replace(method, label)
        lines.append(f"| {comparison} | {cell(value)} |")
    controls = outputs["fine_scan_shift_controls"]
    if controls:
        lines.extend([
            "",
            "## Fine-acquisition localization control",
            "",
            "The same fits scored the finer acquisition after translating the test site along the "
            "chart column tangent. The aligned and shifted scores in this table share identical eligible pairs.",
            "",
            "| Shift (µm) | Detector | Pairs | Regions | Aligned | Shifted | Aligned minus shifted (95% region bootstrap interval) |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ])
        for shift, record in controls.items():
            for method, value in record["methods"].items():
                difference = cell({"mean": value["aligned_minus_shifted"], "ci95": value["ci95"]})
                delta = shift.removeprefix("shift_")
                lines.append(
                    f"| {delta} | {names[method]} | {record['pairs']} | {record['regions']} | "
                    f"{value['aligned_mean']:.3f} | {value['shifted_mean']:.3f} | {difference} |"
                )
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, default=DATA / "registered_patches.npz")
    parser.add_argument("--labels", type=Path, default=DATA / "published_sites.json")
    parser.add_argument("--reference", default="Published surface ink and supervision marks were used to stratify candidate sampling. Their provenance includes iterative pseudo-labeling.")
    parser.add_argument("--output", type=Path, default=OUT / "published")
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
