"""Exploratory 2×2 comparison of the cubic ViT outpainting scale-up."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_transformer as common


OUT = common.OUT
BASELINE = OUT / "transformer_run"
CELLS = {
    "original": (BASELINE, False, 1_600),
    "expanded": (OUT / "transformer_scale_expanded", True, 1_600),
    "long": (OUT / "transformer_scale_long", False, 6_400),
    "expanded_long": (OUT / "transformer_scale_expanded_long", True, 6_400),
}
DISPLAY = {
    "original": "Registered, 1,600",
    "expanded": "Mixed, 1,600",
    "long": "Registered, 6,400",
    "expanded_long": "Mixed, 6,400",
}
LABELS = {"scratch": "400-step scratch", "matched": "Timed scratch"}
PAIRWISE = {
    (a, b): {a: 1, b: -1} for b, a in itertools.combinations(CELLS, 2)
}
FACTORIAL = {
    "source": {"expanded": .5, "original": -.5, "expanded_long": .5, "long": -.5},
    "updates": {"long": .5, "original": -.5, "expanded_long": .5, "expanded": -.5},
    "interaction": {"expanded_long": 1, "long": -1, "expanded": -1, "original": 1},
}
FACTORIAL_NAMES = {
    "source": "Mixed minus registered, averaged over update counts",
    "updates": "6,400 minus 1,600 updates, averaged over sources",
    "interaction": "Extra source effect at 6,400 minus at 1,600",
}


def confidence(values):
    return np.nanquantile(values, [.025, .975]).tolist()


def difference(points, samples, coefficients):
    seed_delta = sum(w * np.asarray(points[cell]) for cell, w in coefficients.items())
    boot = sum(w * samples[cell] for cell, w in coefficients.items())
    return dict(delta=float(seed_delta.mean()), seed_delta=seed_delta.tolist(), ci95=confidence(boot))


def protocol_record(cell, fingerprint):
    folder, expanded, updates = CELLS[cell]
    cfg = common.read(folder / "protocol.json")
    if cell == "original":
        assert cfg["transfer_manifest_sha256"] == fingerprint
        assert cfg["pretrain_steps"] == updates and cfg["patch_shape"] == [8, 8, 8]
        registered_train = cfg["surface_train_count"]
        registered_val = cfg["surface_holdout_count"]
        native_train, native_val = 0, 0
    else:
        assert cfg["manifest_sha256"] == fingerprint
        assert cfg["steps"] == updates and cfg["family"] == cell
        native_inventory = cfg["native_inventory"]
        assert len(native_inventory) == (32 if expanded else 0)
        assert all(r["object"] not in ("PHerc0841", "PHerc1447", "PHerc1451") for r in native_inventory)
        native_train = sum(r["train"] for r in native_inventory)
        native_val = sum(r["val"] for r in native_inventory)
        assert native_train == cfg["native_training"]
        registered_train = cfg["registered_training"]
        registered_val = cfg["registered_holdout"]
    records = [common.read(folder / f"outpaint_{seed}_ssl.json") for seed in common.SEEDS]
    assert all(x["steps"] == updates and x["batch"] == 8 for x in records)
    assert all(x["training_examples"] == registered_train + native_train for x in records)
    assert all(x["validation_examples"] == registered_val for x in records)
    return dict(
        source_mix="registered only" if not expanded else "half registered and half native slabs",
        registered_examples=registered_train, native_slabs=native_train,
        registered_holdout=registered_val, native_slab_holdout=native_val,
        updates=updates, ssl_wall_seconds=[r["seconds"] for r in records],
        protocol=cfg, pretraining=records,
    )


def transfer():
    file = OUT / "manifest.json"
    fingerprint = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest = common.read(file)
    lo, hi = manifest["eval_core"]
    labels = np.load(OUT / "eval_label.npy", mmap_mode="r")[:, lo:hi, lo:hi]
    rows = manifest["eval"]
    assert len(labels) == len(rows) and set(np.unique(labels)) == {0, 1, 2}
    runs, common_support = {}, None
    for cell, (folder, _, _) in CELLS.items():
        arms = {
            "original": ("outpaint", "scratch"),
            "expanded_long": ("outpaint", "matched"),
        }.get(cell, ("outpaint",))
        configuration = protocol_record(cell, fingerprint)
        branches, support, run_info, samples = common.evaluate(folder, arms, labels, rows, comparators=())
        if common_support is None:
            common_support = support
        elif support != common_support:
            raise ValueError("Scale-up cells differ in held-out evaluation support")
        for budget in common.BUDGETS:
            for seed, elapsed in zip(common.SEEDS, configuration["ssl_wall_seconds"]):
                for arm in arms:
                    rec = run_info[common.name(arm, seed, budget)]
                    if rec["base_steps"] != 400 or rec["batch"] != 8:
                        raise ValueError(f"Unmatched common transfer schedule for {cell} {arm}")
                    if arm == "matched":
                        if abs(rec["extra_seconds_requested"] - elapsed) > 1e-6:
                            raise ValueError("Timed scratch budget differs from expanded-long SSL duration")
                    elif rec["steps"] != 400:
                        raise ValueError(f"Unexpected extra supervised steps for {cell} {arm}")
        runs[cell] = dict(configuration=configuration, branches=branches, transfer_metadata=run_info,
                          samples=samples)

    # Every scale run evaluates the same native validation slabs. The registered-only
    # long protocol does not include the native training inventory.
    native_support = runs["expanded"]["configuration"]["native_slab_holdout"]
    if native_support != runs["expanded_long"]["configuration"]["native_slab_holdout"]:
        raise ValueError("The mixed cells use different native validation counts")
    for cell, run in runs.items():
        if cell != "original":
            cfg = run["configuration"]
            if not all("native_validation" in p for p in cfg["pretraining"]):
                raise ValueError(f"Incomplete native validation controls for {cell}")
            cfg["native_slab_holdout"] = native_support

    outcomes = {}
    for budget in common.BUDGETS:
        outcomes[budget] = {}
        for obj in common.OBJECTS:
            group = {}
            boot = {}
            sources = [(cell, cell, "outpaint") for cell in CELLS]
            sources += [("scratch", "original", "scratch"), ("matched", "expanded_long", "matched")]
            for ident, cell, arm in sources:
                key = f"{arm}_{budget}_tune"
                run = runs[cell]
                boot[ident] = run["samples"][key][obj]
                group[ident] = {k: v for k, v in run["branches"][key][obj].items() if k != "paired"}
                group[ident]["ap_ci95"] = confidence(boot[ident])
            seed_points = {arm: m["seed_ap"] for arm, m in group.items()}
            contrasts = {f"{a}_minus_{b}": difference(seed_points, boot, weights)
                         for (a, b), weights in PAIRWISE.items()}
            factors = {name: difference(seed_points, boot, weights) for name, weights in FACTORIAL.items()}
            refs = {f"{cell}_minus_scratch": difference(seed_points, boot, {cell: 1, "scratch": -1})
                    for cell in CELLS}
            refs["expanded_long_minus_matched"] = difference(
                seed_points, boot, {"expanded_long": 1, "matched": -1})
            outcomes[budget][obj] = dict(cells=group, direct=contrasts, factorial=factors, benchmarks=refs)
    return dict(
        design="Exploratory 2×2 comparison after selection of cubic outpainting on these rolled-scroll targets.",
        manifest_sha256=fingerprint, seeds=list(common.SEEDS), target_support=common_support,
        donor_crops={"low": sum(r["low"] for r in manifest["train"]), "full": len(manifest["train"])},
        bootstrap={"block_size_px": 1024, "draws": common.RESAMPLES, "fixed_seed_average": True},
        configurations={key: run["configuration"] for key, run in runs.items()},
        transfer_metadata={key: run["transfer_metadata"] for key, run in runs.items()},
        transfer=outcomes,
    )


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def save(path, value):
    staged = path.with_suffix(".part")
    staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def score_optical(device_name, batch, compact, cache, available_only):
    """Score immutable low-budget checkpoints and keep their paired block samples."""
    import socket
    import torch
    from joint_optical import bootstrap, load_cache
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformer_model import VolumeTransformer
    from transformer_transfer import InkHead, ink_logits

    arrays, support = load_cache(compact)
    device = torch.device(device_name)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    x = torch.from_numpy(arrays["ct"])
    mask, truth = arrays["mask"], arrays["label"]
    y = truth[mask]
    input_hash = digest(compact)
    cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with torch.inference_mode():
        for cell, (folder, _, _) in CELLS.items():
            for seed in common.SEEDS:
                path = folder / f"outpaint_{seed}_low_tune.pt"
                if available_only and not path.is_file():
                    continue
                dest = cache / f"{cell}_{seed}.json"
                identity = dict(checkpoint_sha256=digest(path), optical_sha256=input_hash,
                                device=device_name, gpu=gpu, host=socket.gethostname(), batch=batch)
                if dest.exists() and common.read(dest)["identity"] == identity:
                    continue
                tick = time.monotonic()
                state = torch.load(path, map_location="cpu", weights_only=True)
                encoder = VolumeTransformer().to(device).eval()
                head = InkHead((8, 8, 8)).to(device).eval()
                encoder.load_state_dict(state["encoder"], strict=True)
                head.load_state_dict(state["head"], strict=True)
                full = np.concatenate([
                    ink_logits(encoder, head, patch.to(device))[:, 32:96, 32:96].cpu().numpy()
                    for patch in x.split(batch)
                ])
                if full.shape != (len(x), 64, 64) or not np.isfinite(full).all():
                    raise ValueError(f"Invalid optical logits from {path}")
                values = [full[arrays[k]] for k in ("primary", "shifted")]
                stats, resamples = {}, {}
                for order, scores in zip(("aligned", "shifted"), values):
                    stats[order] = dict(ap=float(average_precision_score(y, scores[mask])),
                                        auc=float(roc_auc_score(y, scores[mask])))
                    resamples[order] = bootstrap(scores, truth, mask, arrays["blocks"], arrays["weights"]).tolist()
                save(dest, dict(identity=identity, support=support, seed=seed, cell=cell,
                                metrics=stats, samples=resamples, seconds=time.monotonic() - tick))
                print("Optical", cell, seed, "aligned", round(stats["aligned"]["ap"], 4),
                      "shifted", round(stats["shifted"]["ap"], 4), flush=True)
    print(f"Finished optical batch in {time.monotonic()-started:.1f}s", flush=True)


def optical(cache):
    cells, draws = {}, {}
    common_id, common_support = None, None
    for cell, (folder, _, _) in CELLS.items():
        rows = []
        for seed in common.SEEDS:
            row = common.read(cache / f"{cell}_{seed}.json")
            state = folder / f"outpaint_{seed}_low_tune.pt"
            if row["seed"] != seed or row["cell"] != cell or row["identity"]["checkpoint_sha256"] != digest(state):
                raise ValueError(f"Optical record does not match {state}")
            identity = {k: v for k, v in row["identity"].items() if k != "checkpoint_sha256"}
            if common_id is None:
                common_id, common_support = identity, row["support"]
            elif identity != common_id or row["support"] != common_support:
                raise ValueError("Optical evaluation data and execution must match across arms")
            rows.append(row)
        draws[cell] = np.asarray([r["samples"]["aligned"] for r in rows]).mean(0)
        shift_boot = np.asarray([r["samples"]["shifted"] for r in rows]).mean(0)
        seed_ap = [r["metrics"]["aligned"]["ap"] for r in rows]
        seed_shift = [r["metrics"]["shifted"]["ap"] for r in rows]
        d = np.asarray(seed_ap) - seed_shift
        cells[cell] = dict(
            seed_metrics=[r["metrics"] for r in rows], inference_seconds=[r["seconds"] for r in rows],
            checkpoint_sha256=[r["identity"]["checkpoint_sha256"] for r in rows],
            ap=float(np.mean(seed_ap)), ap_ci95=confidence(draws[cell]),
            shifted_ap=float(np.mean(seed_shift)),
            aligned_minus_shifted=dict(delta=float(d.mean()), seed_delta=d.tolist(),
                                       ci95=confidence(draws[cell] - shift_boot)),
        )
    points = {cell: [r["aligned"]["ap"] for r in d["seed_metrics"]] for cell, d in cells.items()}
    direct = {f"{a}_minus_{b}": difference(points, draws, coeff)
              for (a, b), coeff in PAIRWISE.items()}
    return dict(data=common_support, execution=common_id, budget="low",
                context="fixed public order from the locked fragment protocol", cells=cells, direct=direct)


def bounds(values):
    return f"[{values[0]:.4f}, {values[1]:.4f}]"


def ap_and_ci(row):
    return f"{row['ap']:.4f} {bounds(row['ap_ci95'])}"


def render(result):
    original = result["configurations"]["original"]
    other = result["configurations"]["expanded"]
    low = result["donor_crops"]["low"]
    full = result["donor_crops"]["full"]
    lines = [
        "# Cubic transformer outpainting scale-up",
        "",
        "The cubic outpainting recipe was selected using the original PHerc0841 and PHerc1447 transfer "
        "results. This factorial comparison reuses those held-out targets and is exploratory. Each cell "
        "uses the same 8×8×8-token ViT, three seeds and 400 downstream updates on the same labelled pixels.",
        "",
        f"The registered source contains {original['registered_examples']:,} measured surface stacks "
        f"from {result['registered_source_count']} sources. The mixed condition adds {other['native_slabs']:,} "
        "axis-selected native CT slabs from 32 scroll records, while assigning half of draws to each "
        "source class. Each class samples its objects uniformly. Slabs are observed and can cross sheets. "
        "The duration condition increases pretraining from 1,600 to 6,400 updates and rescales the "
        "cosine schedule over the longer run.",
        "",
        "| Training source and updates | Registered stacks | Native slabs | Registered holdout | Native holdout | SSL wall time by seed (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cell, cfg in result["configurations"].items():
        seconds = ", ".join(f"{s:.1f}" for s in cfg["ssl_wall_seconds"])
        lines.append(f"| {DISPLAY[cell]} | {cfg['registered_examples']:,} | {cfg['native_slabs']:,} | "
                     f"{cfg['registered_holdout']:,} | {cfg['native_slab_holdout']:,} | "
                     f"{seconds} |")
    lines.extend([
        "",
        "The native holdout uses source CT chunks reserved from the corresponding catalogue volumes. "
        "The three scale cells score 290 of the 291 reserved slabs. The remaining slab has no second held-out "
        "slab from its object for the wrong-context comparison.",
        "",
        "## Held-out ink transfer",
        "",
        f"The donor budgets contain {low} and {full} labelled crops. AP averages three fixed seeds. "
        "The 95% intervals use 500 shared draws of 1,024-pixel spatial blocks inside each evaluation "
        "object and quantile-binned AP. The paired changes use identical spatial draws and seeds. "
        f"PHerc0841 contributes {result['target_support']['PHerc0841']['blocks']} blocks and PHerc1447 "
        f"contributes {result['target_support']['PHerc1447']['blocks']}. The data include per-seed APs, "
        "AUROCs, protocols and reconstruction controls.",
        "",
        "| Budget | Object | Registered, 1,600 | Mixed, 1,600 | Registered, 6,400 | Mixed, 6,400 | Scratch | Timed Scratch |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for budget, group in result["transfer"].items():
        for obj, row in group.items():
            cells = [ap_and_ci(row["cells"][a]) for a in (*CELLS, "scratch", "matched")]
            lines.append("| " + " | ".join((budget, obj, *cells)) + " |")

    def comparison_rows(data_key, pairs):
        for key, label in pairs:
            for budget, group in result["transfer"].items():
                l, r = [common.interval(group[obj][data_key][key]) for obj in common.OBJECTS]
                lines.append(f"| {label} | {budget} | {l} | {r} |")

    header = ["| Contrast | Budget | Δ AP on PHerc0841 [95%] | Δ AP on PHerc1447 [95%] |",
              "|---|---|---:|---:|"]
    lines.extend(["", "## Direct and factorial changes", "", *header])
    comparison_rows("direct", [
        (f"{a}_minus_{b}", f"({DISPLAY[a]}) minus ({DISPLAY[b]})") for a, b in PAIRWISE])
    comparison_rows("factorial", list(FACTORIAL_NAMES.items()))
    lines.extend([
        "",
        "## Scratch comparisons",
        "",
        "The timed scratch arm gives the original random initialization additional supervised updates "
        "for the elapsed pretraining time of the mixed 6,400-update arm.",
        "",
        *header,
    ])
    comparison_rows("benchmarks", [
        *((f"{c}_minus_scratch", f"({DISPLAY[c]}) minus {LABELS['scratch']}") for c in CELLS),
        ("expanded_long_minus_matched", f"({DISPLAY['expanded_long']}) minus {LABELS['matched']}"),
    ])
    runs = result["transfer_metadata"]["expanded_long"]
    step_lists = {budget: [runs[common.name("matched", s, budget)]["steps"] for s in common.SEEDS]
                  for budget in common.BUDGETS}
    lines.extend([
        "",
        "Timed scratch used " + ", ".join(map(str, step_lists["low"])) + " updates in the low-budget "
        "fits and " + ", ".join(map(str, step_lists["full"])) + " in the full-budget fits.",
    ])
    if "optical" in result:
        optical = result["optical"]
        support = optical["data"]
        lines.extend([
            "",
            "## Independent optical fragment, low donor budget",
            "",
            f"The locked PHerc. Paris 2 Fr 47 input uses {support['crops']} patch pairs, "
            f"{support['blocks']} spatial blocks and {support['pixels']:,} jointly material-masked "
            f"pixels. Ink prevalence is {support['prevalence']:.3f}. As a registration check, infrared "
            f"darkness scored AP {support['infrared']['ap']:.3f} aligned and "
            f"{support['infrared']['shifted_ap']:.3f} displaced. All four checkpoint sets use the "
            "prelocked public plane order and unchanged 1.24 mm lateral displacement. The comparison "
            "reuses this exposed fragment and includes no optical fitting or checkpoint selection. "
            f"Frozen inference ran on {optical['execution']['gpu'] or 'CPU'} with batch "
            f"{optical['execution']['batch']}; quantile-binned intervals use 500 paired spatial draws.",
            "",
            "| Source and updates | Aligned AP [95%] | Shifted AP | Aligned minus shifted [95%] | Δ Aligned AP vs registered 1,600 [95%] |",
            "|---|---:|---:|---:|---:|",
        ])
        for cell, row in optical["cells"].items():
            change = optical["direct"].get(f"{cell}_minus_original")
            effect = common.interval(change) if change else "—"
            lines.append(f"| {DISPLAY[cell]} | {ap_and_ci(row)} | {row['shifted_ap']:.4f} | "
                         f"{common.interval(row['aligned_minus_shifted'])} | {effect} |")
    lines.extend([
        "",
        "[Machine-readable results](transformer_scale.json) · [Original ViT experiment](transformer_results.md) · "
        "[Locked optical protocol](fragment_protocol.md)",
    ])
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--transfer-only", action="store_true")
    cli.add_argument("--optical-results", type=Path, default=Path("/tmp/scrollprize-data/outpaint_scale_optical"))
    cli.add_argument("--score-optical", type=Path, metavar="COMPACT_INPUT")
    cli.add_argument("--available-only", action="store_true")
    args = cli.parse_args()
    if args.batch < 1:
        raise ValueError("Optical inference batch must be positive")
    if args.score_optical is not None:
        score_optical(args.device, args.batch, args.score_optical, args.optical_results, args.available_only)
        return
    result = transfer()
    manifest = common.read(OUT / "manifest.json")
    result["registered_source_count"] = len({r["object"] for r in manifest["ssl"]})
    if not args.transfer_only:
        result["optical"] = optical(args.optical_results)
    save(OUT / "transformer_scale.json", result)
    report = OUT / "transformer_scale.md"
    report.write_text(render(result))
    print(report)


if __name__ == "__main__":
    main()
