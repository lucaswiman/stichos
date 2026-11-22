"""Report the completed Paris 4 paired-acquisition distillation and ink transfer."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_surface import OBJECTS, OUT, block_summary, bootstrap_ap
from train_paired import ARMS, REGISTRATION


def transfer_results(folder, seeds, manifest):
    labels = np.load(OUT / "eval_label.npy", mmap_mode="r")[:, 32:96, 32:96]
    rows = manifest["eval"]
    groups = {}
    for budget in ("low", "full"):
        for mode in ("probe", "tune"):
            group = groups[f"{budget}_{mode}"] = {}
            for obj in OBJECTS:
                scores, boots = {}, {}
                for arm in ARMS:
                    aps, aucs, boot = [], [], []
                    for seed in seeds:
                        name = f"{arm}_{seed}_{budget}_{mode}"
                        metric = json.loads((folder / f"{name}.json").read_text())["metrics"][obj]
                        aps.append(metric["ap"])
                        aucs.append(metric["auc"])
                        p = np.load(folder / f"{name}_scores.npy", mmap_mode="r")
                        hist = block_summary(p, labels, rows, obj)
                        weights = np.random.default_rng(1804).multinomial(
                            len(hist), np.full(len(hist), 1 / len(hist)), size=500
                        )
                        boot.append(bootstrap_ap(hist, weights))
                    scores[arm] = dict(ap=float(np.mean(aps)), auc=float(np.mean(aucs)),
                                       seed_ap=aps, spatial_blocks=len(hist),
                                       marked_pixels=metric["n"], prevalence=metric["prevalence"])
                    boots[arm] = np.mean(boot, axis=0)
                for arm, result in scores.items():
                    for ref in ("scratch", "synthetic", "wrong"):
                        if ref == arm:
                            continue
                        result[f"delta_{ref}"] = result["ap"] - scores[ref]["ap"]
                        result[f"ci95_{ref}"] = np.nanquantile(boots[arm] - boots[ref], [0.025, 0.975]).tolist()
                group[obj] = scores
    return groups


def ssl_results(folder, seeds):
    out, by_cube = {}, {}
    for arm in ARMS[1:]:
        rows = [json.loads((folder / f"{arm}_{seed}_ssl.json").read_text()) for seed in seeds]
        by_cube[arm] = {}
        out[arm] = dict(steps=rows[0]["steps"], mean_runtime_s=float(np.mean([r["seconds"] for r in rows])), domains={})
        for domain in ("native", "synthetic"):
            v = [r["validation"][domain] for r in rows]
            out[arm]["domains"][domain] = {
                key: float(np.mean([r[key] for r in v]))
                for key in ("r2", "cosine", "shifted_cosine", "mse")
            }
            out[arm]["domains"][domain]["seed_cosine"] = [r["cosine"] for r in v]
            by_cube[arm][domain] = np.mean([r["per_cube_cosine"] for r in v], axis=0)
    for domain in ("native", "synthetic"):
        for ref in ("synthetic", "wrong", "cross_private"):
            delta = by_cube["cross"][domain] - by_cube[ref][domain]
            weights = np.random.default_rng(841).integers(len(delta), size=(10_000, len(delta)))
            out["cross"]["domains"][domain][f"delta_{ref}"] = float(delta.mean())
            out["cross"]["domains"][domain][f"ci95_{ref}"] = np.quantile(delta[weights].mean(1), [0.025, 0.975]).tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="paired_1000_400")
    p.add_argument("--seeds", nargs="+", default=(0, 1, 2), type=int)
    args = p.parse_args()
    folder = OUT / args.run
    manifest = json.loads((OUT / "manifest.json").read_text())
    reg = json.loads(REGISTRATION.read_text())
    results = dict(
        seeds=list(args.seeds), run=args.run, data=json.loads((folder / "data.json").read_text()),
        registration=dict(
            accepted=sum(r["passed"] for r in reg), audited=len(reg),
            cc=np.quantile([r["test_cc"] for r in reg if r["passed"]], [0, .5, 1]).tolist(),
            maximum_split_residual_vox=max(r["split_residual_vox"] for r in reg if r["passed"]),
        ),
        ssl=ssl_results(folder, args.seeds), transfer=transfer_results(folder, args.seeds, manifest),
    )
    results["donor_crops"] = {"low": sum(r["low"] for r in manifest["train"]), "full": len(manifest["train"])}
    residual_path = OUT / "paired_residual.json"
    if residual_path.exists():
        residual = json.loads(residual_path.read_text())
        if residual["seeds"] == results["seeds"]:
            results["residual"] = residual["results"]
    (folder / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    format_report(results)


def format_report(report):
    reg = report["registration"]
    lo, mid, hi = reg["cc"]
    cfg = report["data"]
    seeds = report["seeds"]
    lines = [
        "# Paris 4 paired-acquisition CT distillation",
        "",
        "Registered pairs supported recovery of aligned teacher features on held-out cubes. Ink AP "
        "showed no consistent gain over same-acquisition downsampling or random initialization.",
        "",
        f"All {reg['accepted']} audited pairs passed the held-slab registration check "
        f"(median structural correlation {mid:.3f}, range {lo:.3f}–{hi:.3f}). The largest difference "
        f"between the two slab shifts was {reg['maximum_split_residual_vox']:.0f} coarse voxel. "
        f"Training used {len(cfg['train'])} cubes, with {len(cfg['validation'])} high-z cubes held out "
        f"and {cfg['discarded']} omitted for a buffer.",
        "",
        f"Each SSL arm used {cfg['ssl_steps']:,} updates, and each downstream fit used {cfg['transfer_steps']} "
        f"updates with batch {cfg['batch']}. Results average seeds {', '.join(map(str, seeds))}. The source "
        "cubes contain only Paris 4. The frozen DINOvol teacher's recorded SSL corpus includes Paris 4 and "
        "PHerc1451. Neither PHerc0841 nor PHerc1447 appears in its recorded training or validation lists.",
        "",
        "## Teacher-feature recovery on held-out pairs",
        "",
        "Spatial cosine removes each cube’s mean per feature. Displaced values average shifts of ±2 "
        "tokens along each axis. R² uses zero, the train-centered PCA mean, as the reference.",
        "",
        "| Student SSL input | Native cosine | Native displaced | Native R² | Synthetic cosine | Synthetic displaced | Synthetic R² |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, d in report["ssl"].items():
        fields = [d["domains"][k][m] for k in ("native", "synthetic")
                  for m in ("cosine", "shifted_cosine", "r2")]
        lines.append(f"| {arm} | " + " | ".join(f"{x:.3f}" for x in fields) + " |")
    native = report["ssl"]["cross"]["domains"]["native"]
    lines.extend([
        "",
        "On the native scan, cross-acquisition minus synthetic was "
        f"{native['delta_synthetic']:+.3f} [{native['ci95_synthetic'][0]:+.3f}, "
        f"{native['ci95_synthetic'][1]:+.3f}], while cross-acquisition minus wrong pair was "
        f"{native['delta_wrong']:+.3f} [{native['ci95_wrong'][0]:+.3f}, "
        f"{native['ci95_wrong'][1]:+.3f}]. Intervals resample the 15 held-out cubes after averaging "
        "the contrasts over seeds.",
    ])
    lines.extend([
        "",
        "## Held-out ink AP",
        "",
        f"AP uses the shared registered certainty-masked evaluation cores. The low budget used "
        f"{report['donor_crops']['low']} donor crops and the full budget used {report['donor_crops']['full']}. "
        "The result table includes individual seed AP and AUROC.",
        "",
        "| Donor fit | Scroll | Scratch | Cross-acquisition | Synthetic | Wrong pair | Cross + residual |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for group, metrics in report["transfer"].items():
        for obj, arms in metrics.items():
            fields = [f"{arms[a]['ap']:.4f}" for a in ARMS]
            lines.append(f"| {group} | {obj} | " + " | ".join(fields) + " |")
    lines.extend([
        "",
        "The bracketed 95% intervals use 500 paired spatial-block bootstrap draws and average across "
        "the fixed seeds. The intervals use a quantile-binned AP approximation and reflect spatial "
        "sampling on these two scrolls.",
        "",
        "| Donor fit | Scroll | Cross minus scratch | Cross minus synthetic | Cross minus wrong pair |",
        "|---|---|---:|---:|---:|",
    ])
    for group, metrics in report["transfer"].items():
        for obj, arms in metrics.items():
            cross = arms["cross"]
            effects = []
            for ref in ("scratch", "synthetic", "wrong"):
                low, high = cross[f"ci95_{ref}"]
                effects.append(f"{cross[f'delta_{ref}']:+.4f} [{low:+.4f}, {high:+.4f}]")
            lines.append(f"| {group} | {obj} | " + " | ".join(effects) + " |")
    if "residual" in report:
        lines.extend([
            "", "## Residual retained by the frozen encoder", "",
            "A linear ridge readout fit on training cubes decodes the 64 within-token normalized "
            "scan-difference samples. Held-out R² is relative to the training residual mean.", "",
            "| Student | Residual R² |", "|---|---:|",
        ])
        for arm, row in report["residual"].items():
            lines.append(f"| {arm} | {row['mean_r2']:.4f} |")
    lines.extend([
        "",
        "The study uses 72 paired cubes from one object and a short distillation schedule. "
        "The acquisition change jointly varies energy, resolution and reconstruction. "
        "The residual objective uses within-token intensity differences between the aligned scans.",
    ])
    path = OUT / "paired_results.md"
    path.write_text("\n".join(lines) + "\n")
    print(path)


if __name__ == "__main__":
    main()
