"""Report matched ViT fine-tuning on the locked shared surface evaluation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_surface import OBJECTS, OUT, block_summary, bootstrap_ap


RUN = OUT / "transformer_run"
REPORT = OUT / "transformer_results.md"
THIN_RUN = OUT / "transformer_thin_run"
ARMS = ("scratch", "cube", "outpaint")
BUDGETS = ("low", "full")
SEEDS = (0, 1, 2)
RESAMPLES = 500
BOOTSTRAP_SEED = 1804


def read(path):
    return json.loads(path.read_text())


def name(arm, seed, budget):
    return f"{arm}_{seed}_{budget}_tune"


def transfer_files(folder, arm):
    return [folder / (name(arm, seed, budget) + suffix)
            for seed in SEEDS for budget in BUDGETS for suffix in (".json", "_scores.npy")]


def selected_arms(folder, base=ARMS):
    required = [p for arm in base for p in transfer_files(folder, arm) if not p.is_file()]
    if required:
        files = ", ".join(p.name for p in required)
        raise FileNotFoundError(f"Incomplete transformer transfer run ({len(required)} missing): {files}")
    matched = transfer_files(folder, "matched")
    pending = [p.name for p in matched if not p.is_file()]
    return base + (("matched",) if not pending else ()), pending


def evaluate(folder, arms, labels, rows, comparators=None):
    objects = {
        obj: np.asarray([i for i, r in enumerate(rows) if r["object"] == obj], dtype=int)
        for obj in OBJECTS
    }
    cert = {obj: labels[ix] > 0 for obj, ix in objects.items()}
    truth = {obj: labels[ix][cert[obj]] == 2 for obj, ix in objects.items()}
    support, bi = {}, {}
    for obj, ix in objects.items():
        blocks = {(rows[i]["segment"], rows[i]["y"] // 1024, rows[i]["x"] // 1024) for i in ix}
        n = len(blocks)
        if n < 2 or len(np.unique(truth[obj])) != 2:
            raise ValueError(f"Insufficient independent marked support on {obj}")
        bi[obj] = np.random.default_rng(BOOTSTRAP_SEED).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
        marked = int(cert[obj].sum())
        support[obj] = dict(crops=len(ix), blocks=n, marked_pixels=marked,
                            ink_pixels=int(truth[obj].sum()), prevalence=float(truth[obj].mean()),
                            marked_area_cm2=marked * (9.6 / 10000) ** 2)

    branches, run_info, samples = {}, {}, {}
    for budget in BUDGETS:
        boot_by_arm = {}
        for arm in arms:
            values = {obj: [] for obj in OBJECTS}
            boots = {obj: [] for obj in OBJECTS}
            for seed in SEEDS:
                tag = name(arm, seed, budget)
                run = read(folder / (tag + ".json"))
                run_info[tag] = {key: value for key, value in run.items() if key != "metrics"}
                if ("seed" in run and run["seed"] != seed or
                    "arm" in run and run["arm"] != arm or
                    "low" in run and run["low"] != (budget == "low") or run.get("frozen", False)):
                    raise ValueError(f"Transfer metadata differs from filename for {tag}")
                scores = np.load(folder / (tag + "_scores.npy"), mmap_mode="r")
                if scores.shape != labels.shape or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid prediction shape or values for {tag}")
                for obj, ix in objects.items():
                    p = scores[ix][cert[obj]]
                    ap = float(average_precision_score(truth[obj], p))
                    auc = float(roc_auc_score(truth[obj], p))
                    metric = run["metrics"][obj]
                    if (abs(ap - metric["ap"]) > 1e-6 or abs(auc - metric["auc"]) > 1e-6 or
                        metric.get("n", support[obj]["marked_pixels"]) != support[obj]["marked_pixels"]):
                        raise ValueError(f"Recorded metrics differ from cached predictions for {tag} on {obj}")
                    values[obj].append((ap, auc))
                    h = block_summary(scores, labels, rows, obj)
                    if len(h) != support[obj]["blocks"]:
                        raise ValueError(f"Unexpected spatial block support on {obj}")
                    boots[obj].append(bootstrap_ap(h, bi[obj]))
            branches[f"{arm}_{budget}_tune"] = {
                obj: dict(ap=float(np.mean(metrics[:, 0])), auc=float(np.mean(metrics[:, 1])),
                          seed_ap=metrics[:, 0].tolist(), seed_auc=metrics[:, 1].tolist())
                for obj, metrics in ((obj, np.asarray(values[obj])) for obj in OBJECTS)
            }
            boot_by_arm[arm] = {obj: np.mean(boots[obj], axis=0) for obj in OBJECTS}
            samples[f"{arm}_{budget}_tune"] = boot_by_arm[arm]

        if comparators is None:
            comparators = ("scratch", "matched") if "matched" in arms else ("scratch",)
        for arm in arms:
            key = f"{arm}_{budget}_tune"
            for obj in OBJECTS:
                entry = branches[key][obj]
                entry["paired"] = {}
                for ref in comparators:
                    if arm == ref or (arm == "scratch" and ref == "matched"):
                        continue
                    base = branches[f"{ref}_{budget}_tune"][obj]
                    d = np.asarray(entry["seed_ap"]) - base["seed_ap"]
                    interval = np.nanquantile(boot_by_arm[arm][obj] - boot_by_arm[ref][obj], [.025, .975])
                    entry["paired"][ref] = dict(delta=float(d.mean()), seed_delta=d.tolist(),
                                                ci95=interval.tolist())
    return branches, support, run_info, samples


def scale_up(branches, arm):
    low, full = [branches[f"{arm}_{budget}_tune"] for budget in BUDGETS]
    d = np.asarray([low[obj]["paired"]["scratch"]["seed_delta"] for obj in OBJECTS])
    result = dict(mean_low_gain=float(d.mean()), mean_low_positive_on_both=bool((d.mean(1) > 0).all()),
                  seed_joint_wins=int((d > 0).all(0).sum()),
                  worst_full_change=min(full[obj]["paired"]["scratch"]["delta"] for obj in OBJECTS))
    result["clears_initial_gate"] = (result["mean_low_gain"] >= 0.02 and
                                     result["mean_low_positive_on_both"] and result["seed_joint_wins"] >= 2
                                     and result["worst_full_change"] >= -0.01)
    return result


def pretraining(folder, arms):
    return {arm: [read(folder / f"{arm}_{seed}_ssl.json") for seed in SEEDS] for arm in arms}


def summarize_architecture(folder, base, expected_shape, fingerprint, labels, rows):
    protocol = read(folder / "protocol.json")
    if tuple(protocol["patch_shape"]) != expected_shape:
        raise ValueError(f"{folder.name} has unexpected patch shape {protocol['patch_shape']}")
    expected = protocol.get("transfer_manifest_sha256", protocol.get("manifest_sha256", fingerprint))
    if expected != fingerprint:
        raise ValueError(f"{folder.name} refers to a different evaluation manifest")
    arms, matched_missing = selected_arms(folder, base)
    branches, support, runs, samples = evaluate(folder, arms, labels, rows)
    objectives = [arm for arm in base if arm != "scratch"]
    data = dict(protocol=protocol, arms=list(arms), matched_missing=matched_missing,
                branches=branches, transfer_metadata=runs, pretraining=pretraining(folder, objectives),
                gates={arm: scale_up(branches, arm) for arm in objectives})
    return data, support, samples


def cross_architecture(cubic, thin, boots):
    differences = {}
    for budget in BUDGETS:
        b, t = [x["branches"] for x in (cubic, thin)]
        for arm in ("scratch", "outpaint"):
            for seed in SEEDS:
                tag = name(arm, seed, budget)
                steps = [model["transfer_metadata"][tag]["steps"] for model in (cubic, thin)]
                if steps[0] != steps[1]:
                    raise ValueError(f"Unmatched downstream update counts for {tag}")
        outpaint, scratch = [f"{objective}_{budget}_tune" for objective in ("outpaint", "scratch")]
        rows = {}
        for obj in OBJECTS:
            d = np.asarray(t[outpaint][obj]["seed_ap"]) - b[outpaint][obj]["seed_ap"]
            d0 = np.asarray(t[scratch][obj]["seed_ap"]) - b[scratch][obj]["seed_ap"]
            boot = boots["thin"][outpaint][obj] - boots["cubic"][outpaint][obj]
            boot0 = boots["thin"][scratch][obj] - boots["cubic"][scratch][obj]
            rows[obj] = dict(
                outpaint=dict(delta=float(d.mean()), seed_delta=d.tolist(),
                              ci95=np.nanquantile(boot, [.025, .975]).tolist()),
                scratch=dict(delta=float(d0.mean()), seed_delta=d0.tolist(),
                             ci95=np.nanquantile(boot0, [.025, .975]).tolist()),
                gain_over_scratch=dict(delta=float((d - d0).mean()), seed_delta=(d - d0).tolist(),
                                       ci95=np.nanquantile(boot - boot0, [.025, .975]).tolist()),
            )
        differences[budget] = rows
    return differences


def summarize():
    manifest_path = OUT / "manifest.json"
    manifest = read(manifest_path)
    fingerprint = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    rows = manifest["eval"]
    lo, hi = manifest["eval_core"]
    labels = np.load(OUT / "eval_label.npy", mmap_mode="r")[:, lo:hi, lo:hi]
    if len(rows) != len(labels) or set(np.unique(labels)) != {0, 1, 2}:
        raise ValueError("Expected the locked evaluation manifest and masks")
    cubic, support, cubic_samples = summarize_architecture(RUN, ARMS, (8, 8, 8), fingerprint, labels, rows)
    thin, thin_support, thin_samples = summarize_architecture(
        THIN_RUN, ("scratch", "outpaint"), (4, 8, 8), fingerprint, labels, rows)
    if support != thin_support:
        raise ValueError("Transformer variants were not evaluated on identical pixels")
    return dict(
        transfer_manifest_sha256=fingerprint, eval_core=[lo, hi],
        seeds=list(SEEDS), donor_crops={"low": sum(r["low"] for r in manifest["train"]),
                                                        "full": len(manifest["train"])},
        support=support, bootstrap={"blocks_pixels": 1024, "replicates": RESAMPLES,
                                    "unit": "physical spatial block", "same_weights_within_scroll": True},
        architectures={"cubic": cubic, "thin": thin},
        cross_architecture=cross_architecture(cubic, thin, {"cubic": cubic_samples, "thin": thin_samples}),
    )


def fmt(value):
    return f"{value:.4f}"


def interval(row):
    return f"{row['delta']:+.4f} [{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}]"


def describe_ssl(rows):
    """Read the recorded final training, validation and wrong-context losses."""
    fields = []
    for key in ("training_loss", "validation_loss", "wrong_context_loss", "zero_loss"):
        vals = []
        for record in rows:
            value = record.get(key)
            if isinstance(value, list) and value:
                value = value[-1]
                if isinstance(value, list):
                    value = value[-1]
            if isinstance(value, (int, float)):
                vals.append(value)
        fields.append(fmt(float(np.mean(vals))) if len(vals) == len(rows) else "—")
    return fields


def render(result):
    budgets = result["donor_crops"]
    variants = result["architectures"]
    labels = {"cubic": "8×8×8", "thin": "4×8×8"}
    passed = [f"{labels[k]} {arm}" for k, model in variants.items()
              for arm, gate in model["gates"].items() if gate["clears_initial_gate"]]
    take = ("The existing scale-up gate passed for " + ", ".join(passed) + ".") if passed else (
        "None of the transformer pretraining objectives met the existing scale-up gate.")
    lines = [
        "# Transformer CT pretraining and ink transfer",
        "",
        take,
        "",
        "The patch shapes below are given as depth × row × column. The 4×8×8 model samples a "
        "16-plane observed surface stack at four depth tokens. The 8×8×8 model uses two depth "
        "tokens. Their direct comparison matches downstream update count and label budget. The "
        "4×8×8 model processes twice as many tokens per stack and uses more attention compute.",
        "",
        f"The low and full donor budgets used {budgets['low']} and {budgets['full']} labelled crops. "
        "Comparisons pair random seeds and score the same certainty-masked pixels.",
        "",
        "| Target scroll | Evaluation crops | Spatial blocks | Certainty-masked pixels | Labelled area (cm²) | Ink prevalence |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for obj, q in result["support"].items():
        lines.append(f"| {obj} | {q['crops']} | {q['blocks']} | {q['marked_pixels']:,} | "
                     f"{q['marked_area_cm2']:.3f} | {q['prevalence']:.3f} |")
    lines.extend([
        "",
        "## Held-out average precision",
        "",
        f"Mean AP averages seeds {', '.join(map(str, SEEDS))}. Brackets give 95% intervals from "
        f"{RESAMPLES} paired spatial-block resamples within each target scroll. The bootstrap uses "
        "1,024-pixel physical blocks and quantile-binned AP, with the same block draws for each arm "
        "and fixed seed. The intervals reflect spatial sampling within two objects.",
        "",
        "| Patch shape | Budget | Arm | Target | Seed 0 | Seed 1 | Seed 2 | Mean AP | Δ vs own scratch [95%] | Δ vs own compute-matched scratch [95%] |",
        "|---|---|---|---|---:|---:|---:|---:|---|---|",
    ])
    for variant, model in variants.items():
        for budget in BUDGETS:
            for arm in model["arms"]:
                for obj in OBJECTS:
                    entry = model["branches"][f"{arm}_{budget}_tune"][obj]
                    deltas = [interval(entry["paired"][ref]) if ref in entry["paired"] else "—"
                              for ref in ("scratch", "matched")]
                    cells = (labels[variant], budget, arm, obj, *(fmt(value) for value in entry["seed_ap"]),
                             fmt(entry["ap"]), *deltas)
                    lines.append("| " + " | ".join(cells) + " |")
    absent = [labels[k] for k, x in variants.items() if x["matched_missing"]]
    if absent:
        lines.extend(["", "Complete compute-matched comparison unavailable for " + ", ".join(absent) + "."])
    lines.extend([
        "",
        "## Thinner depth tokens at equal update count",
        "",
        "The outpaint column compares the two fine-tuned outpaint models directly. The last column "
        "subtracts the corresponding thin-minus-cubic difference in same-schedule scratch, so it "
        "measures the difference in outpainting gains over each architecture’s own scratch result.",
        "",
        "| Budget | Target | Thin − cubic outpaint [95%] | Thin − cubic scratch [95%] | Thin − cubic outpainting gain [95%] |",
        "|---|---|---|---|---|",
    ])
    for budget, rows in result["cross_architecture"].items():
        for obj, d in rows.items():
            lines.append("| " + " | ".join((budget, obj, *(interval(d[key])
                         for key in ("outpaint", "scratch", "gain_over_scratch")))) + " |")
    lines.extend([
        "",
        "## Existing scale-up gate",
        "",
        "Compare with supervised scratch at the same fine-tuning schedule. Require at least +0.020 "
        "mean low-budget macro AP, positive low-budget mean gains on both targets, low-budget wins on "
        "both targets in at least two seeds, and a full-budget loss no larger than 0.010 on either target. "
        "The compute-matched scratch comparison appears in the transfer table.",
        "",
        "| Patch shape | Pretraining | Low-budget macro Δ | Positive on both | Joint seed wins | Worst full-budget Δ | Gate |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for variant, model in variants.items():
        for arm, gate in model["gates"].items():
            lines.append(f"| {labels[variant]} | {arm} | {gate['mean_low_gain']:+.4f} | "
                         f"{'yes' if gate['mean_low_positive_on_both'] else 'no'} | "
                         f"{gate['seed_joint_wins']}/{len(SEEDS)} | {gate['worst_full_change']:+.4f} | "
                         f"{'pass' if gate['clears_initial_gate'] else 'fail'} |")
    lines.extend([
        "", "## Architecture and training compute", "",
        "| Patch shape | Width | Blocks | Heads | Encoder parameters | SSL updates | Scratch or SSL transfer updates |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for variant, model in variants.items():
        cfg = model["protocol"]
        fields = [cfg[key] for key in ("embedding_dim", "encoder_blocks", "heads",
                                      "encoder_parameters", "pretrain_steps", "ink_steps")]
        lines.append("| " + " | ".join((labels[variant], *(f"{v:,}" for v in fields))) + " |")
    if any("matched" in model["arms"] for model in variants.values()):
        lines.extend([
            "",
            "The timed scratch arm receives additional supervised updates for the longest SSL wall time "
            "among objectives within its patch shape and seed. The table gives the measured durations.",
            "",
            "| Patch shape | Donor budget | Supervised updates by seed | Requested extra time, mean (s) | Actual extra time, mean (s) |",
            "|---|---|---|---:|---:|",
        ])
        for variant, model in variants.items():
            if "matched" not in model["arms"]:
                continue
            for budget in BUDGETS:
                runs = [model["transfer_metadata"][name("matched", seed, budget)] for seed in SEEDS]
                steps = ", ".join(f"{r['steps']:,}" for r in runs)
                requested = np.mean([r["extra_seconds_requested"] for r in runs])
                actual = np.mean([r["extra_seconds_actual"] for r in runs])
                lines.append(f"| {labels[variant]} | {budget} | {steps} | {requested:.1f} | {actual:.1f} |")

    lines.extend([
        "",
        "## Pretraining losses",
        "",
        "Final batch and held-out losses are averaged across seeds within each objective. Native "
        "inpainting uses a central cube as its target. Surface outpainting predicts the hidden "
        "4×4 lateral means at each depth in the exterior of a registered surface stack. Wrong-context "
        "validation swaps in a different held-out context from the same object. The zero prediction "
        "uses the observed-context normalization. Losses describe each objective on its own targets.",
        "",
        "| Patch shape | Objective | Final training loss | Held-out loss | Wrong-context loss | Zero loss |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for variant, model in variants.items():
        for arm, rows in model["pretraining"].items():
            lines.append("| " + " | ".join([labels[variant], arm, *describe_ssl(rows)]) + " |")
    lines.extend([
        "",
        "The summary includes per-seed AUROC, paired differences, training metadata and both protocols. "
        "[Machine-readable summary](transformer_run/summary.json) · "
        "[8×8×8 protocol](transformer_run/protocol.json) · [4×8×8 protocol](transformer_thin_run/protocol.json)",
    ])
    return "\n".join(lines) + "\n"


def main():
    result = summarize()
    (RUN / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    REPORT.write_text(render(result))
    print(REPORT)


if __name__ == "__main__":
    main()
