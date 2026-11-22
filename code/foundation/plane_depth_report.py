"""Report paired spatial comparisons conditional on the specimen and seed panel."""

import argparse
import json

import numpy as np
from plane_depth_probe import ARMS, DEPTH_CACHE, OBJECTS, OUT, RANDOM
from plane_joint_report import tile_layout


SEEDS = (31, 79)
BUDGETS = (9600, 19200)
LABELS = {
    "native3": "Native 3",
    "fixed3": "Fixed 3",
    "token3": "Token 3",
    "token11": "Token 11",
    "token11_thin": "Token 11 on 3",
    "token11_clipdepth": "Token 11 clipped depth",
    "legacy_joint": "Archived joint",
    "random_channels": "Random channels",
    "random_token3": "Random token 3",
    "random_token11": "Random token 11",
    "chance": "Chance",
}
PLANNED_CONTRASTS = (
    ("fixed3", "native3"),
    ("token3", "fixed3"),
    ("token11", "token3"),
    ("token11", "token11_thin"),
    ("token11", "token11_clipdepth"),
    ("token11_clipdepth", "token11_thin"),
    ("token11_thin", "token3"),
    ("fixed3", "random_channels"),
    ("native3", "random_channels"),
    ("token3", "random_token3"),
    ("token11", "random_token11"),
    ("token11_thin", "random_token3"),
    ("token11", "legacy_joint"),
    ("legacy_joint", "native3"),
    ("native3", "chance"),
    ("fixed3", "chance"),
    ("token3", "chance"),
    ("token11", "chance"),
    ("token11_thin", "chance"),
)


def grouped_draws(groups, values, rng, size=5000):
    """Equal-weight segments, resampled tiles within each segment, common draws across arms."""
    segments = np.unique(groups)
    segment_choices = rng.integers(len(segments), size=(size, len(segments)))
    draws = np.zeros((size, values.shape[1]))
    means = []
    for i, group in enumerate(segments):
        tiles = values[groups == group]
        means.append(tiles.mean(0))
        for j in range(len(segments)):
            rows = segment_choices[:, j] == i
            counts = rng.multinomial(
                len(tiles), np.full(len(tiles), 1 / len(tiles)), size=rows.sum()
            )
            draws[rows] += (counts @ tiles) / (len(segments) * len(tiles))
    return np.mean(means, axis=0), draws


def summary(methods, means, draws):
    means = np.asarray(means)
    indices = {method: i for i, method in enumerate(methods)}
    comparisons = {}
    for left, right in PLANNED_CONTRASTS:
        if left not in indices or right not in indices:
            continue
        a, b = indices[left], indices[right]
        comparisons[f"{left}_minus_{right}"] = {
            "difference": float(means[a] - means[b]),
            "interval": np.quantile(draws[:, a] - draws[:, b], [0.025, 0.975]).tolist(),
        }
    return {"scores": dict(zip(methods, means.tolist(), strict=True)), "contrasts": comparisons}


def results(step, partial):
    planned = (*ARMS, "legacy_joint", *RANDOM)
    if step == 19200:
        planned = (*planned, "token11_thin", "token11_clipdepth")
    methods, missing, runs = [], [], {}
    for arm in planned:
        files = [
            OUT / f"seed_{seed}" / f"ink_{arm}_{0 if arm in RANDOM else step}.json"
            for seed in SEEDS
        ]
        missing.extend(str(p.relative_to(OUT)) for p in files if not p.is_file())
        if all(p.is_file() for p in files):
            methods.append(arm)
            for seed, p in zip(SEEDS, files, strict=True):
                run = json.loads(p.read_text())
                assert (run["seed"], run["arm"], run["step"]) == (
                    seed, arm, 0 if arm in RANDOM else step
                )
                runs[seed, arm] = run
    if missing and not partial:
        raise FileNotFoundError(f"Missing frozen scores at {step} updates: {missing}")
    if not runs:
        return {"missing": missing, "methods": [], "rows": {}}
    example = next(iter(runs.values()))
    assert all(run["cohort"] == example["cohort"] for run in runs.values())
    methods.append("chance")
    rows = {}
    per_metric = {"material": [], "histogram": []}
    rng = np.random.default_rng(20568)
    for obj in (*OBJECTS, "Paris4"):
        target = example["specimens"][obj]
        for name in ("hard",) if obj == "Paris4" else ("material", "histogram"):
            keys = sorted(target[name]["tiles"])
            groups = tile_layout(keys)
            values_by_seed = []
            for seed in SEEDS:
                values = []
                for arm in methods[:-1]:
                    rec = runs[seed, arm]["specimens"][obj][name]
                    assert sorted(rec["tiles"]) == keys and rec["pairs"] == target[name]["pairs"]
                    values.append([rec["tiles"][k] for k in keys])
                values_by_seed.append(np.stack([*values, np.full(len(keys), 0.5)], axis=1))
            means, draws = grouped_draws(groups, np.mean(values_by_seed, axis=0), rng)
            rows[obj + "_" + name] = {
                "pairs": target[name]["pairs"],
                "tiles": len(keys),
                "segments": len(np.unique(groups)),
                **summary(methods, means, draws),
                "seed_scores": {
                    str(seed): dict(zip(methods, [
                        float(np.mean([col[groups == g].mean() for g in np.unique(groups)]))
                        for col in values.T
                    ], strict=True))
                    for seed, values in zip(SEEDS, values_by_seed, strict=True)
                },
            }
            if name in per_metric:
                per_metric[name].append((means, draws))
        if obj != "Paris4":
            ap = {}
            for arm in methods[:-1]:
                values = []
                for seed in SEEDS:
                    rec = runs[seed, arm]["specimens"][obj]
                    assert all(rec[k] == target[k] for k in ("sites", "positives"))
                    values.append(rec["ap"])
                ap[arm] = values
            rows[obj + "_ap"] = {
                "sites": target["sites"],
                "prevalence": target["positives"] / target["sites"],
                "scores": {arm: float(np.mean(values)) for arm, values in ap.items()},
                "seed_scores": {str(seed): {arm: values[i] for arm, values in ap.items()}
                                for i, seed in enumerate(SEEDS)},
            }
    for name, values in per_metric.items():
        means, draws = zip(*values, strict=True)
        rows["macro_" + name] = {
            **summary(methods, np.mean(means, axis=0), np.mean(draws, axis=0)),
            "seed_scores": {
                str(seed): {
                    arm: float(np.mean([
                        rows[f"{obj}_{name}"]["seed_scores"][str(seed)][arm]
                        for obj in OBJECTS
                    ]))
                    for arm in methods
                }
                for seed in SEEDS
            },
        }
    return {"missing": missing, "methods": methods, "cohort": example["cohort"], "rows": rows}


def pretraining_losses(step):
    template = "curve_" + "_".join(ARMS) + ".json"
    histories = {}
    for seed in SEEDS:
        path = OUT / f"seed_{seed}" / template
        if not path.is_file():
            continue
        history = json.loads(path.read_text())["history"]
        window = [row for row in history if step - 1600 < row["step"] <= step]
        if len(window) == 4:
            histories[str(seed)] = {
                a: np.mean([r["validation"][a] for r in window], axis=0).tolist()
                for a in ARMS
            }
    return histories


def geometry():
    manifest = json.loads((DEPTH_CACHE / "sites.json").read_text())
    expected = np.array(manifest["target_offsets_um"])
    checks = list(manifest["files"].values())
    return {
        "target_offsets_um": expected.tolist(),
        "thin_indices": manifest["thin_indices"],
        "lateral_spacing_um": manifest["lateral_spacing_um"],
        "max_depth_rounding_um": max(
            float(np.abs(f["measured_offsets_um"] - expected).max()) for f in checks
        ),
        "max_legacy_thin_normalization_error": max(f["thin_max_abs_error"] for f in checks),
    }


def append_table(lines, header, body):
    lines.extend([
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
        *("| " + " | ".join(row) + " |" for row in body),
        "",
    ])


def headline(data):
    rows = data[9600]["rows"]
    required = ("native3", "fixed3", "token3", "token11")
    if not set(required).issubset(data[9600]["methods"]):
        return []
    material = rows["macro_material"]["scores"]
    histogram = rows["macro_histogram"]["scores"]
    paris = rows["Paris4_hard"]["scores"]
    return [
        f"At 9,600 updates, Token 11 won {material['token11']:.1%} of the "
        f"material-matched comparisons across three specimens, compared with "
        f"{material['token3']:.1%} for Token 3. On the histogram-matched pairs "
        f"the corresponding rates were {histogram['token11']:.1%} and "
        f"{histogram['token3']:.1%}. Token 11 won {paris['token11']:.1%} on Paris 4.",
        "",
    ]


def markdown(data, sampling):
    lines = [
        "# Physical through-plane depth for frozen CT ink readouts",
        "",
        "Matching the physical spacing reduced raw CT reconstruction error. Increasing the input from three to eleven depth tokens produced little change in ink ranking across two seeds and both training budgets. The eleven-plane encoder learned ink-associated signal on histogram-matched pairs. Its advantage over an untrained encoder disappeared when the pairs were matched on four material measurements.",
        "",
        "[Effect sizes by specimen](depth_effect.png) · [Resolution and center-masking experiments](hidden_center/report.md)",
        "",
        *headline(data),
        "Native 3 used pitch-relative axial offsets during pretraining. Fixed 3 used the common physical depths −19.2, 0 and +19.2 µm with the same channel encoder. Token 3 used those depths with explicit depth tokens. Token 11 used eleven depth tokens spanning −48 to +48 µm. The three thin arms used the same three physical planes at inference. Token 11 on 3 refit the readout with only the physical thin planes and the frozen Token 11 weights. Token 11 clipped depth kept the five central planes and repeated the outermost retained plane in the remaining slots on each side. Both probes refit the donor readout after perturbing the input of the same frozen encoder.",
        "",
        "All depth arms used matched curvature and relief targets. Frozen readouts used 144 features pooled at three scales and averaged over four rotations. Sites were eligible when each of the eleven planes had at least 95% nonzero CT support. All original sites and matched pairs passed this check, including 23,445 donor sites, 10,896 donor material pairs and 861 Paris 4 pairs. The archived encoder used its historical three-plane input on the eligible sites. That comparison also includes the historical training protocol and float16 archival rounding.",
        "",
        "Ink supervision used PHerc0814, PHerc0841 and PHerc1667. Material pairs compare annotated ink with bare papyrus matched on CT intensity, local contrast, groove response and through-plane contrast. The material readout selected regularization by leave-one-donor-out validation. Histogram pairs retain the established 0.1-logit caliper and use sitewise logistic readout scores. Paris 4 pairs compare nearby annotated ink with grooved bare papyrus. Pair-rate weights are equal for tiles within segments and for segments within each specimen. Macros weight the three PHerc specimens equally. Paired spatial bootstrap intervals resample segments and tiles and are conditional on specimens and the two training seeds. AP is average precision over the enriched annotated sites.",
        "",
        f"The source layers were rounded to the nearest native depth. The maximum deviation from the requested depths was {sampling['max_depth_rounding_um']:.3f} µm. The center-three reconstructed inputs agreed with the historical normalized cache to {sampling['max_legacy_thin_normalization_error']:.5f} maximum absolute difference.",
        "",
        "[Protocol](protocol.md) · [Frozen evaluation](../../../code/foundation/plane_depth_probe.py) · [Per-seed scores and all paired intervals](results.json) · [Historical benchmark](../curvature_relief/report.md)",
        "",
    ]
    for step, budget in data.items():
        lines.extend([f"## {step:,} pretraining updates", ""])
        if budget["missing"]:
            lines.extend([f"Provisional panel with {len(budget['missing'])} pending frozen evaluations.", ""])
        training = budget["validation"]
        if set(training) == set(map(str, SEEDS)):
            lines.extend([
                "Held-out CT smooth L1 loss averaged over both seeds and the four validation checks ending at this budget.",
                "",
            ])
            append_table(lines, ["Encoder", "Curvature loss", "Relief loss"], [
                [LABELS[a], *(f"{v:.4f}" for v in np.mean([r[a] for r in training.values()], axis=0))]
                for a in ARMS
            ])
        methods, rows = budget["methods"], budget["rows"]
        if not methods:
            continue
        comparisons = [
            (obj + "_" + name, f"{obj}, {name}") for name in ("material", "histogram") for obj in OBJECTS
        ] + [("Paris4_hard", "Paris 4"), ("macro_material", "Macro, material"), ("macro_histogram", "Macro, histogram")]
        append_table(lines, ["Test", "Pairs", *(LABELS[a] for a in methods[:-1])], [
            [title, f"{rows[key]['pairs']:,}" if "pairs" in rows[key] else "—",
             *(f"{rows[key]['scores'][a]:.1%}" for a in methods[:-1])]
            for key, title in comparisons
        ])
        contrast_rows = []
        for a, b in PLANNED_CONTRASTS:
            contrast = f"{a}_minus_{b}"
            aggregates = [rows[k]["contrasts"].get(contrast) for k in ("macro_material", "macro_histogram", "Paris4_hard")]
            if all(aggregates):
                contrast_rows.append([
                    f"{LABELS[a]} − {LABELS[b]}",
                    *[f"{r['difference'] * 100:+.1f} [{r['interval'][0] * 100:+.1f}, {r['interval'][1] * 100:+.1f}]"
                      for r in aggregates],
                ])
        if contrast_rows:
            lines.extend(["Differences are percentage points with 95% paired spatial intervals.", ""])
            append_table(lines, ["Contrast", "Material macro", "Histogram macro", "Paris 4"], contrast_rows)
        append_table(lines, ["Annotated sites", "Sites", "Ink fraction", *(LABELS[a] + " AP" for a in methods[:-1])], [
            [obj, f"{r['sites']:,}", f"{r['prevalence']:.3f}", *(f"{r['scores'][a]:.3f}" for a in methods[:-1])]
            for obj in OBJECTS for r in [rows[obj + "_ap"]]
        ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provisional", action="store_true")
    args = parser.parse_args()
    sampling = geometry()
    data = {step: results(step, args.provisional) for step in BUDGETS}
    for step, budget in data.items():
        budget.update(validation=pretraining_losses(step), geometry=sampling)
    for name, content in (
        ("results.json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
        ("report.md", markdown(data, sampling)),
    ):
        dest = OUT / name
        temp = dest.with_name(name + ".part")
        temp.write_text(content)
        temp.replace(dest)


if __name__ == "__main__":
    main()
