"""Plot the optimizer checks and quantify paired differences in ink ranking."""

import json

import matplotlib.pyplot as plt
import numpy as np
from plane_convergence import OUT, SIZES, SOURCE, START
from plane_depth_report import grouped_draws
from plane_joint_report import grouped, tile_layout
from plane_scale_train import write_json


def read(path):
    return json.loads(path.read_text())


def paired(left, right, historical=False):
    keys = sorted(left)
    assert keys == sorted(right)
    delta = np.array([right[k] - left[k] for k in keys])
    rng = np.random.default_rng(81152)
    if historical:
        mean, draws = grouped_draws(tile_layout(keys), delta[:, None], rng, size=20000)
        mean, draws = mean.item(), draws[:, 0]
    else:
        mean = delta.mean()
        draws = delta[rng.integers(len(keys), size=(20000, len(keys)))].mean(1)
    return {
        "difference_points": 100 * mean,
        "interval_points": (100 * np.quantile(draws, [0.025, 0.975])).tolist(),
    }


def figure():
    original = read(SOURCE / "curve.json")
    first = read(OUT / "continuation.json")
    patient = read(OUT / "patient/continuation.json")
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), sharex=True, layout="constrained")
    paths = [
        (original["history"], "", "Original rate", "#788389"),
        (first["history"], "_constant", "Original rate continued", "#323f47"),
        (first["history"], "_decay", "Earlier rate reduction", "#bf6c42"),
        (patient["history"], "_decay", "Wait for plateau at both rates", "#166580"),
    ]
    for col, size in enumerate(SIZES):
        for j, target in enumerate(("Curvature", "Relief")):
            ax = axes[j, col]
            for history, suffix, legend, color in paths:
                k = size + suffix
                rows = [
                    row
                    for row in history
                    if row["step"] >= 60500 and k in row["validation"]
                ]
                steps = np.array([r["step"] for r in rows])
                loss = np.array([r["validation"][k][j] for r in rows])
                ax.plot(steps / 1000, loss, color=color, lw=1.4, label=legend)
            ax.axvline(START / 1000, color="black", alpha=0.32, ls="--", lw=0.8)
            ax.grid(alpha=0.13)
            ax.spines[["right", "top"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(target + " loss")
            if j == 0:
                ax.set_title(
                    "1.01M parameters" if size == "medium" else "4.36M parameters"
                )
            else:
                ax.set_xlabel("Optimizer updates (thousands)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / "convergence.png", dpi=165)
    plt.close(fig)


def report_differences():
    result = {}
    separation = read(OUT / "historical_separation.json")["tiles"]
    guard = sorted(
        k
        for k, v in separation.items()
        if v["mesh_valid"] == v["sites"] and v["min_um"] > 450
    )
    for size in SIZES:
        old = read(OUT / f"ink_{size}_76800.json")["assays"]
        new = read(OUT / "patient" / f"ink_{size}_plateau.json")["assays"]
        result[size] = {}
        for name in old:
            d = old[name]["donor"]["blocks"]
            result[size][name] = {
                "fit_donor_vs_local_at_76800": paired(
                    d, old[name]["local"]["blocks"], name == "historical861"
                ),
                "donor_76800_to_final": paired(
                    d, new[name]["donor"]["blocks"], name == "historical861"
                ),
            }
        for tag, assays in (("76800", old), ("final", new)):
            raw = assays["historical861"]
            blocks = {
                h: {k: raw[h]["blocks"][k] for k in guard} for h in ("local", "donor")
            }
            result[size]["spatially_screened_" + tag] = {
                h: grouped(np.array(list(v.values())), tile_layout(guard))
                for h, v in blocks.items()
            }
            result[size]["spatially_screened_" + tag].update(
                {
                    "pairs": sum(separation[k]["pairs"] for k in guard),
                    "tiles": len(guard),
                    "paired_change": paired(blocks["donor"], blocks["local"], True),
                }
            )
    write_json(OUT / "ink_differences.json", result)


if __name__ == "__main__":
    figure()
    report_differences()
