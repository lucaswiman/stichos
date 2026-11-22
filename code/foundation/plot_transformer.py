"""Plot low-label ink gains against each model's architecture-matched scratch control."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter


OUT = Path(__file__).resolve().parents[2] / "outputs/foundation"


def load(name):
    return json.loads((OUT / name).read_text())


def main():
    basic = load("transformer_run/summary.json")["architectures"]
    joint = load("joint_transformer.json")["models"]
    depth = load("transformer_depth_run/summary.json")
    rows = ["8³ · surface outpainting", "4 × 8 × 8 · surface outpainting",
            "8³ · missing cube", "8³ · joint objectives", "4³ → 8³ · joint objectives",
            "4 × 8 × 8 · outpainting + raw CT readout"]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10.0, 4.1), layout="constrained")
    for ax, obj, color in zip(axes, ("PHerc0841", "PHerc1447"), ("#1a6382", "#a14f2e")):
        vals = []
        for kind, arm in (("cubic","outpaint"), ("thin","outpaint"), ("cubic","cube")):
            rec = basic[kind]["branches"][f"{arm}_low_tune"][obj]["paired"]["scratch"]
            vals.append((rec["delta"], rec["ci95"]))
        for family in ("plain", "nested"):
            rec = joint[family]["comparisons"]["low"]["scratch"][obj]
            vals.append((rec["mean"], rec["interval"]))
        rec = depth["comparisons"]["outpaint_skip minus scratch_skip"]["low"][obj]
        vals.append((rec["delta"], rec["ci95"]))
        ax.axvline(0, color="#646464", lw=1)
        for y, (mean, bounds) in enumerate(vals):
            ax.hlines(y, *bounds, color=color, lw=1.7)
            ax.scatter(mean, y, color=color, s=32, zorder=2)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_title(obj, loc="center", weight="bold", fontsize=11)
        ax.xaxis.set_major_locator(MultipleLocator(.05))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%+.2f"))
        ax.grid(axis="x", color="#e4e4e4", linestyle=":")
        ax.tick_params(length=0, pad=5)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.set_xlabel("Change in ink average precision")
    axes[0].invert_yaxis()
    fig.suptitle("Ink transfer with one labelled region per donor scroll\n"
                 "Gain over the same transformer trained from scratch · three seeds · 95% spatial intervals",
                 fontsize=13)
    fig.savefig(OUT / "transformer_transfer.png", dpi=155)


if __name__ == "__main__":
    main()
