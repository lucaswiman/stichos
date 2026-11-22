"""Plot the 31 full-search rearrangement maxima alongside each measured maximum."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/depthscan/ocr_search"


def layout_means(stage, select):
    values = []
    if stage == "stress":
        files = sorted((OUT.parent / "adaptation_stress/layouts").glob("*.json"))
    else:
        files = sorted((OUT / stage).glob("*.json"))
    for path in files:
        payload = json.loads(path.read_text())
        if stage == "stress":
            unit, model = path.stem.split("_", 1)
            doc = dict(unit=unit, model=model, rows=payload)
        else:
            doc = payload
        if select(doc):
            for item in doc["rows"]:
                strengths = np.asarray(item["strengths"])
                n = strengths.shape[1]
                contrasts = (strengths - strengths.mean(axis=1, keepdims=True)) * n / (n - 1)
                values.append(contrasts.mean(axis=0))
    return np.max(values, axis=0)


def plot():
    groups = [
        ("1447 · near sheet, correct order", "controls", lambda d: abs(d["k"]) < 4 and d["order"] == "up"),
        ("1447 · near sheet, reversed", "controls", lambda d: abs(d["k"]) < 4 and d["order"] == "down"),
        ("1447 · far from sheet", "controls", lambda d: abs(d["k"]) > 30),
        ("1447 · raw Argus, AP 0.670", "stress", lambda d: d["unit"] in ("w058","w060") and d["model"] == "argus"),
        ("1447 · adapted Argus, AP 0.469", "stress", lambda d: d["unit"] in ("w058","w060") and d["model"] == "extend1_050"),
        ("1451 · 9.6 µm, three detectors", "1451", lambda d: True),
        ("0841 · 2.4 µm, Hecate control", "native_control", lambda d: True),
        ("1451 · 2.4 µm, Hecate pilot", "native", lambda d: True),
    ]
    # Summaries are written only after verifying the complete manifest for each search.
    for stage in set(g[1] for g in groups):
        summary = OUT.parent / "adaptation_stress.json" if stage == "stress" else OUT / f"{stage}_summary.json"
        if not summary.is_file():
            raise FileNotFoundError(f"Missing completed {stage} summary")
    fig, ax = plt.subplots(figsize=(9.1, 5.0), layout="constrained")
    rng = np.random.default_rng(841)
    for i, (_, stage, select) in enumerate(groups):
        vals = layout_means(stage, select)
        ax.scatter(vals[1:], i + rng.uniform(-0.16, 0.16, len(vals) - 1), color="#66839a",
                   alpha=0.62, s=19, linewidths=0, label="Rearranged" if i == 0 else None)
        ax.scatter([vals[0]], [i], color="#ab4324", edgecolors="white", s=83, marker="D",
                   zorder=3, label="Intact" if i == 0 else None)
    ax.set_yticks(range(len(groups)), [q[0] for q in groups])
    ax.invert_yaxis()
    ax.axvline(0, color="#999999", lw=0.9)
    ax.grid(axis="x", color="#e0e2e4", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Best mean letter score across settings within each search")
    ax.set_title("Intact ink maps compared with 31 rearrangements", loc="left", pad=15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, ncol=2)
    ax.spines[["left","top","right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    fig.savefig(OUT / "calibration.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    plot()
