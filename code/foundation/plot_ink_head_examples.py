"""Display the donor-selected DINOvol head on mixed-label Paris 4 patches."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/paris_transfer"
OUT = ROOT / "outputs/foundation"


def rank_map(scores, reference):
    return np.searchsorted(np.sort(reference), scores, side="right") / len(reference)


def main():
    head_dir = OUT / "dino_ink_heads"
    rows = json.loads((DATA / "plan.json").read_text())["rows"]
    groups = json.loads((head_dir / "target_pairs.json").read_text())
    ids = np.array([g["aligned"] for g in groups])
    truth = np.load(DATA / "target_truth.npz")
    assert np.array_equal(ids, truth["index"])
    geom = np.load(DATA / "regions.npz")
    supported = geom["geometry"] & ((geom["points"] >= 3.5) & (geom["points"] <= 115.5)).all(-1).all(1)
    shifted_ids = [[g["aligned"], *g["shifts"]] for g in groups]
    known = truth["known"] & supported[shifted_ids].all(1)
    ink = truth["ink"]
    with np.load(head_dir / "target.npz") as pack, np.load(head_dir / "fixed_readouts.npz") as readout:
        head = (pack["heads"][:, 1, :, :, 0].astype(np.float32) - readout["head_mean"][0]) @ readout["head_weight"][0]
        index = {k: i for i, k in enumerate(pack["index"])}
    logistic = np.load(OUT / "paris_transfer/ps8_native.npz")["scores"][:, 1]
    head_reference = head[[index[k] for k in ids]][known]
    reader_reference = logistic[ids][known]
    cohorts = sorted({rows[i]["cohort"] for i in ids})
    fig, axs = plt.subplots(len(cohorts), 4, figsize=(8.4, 4.8), squeeze=False)
    colors = ["#a9adaf", "#f5efe0", "#201915"]
    for row, cohort in enumerate(cohorts):
        candidates = [j for j, i in enumerate(ids) if rows[i]["cohort"] == cohort]
        mixed_support = np.minimum((known & ink).sum((1, 2)), (known & ~ink).sum((1, 2)))
        j = max(candidates, key=lambda k: mixed_support[k])
        i = ids[j]
        shift = next(s for s in groups[j]["shifts"] if rows[s]["shift_yx"][1] > 0)
        ax = axs[row]
        lab = np.where(known[j], 1 + ink[j].astype(int), 0)
        ax[0].imshow(lab, cmap=ListedColormap(colors), vmin=0, vmax=2, interpolation="nearest")
        ax[0].set_ylabel(cohort.replace("Paris4_", "Paris 4 · ") + f"\nregion {i}", fontsize=10)
        planes = [rank_map(head[index[i]], head_reference), rank_map(head[index[shift]], head_reference),
                  rank_map(logistic[i], reader_reference)]
        for k, (plane, source) in enumerate(zip(planes, [i, shift, i]), start=1):
            image = ax[k].imshow(np.ma.masked_where(~supported[source], plane), vmin=0, vmax=1,
                                 cmap="viridis", interpolation="nearest")
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            for spine in a.spines.values():
                spine.set_visible(False)
    for ax, title in zip(axs[0], ["Published marks", "Selected head", "Head 614 µm away", "Frozen ink reader"]):
        ax.set_title(title, fontsize=11, pad=8)
    fig.subplots_adjust(left=.12, right=.99, top=.84, bottom=.2, wspace=.13, hspace=.10)
    fig.suptitle("DINOvol block 23, head 9 on Paris 4", fontsize=16, y=.97)
    fig.legend([Patch(facecolor=color) for color in colors], ["Unknown", "Background", "Ink"],
               ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(.06, .033), fontsize=9)
    bar = fig.colorbar(image, cax=fig.add_axes([.58,.105,.35,.018]), orientation="horizontal", ticks=[0,.5,1])
    bar.set_label("Score percentile on marked Paris 4 sites", fontsize=9)
    bar.set_ticklabels(["0", "50", "100"])
    fig.savefig(head_dir / "head_examples.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
