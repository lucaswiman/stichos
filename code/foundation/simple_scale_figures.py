"""Plot fixed-validation convergence and the original registered CT examples."""
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from original_crackle_data import OUT as ORIGINAL
from simple_scale import ARMS, RUN


def curves():
    colors = {"longer":"#235478", "larger":"#b95a26", "rotated":"#008065"}
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6), sharex=True, layout="constrained")
    for col, (task, title) in enumerate([("crackle","Ink texture"),("face","Writing face")]):
        axes[0,col].set_title(title, fontweight="bold")
        for arm in ARMS:
            histories = [json.loads(f.read_text())["history"] for f in sorted(RUN.glob(f"{task}_{arm}_*.json"))]
            x = [v["step"] for v in histories[0]]
            for row, metric in enumerate(["validation_loss","validation_ap"]):
                ax = axes[row,col]
                y = np.array([[v[metric] for v in h] for h in histories])
                ax.plot(x, y.mean(0), marker="o", markersize=3, lw=2.1, color=colors[arm], label=arm.title())
                ax.grid(axis="y", alpha=.2)
                ax.spines[["top","right"]].set_visible(False)
        axes[1,col].set_xlabel("Additional training updates")
        axes[1,col].set_xticks([0,600,1200,1800])
    axes[0,0].set_ylabel("Validation loss")
    axes[1,0].set_ylabel("Validation average precision")
    axes[1,0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(RUN / "learning_curves.png",dpi=145)
    plt.close(fig)


def pictures():
    selected = json.loads((RUN / "selection.json").read_text())["preferred"]["crackle"]
    results = json.loads((RUN / "texture_results.json").read_text())["historical_auroc"]
    fig, axes = plt.subplots(2, 4, figsize=(10.7, 5.7), layout="constrained")
    for i, (name, letter) in enumerate([("pi","π"),("sigma","σ")]):
        orig = dict(np.load(ORIGINAL / f"{name}_native_map.npz"))
        alt = dict(np.load(RUN / f"{name}_preferred.npz"))
        a, b = np.percentile(orig["image"], [1,99])
        for ax in axes[i,:2]:
            ax.imshow(orig["image"],cmap="gray",vmin=a,vmax=b)
        axes[i,1].contour(orig["reference"],levels=[.5],colors=["#ffbc59"],linewidths=.8)
        for ax, img, tag in zip(axes[i,2:], [orig,alt], ["original",selected]):
            ref = np.sort(img["score"][orig["eligible"]])
            rank = np.searchsorted(ref,img["score"])/len(ref)
            handle = ax.imshow(rank,cmap="magma",vmin=0,vmax=1)
            ax.set_xlabel(f"AUROC {results[tag][name]:.3f}",fontsize=9)
        axes[i,0].set_ylabel(letter,fontsize=16)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0],["Original CT","Historical outline","Original detector",
                                   f"{selected.title()} training"]):
        ax.set_title(title,fontsize=11)
    fig.colorbar(handle, ax=axes[:,2:], location="bottom",shrink=.72,aspect=42,
                 label="Score percentile within the evaluated region",ticks=[0,.5,1],format=lambda x,_:f"{x*100:.0f}")
    fig.savefig(RUN / "historical_comparison.jpg",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    curves()
    pictures()

