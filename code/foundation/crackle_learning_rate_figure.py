"""Compare matched loss and ranking trajectories for the two crackle seeds."""
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from crackle_learning_rate import RATES, RUN


def main():
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, sharey="row", layout="constrained")
    metrics = [("validation_loss","Validation loss"), ("validation_ap","Validation average precision"),
               ("fixed_train_loss","Loss on fixed training crops")]
    colors = {"1e-4":"#933d15","3e-5":"#00776c","1e-5":"#345da0"}
    for col,seed in enumerate((0,1)):
        axes[0,col].set_title(f"Seed {seed}")
        for rate in RATES:
            d = json.loads((RUN/f"seed{seed}_{rate}.json").read_text())
            h=d["history"]
            for j,(key,label) in enumerate(metrics):
                ax=axes[j,col]
                ax.plot([v["step"] for v in h],[v[key] for v in h],color=colors[rate],lw=1.05)
                if j==1:
                    v=next(v for v in h if v["step"]==d["selected"])
                    ax.scatter(v["step"],v[key],color=colors[rate],edgecolors="white",s=36,linewidth=.7,zorder=5)
        for j,(_,label) in enumerate(metrics):
            ax=axes[j,col]
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.18)
            if col==0:
                ax.set_ylabel(label)
        axes[2,col].set_xlabel("Training updates")
        axes[2,col].set_xticks([0,3000,6000,9000,12000])
    handles=[Line2D([],[],color=colors[r],label=r) for r in RATES]
    handles.append(Line2D([],[],color="#52565b",marker="o",lw=0,label="Selected checkpoint"))
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False,title="Peak learning rate")
    fig.savefig(RUN/"learning_curves.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()

