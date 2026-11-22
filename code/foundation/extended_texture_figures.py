"""Show fixed-validation learning curves and prespecified fresh Paris 4 examples."""
import json
import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from longer_texture import RUN


def main():
    fig,axes = plt.subplots(1,2,figsize=(9,3.4),layout="constrained")
    for ax, key, label in zip(axes,["validation_ap","validation_loss"],["Validation average precision","Validation loss"]):
        for seed, color in [(0,"#24638a"),(1,"#ae5329")]:
            run=json.loads((RUN/f"crackle_{seed}.json").read_text())
            series=run["history"]
            x=[r["step"] for r in series]
            y=[r[key] for r in series]
            ax.plot(x,y,color=color,lw=1.5,label=f"Seed {seed}")
            i=x.index(run["selected"])
            ax.scatter(x[i],y[i],color=color,edgecolor="white",linewidth=.7,s=50,zorder=3)
        ax.set_xlabel("Additional training updates")
        ax.set_ylabel(label)
        ax.grid(alpha=.2,axis="y")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xticks([0,4000,8000,12000])
    axes[0].legend(frameon=False)
    fig.savefig(RUN/"learning_curves.png",dpi=155)
    plt.close(fig)
    paths=sorted(RUN.glob("example_*.npz"))
    assert len(paths)==3
    fig,axes=plt.subplots(3,4,figsize=(10,7.8),layout="constrained")
    for i,path in enumerate(paths):
        with np.load(path) as d:
            ct=d["ct"]
            low,high=np.percentile(ct[ct>0],[1,99])
            gray=np.clip((ct.astype("float32")-low)/max(1,high-low),0,1)
            axes[i,0].imshow(gray,cmap="gray",vmin=0,vmax=1)
            overlay=np.repeat(gray[...,None],3,axis=2)
            for mask,color in [(d["pos"],[1,.55,.12]),(d["neg"],[.20,.70,.90])]:
                overlay[mask]=.55*overlay[mask]+.45*np.array(color)
            axes[i,1].imshow(overlay)
            for ax,k in zip(axes[i,2:],["previous","extended"]):
                score=d[k]
                mask=cv2.resize((ct>0).astype("uint8"),score.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
                ref=np.sort(score[mask]);rank=np.searchsorted(ref,score)/len(ref)
                handle=ax.imshow(np.ma.masked_where(~mask,rank),cmap="magma",vmin=0,vmax=1)
            axes[i,0].set_ylabel("…"+path.stem.split("_")[1][-6:])
            for ax in axes[i]:
                ax.set_xticks([])
                ax.set_yticks([])
    for ax,title in zip(axes[0],["Surface CT","Released marks","Previous training","Further training"]):
        ax.set_title(title,fontsize=11)
    axes[2,1].legend(handles=[Patch(color="#ff8d22",label="Ink"),Patch(color="#36b2ea",label="Bare")],
                     ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.01),fontsize=8)
    fig.colorbar(handle,ax=axes[2,2:],orientation="horizontal",shrink=.86,aspect=37,
                 ticks=[0,.5,1],label="Score percentile within each tile")
    fig.savefig(RUN/"prospective_tiles.jpg",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()

