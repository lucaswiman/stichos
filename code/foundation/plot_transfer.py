"""Plot paired ink-transfer changes on the two locked scrolls at low donor-label budget."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

OUT=Path(__file__).resolve().parents[2]/"outputs/foundation"


def main():
    surface=json.loads((OUT/"surface_5000_400/summary.json").read_text())["branches"]
    volume=json.loads((OUT/"volume_summary.json").read_text())["branches"]
    rows=[("Surface · coarse centre","coarse",surface),("Surface · detailed centre","centre",surface),
          ("Surface · exterior band","outpaint",surface),("Volume · centre cube","cube",volume),
          ("Volume · displaced cube","displaced",volume),("Volume · eight holes","multihole",volume),
          ("Volume · deposit teacher","deposit",volume)]
    fig,axes=plt.subplots(1,2,sharex=True,sharey=True,figsize=(9,4.15),layout="constrained")
    for ax,obj,name,color in zip(axes,("PHerc0841","PHerc1447"),("PHerc. 841","PHerc. 1447"),("#265e87","#ac4e24")):
        ax.axvline(0,color="#505050",linewidth=1)
        for i,(_,arm,group) in enumerate(rows):
            result=group[f"{arm}_low_tune"][obj]
            delta=result["ap"]-group["scratch_low_tune"][obj]["ap"]
            lo,hi=result.get("interval",result.get("bootstrap_delta_interval"))
            ax.hlines(i,lo,hi,color=color,alpha=.85,linewidth=1.8)
            ax.plot(delta,i,"o",color=color,markersize=6)
        ax.set_title(name)
        ax.set_xlabel("Change in ink average precision")
        ax.set_yticks(range(len(rows)),[name for name,_,_ in rows])
        ax.tick_params(axis="both",length=0,pad=5)
        ax.grid(axis="x",linestyle=":",alpha=.3)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%+.2f"))
    axes[0].invert_yaxis()
    fig.suptitle("Pretraining gain over supervised training from scratch\n10% of donor regions · three seeds · 95% paired spatial intervals",fontsize=13)
    fig.savefig(OUT/"transfer.png",dpi=160)


if __name__=="__main__":
    main()
