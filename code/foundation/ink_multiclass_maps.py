"""Same-reference crops under different class formulations and tile overlaps."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ink_generalization_sites import read
from ink_generalization_score import grid,DY,DX
from ink_generalization_model import volume,crop,norm,tensor
from ink_multiclass import OUT,ARMS,reader
from ink_multiclass_score import SEEDS
from ink_generalization_data import DATA


@torch.inference_mode()
def render(models,vol,y0,x0,size,stride,shift=0):
    # Render the full crop with the neighboring CT context and positive weights everywhere.
    total=np.zeros((size+64,size+64),np.float32)
    weights=np.zeros_like(total)
    a=np.arange(32)-15.5
    weight=np.exp(-(a[:,None]**2+a[None,:]**2)/(2*9**2)).astype("float32")
    centers=[(y,x) for y in range(-16+shift,size+17,stride) for x in range(-16+shift,size+17,stride)]
    for j in range(0,len(centers),48):
        group=centers[j:j+48]
        xx=norm(tensor([crop(vol,y+y0,x+x0) for y,x in group]))
        views=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for m in models:
                for k in (0,2):
                    p=m(xx.rot90(k,(-2,-1))).rot90(-k,(-2,-1)).float().sigmoid()
                    views.append(p[:,16:48,16:48])
        for (y,x),p in zip(group,torch.stack(views).mean(0).cpu().numpy()):
            sy=slice(y+16,y+48);sx=slice(x+16,x+48)
            total[sy,sx]+=p*weight;weights[sy,sx]+=weight
    idx=np.s_[32:32+size,32:32+size]
    return total[idx]/weights[idx]


def selected(i,size=384):
    ct=read(i,"28");mask=read(i,"mask");ink=read(i,"inklabels")
    candidates=[]
    for y in range(256*((ct.shape[0]//5+128+255)//256),ct.shape[0]-size,128):
        for x in range(128,ct.shape[1]-size,128):
            r=np.s_[y:y+size,x:x+size]
            if (mask[r]>240).mean()>.98:
                candidates.append((abs((ink[r]>127).mean()-.22),y,x))
    _,y,x=min(candidates)
    return y,x


def jumps(p):
    # Both axes: mean boundary difference relative to nearby within-core differences.
    edges=[];ordinary=[]
    for a in (p,p.T):
        d=np.abs(np.diff(a[32:-32],axis=1))
        borders=np.arange(32,p.shape[1]-32,32)-1
        edges.append(d[:,borders].mean())
        ordinary.append(np.mean([d[:,borders+k].mean() for k in (-3,-2,2,3)]))
    return float(np.mean(edges)/max(np.mean(ordinary),1e-8))


def main():
    torch.set_num_threads(2)
    fig,axes=plt.subplots(2,5,figsize=(15,6.2),layout="constrained")
    metrics={}
    for row,i in enumerate((4,5)):
        v=volume(i);size=384;y,x=selected(i);sl=np.s_[y:y+size,x:x+size]
        ref=read(i,"inklabels")[sl]
        ct=read(i,"28")[sl]
        axes[row,0].imshow(ct,cmap="gray",vmin=np.percentile(ct,1),vmax=np.percentile(ct,99))
        axes[row,0].set_ylabel(f"Fragment {i}",fontsize=14)
        axes[row,1].imshow(ref,cmap="gray",vmin=0,vmax=255)
        pts=grid(i)
        yy=pts[:,0,None,None]+DY;xx=pts[:,1,None,None]+DX
        support=(read(i,"mask")[yy,xx]==255)&read(i,"grooved")[yy,xx]
        mrec={}
        for arm in ARMS:
            models=[reader(arm,seed) for seed in SEEDS]
            primary=render(models,v,y,x,size,32)
            shifted=render(models,v,y,x,size,32,8)
            rec=dict(seam_to_interior_jump=jumps(primary),mean_shift_disagreement=float(np.abs(primary-shifted).mean()))
            if arm=="two_heads":
                mrec[arm]=rec
                continue
            s=np.mean([np.load(DATA/str(i)/f"multiclass_{arm}_{s}.npy")[:,0] for s in SEEDS],axis=0)
            q=np.quantile(s[support],np.linspace(0,1,1025))
            def show(ax,a):
                ax.imshow(np.searchsorted(q,a)/len(q),vmin=0,vmax=1,cmap="magma")
            show(axes[row,2 if arm=="binary" else 3],primary)
            if arm=="three_way":
                blend=render(models,v,y,x,size,8)
                show(axes[row,4],blend)
                rec["overlap_seam_to_interior_jump"]=jumps(blend)
            mrec[arm]=rec
        metrics[i]=dict(crop_yx=[y,x],models=mrec)
        for k,ax in enumerate(axes[row]):
            ax.set_xticks([]);ax.set_yticks([])
            if row==0:ax.set_title(["CT plane","Optical ink reference","Binary","Three classes","Three classes, overlap"][k],fontsize=13)
    fig.savefig(OUT/"comparison.jpg",dpi=145);plt.close(fig)
    (OUT/"seams.json").write_text(json.dumps(metrics,indent=2))


if __name__=="__main__":main()
