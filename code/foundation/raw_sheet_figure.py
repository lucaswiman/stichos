"""Render the interior of two held-out raw volumes with independent 3D references."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from raw_sheet_data import nrrd,geometry
from raw_sheet_model import DATA,OUT,normalize
from raw_sheet_recto import load_recto
from raw_sheet_recto_data import read


@torch.inference_mode()
def maps(raw,z0,y0,x0,side,models):
    # Taper overlapping 24³ prediction cores to a continuous section of the 3D scan.
    result=np.zeros((3,side+48,side+48),np.float32);den=np.zeros_like(result[0])
    axis=np.arange(24)-11.5;weights=np.exp(-(axis[:,None]**2+axis[None,:]**2)/(2*7**2))
    centers=[(y,x) for y in range(0,side+12,12) for x in range(0,side+12,12)]
    for j in range(0,len(centers),12):
        loc=centers[j:j+12]
        crops=[raw[z0-18:z0+18,y0+y-18:y0+y+18,x0+x-18:x0+x+18] for y,x in loc]
        v=normalize(torch.from_numpy(np.stack(crops).astype("float32")).cuda()[:,None])
        answers=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for m in models:
                geo,face,_=m(v);p=geo.float().softmax(1)
                outputs=torch.stack((p[:,0],p[:,2],(1-p[:,0])*face[:,0].float().sigmoid()),1)
                answers.append(outputs[:,:,18,6:30,6:30])
        for (y,x),val in zip(loc,torch.stack(answers).mean(0).cpu().numpy()):
            r=np.s_[y+12:y+36,x+12:x+36]
            result[:,r[0],r[1]]+=val*weights;den[r]+=weights
    r=np.s_[24:24+side,24:24+side]
    return result[:,r[0],r[1]]/den[r]


def main():
    torch.set_num_threads(2)
    models=[load_recto(s,True) for s in (38,81)]
    # Choose central sections, then select the first alphabetically listed volume with mixed reference coverage.
    geom=json.loads((OUT/"usable.json").read_text())
    recto=json.loads((OUT/"recto_split.json").read_text())
    rows=[]
    for face,names in ((False,geom["test"]),(True,recto["test"])):
        for n in sorted(names):
            if face:
                ct=read(n,"imagesTr");lab=read(n,"labelsTr");c=lab.shape[0]//2
            else:
                ct,_=nrrd(DATA/"source"/n,n,"volume");lab,_=nrrd(DATA/"source"/n,n,"mask");c=len(ct)//2
            size=min(144,12*((min(ct.shape)-48)//12))
            y=(ct.shape[1]-size)//2;x=(ct.shape[2]-size)//2
            region=np.s_[y:y+size,x:x+size]
            ref=lab[c][region] if face else geometry(lab[c-17:c+18,y-16:y+size+16,x-16:x+size+16])[17,16:-16,16:-16]
            selected=ref>0 if face else ref==1
            if .05<selected.mean()<.85:break
        v=ct.astype(np.float32)
        if ct.dtype.itemsize>1:
            lo,hi=np.percentile(ct[::3,::3,::3],[.5,99.5]);v=np.clip((v-lo)*255/max(hi-lo,1),0,255)
        pred=maps(v,c,y,x,size,models)
        reference = selected.astype("float32")
        if not face:
            reference[ref == 0] = 0.5
        rows.append((v[c][region],reference,pred[2 if face else 0],n,c,y,x))
    fig,axes=plt.subplots(2,3,figsize=(9.6,6.4),layout="constrained")
    for i,(im,ref,p,n,c,y,x) in enumerate(rows):
        lo,hi=np.percentile(im,[1,99])
        axes[i,0].imshow(im,cmap="gray",vmin=lo,vmax=hi)
        axes[i,1].imshow(ref,cmap="gray",vmin=0,vmax=1)
        score_image = axes[i,2].imshow(p,cmap="magma",vmin=0,vmax=1)
        axes[i,0].set_ylabel(["Inter-sheet gap","Writing face"][i])
        for a in axes[i]:a.set_xticks([]);a.set_yticks([])
    for ax,t in zip(axes[0],("Raw CT section","3D reference","Model score")):ax.set_title(t)
    fig.colorbar(score_image, ax=axes[:,2], shrink=.7, ticks=[0, .5, 1])
    axes[0,1].set_xlabel("White: gap · Black: sheet · Gray: unknown", fontsize=8)
    axes[1,1].set_xlabel("White: labeled writing face", fontsize=8)
    fig.savefig(OUT/"geometry_examples.jpg",dpi=160);plt.close(fig)
    (OUT/"example_sites.json").write_text(json.dumps([dict(cube=r[3],zyx=[r[4],r[5],r[6]]) for r in rows],indent=2))


if __name__=="__main__":main()
