"""Show CT, independent optical outlines and local scores in representative regions."""
import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from detect_ink_texture_volume import dense
from ink_generalization_data import Z, RUN
from ink_generalization_model import load,volume
from ink_generalization_score import grid,scores,DY,DX
from ink_generalization_sites import read

def main():
    torch.set_num_threads(2)
    book=json.loads((RUN/"locked.json").read_text())
    tag=book["primary"];model=load(tag).eval()
    fig,axes=plt.subplots(2,4,figsize=(12.5,6.6),layout="constrained")
    for row,i in enumerate((4,5)):
        vol=volume(i)
        ct=read(i,"28");mask=read(i,"mask");ink=read(i,"inklabels")
        size=384
        # Select by reference coverage and position only; never inspect scores for crop selection.
        options=[]
        for y in range(256*((ct.shape[0]//5+128+255)//256),ct.shape[0]-size,128):
            for x in range(128,ct.shape[1]-size,128):
                roi=np.s_[y:y+size,x:x+size]
                if (mask[roi]>240).mean()>.98:
                    d=abs((ink[roi]>127).mean()-.22)
                    options.append((d,y,x))
        _,y,x=min(options)
        roi=np.s_[y:y+size,x:x+size]
        # Include the full context of every output pixel.
        v=vol[:,y-32:y+size+32,x-32:x+size+32]
        raw=dense(model,v,torch.device("cuda"))[32:-32,32:-32]
        centers=grid(i)
        a=centers[:,0,None,None]+DY;b=centers[:,1,None,None]+DX
        support=(mask[a,b]==255)&read(i,"grooved")[a,b]
        def rank(img,k):
            quant=np.quantile(scores(i,k)[support],np.linspace(0,1,1025))
            return np.searchsorted(quant,img)/len(quant)
        images=[ct[roi],ink[roi],rank(read(i,"crackle")[roi],"crackle"),rank(raw,tag)]
        for col,(ax,im) in enumerate(zip(axes[row],images)):
            if col==0:
                ax.imshow(im,cmap="gray",vmin=np.percentile(im,1),vmax=np.percentile(im,99))
                ax.set_ylabel(f"Fragment {i}",fontsize=14)
                ax.plot([20,82.5],[360,360],color="white",lw=3)
                ax.text(18,344,"0.5 mm",color="white",fontsize=9,bbox={"facecolor":"black","alpha":.5,"edgecolor":"none"})
            elif col==1:ax.imshow(im,cmap="gray",vmin=0,vmax=255)
            else:ax.imshow(im,cmap="magma",vmin=0,vmax=1)
            ax.set_xticks([]);ax.set_yticks([])
            if not row:ax.set_title(["CT plane","Photographed ink mask","2D crackle score","3D ink score"][col],fontsize=13)
        print(i,y,x,flush=True)
    fig.savefig(RUN/"optical_transfer.jpg",dpi=165)
    plt.close(fig)


if __name__=="__main__":main()
