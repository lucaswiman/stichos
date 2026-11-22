"""Blinded bare-control review and physical-scale examples from Fragment 3."""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.ndimage import distance_transform_cdt

from crackle_data import CACHE, OUT
from crackle_probe import SIZES, crop, load_data


def display(ax, image):
    lo, hi = np.percentile(image,(2,98))
    ax.imshow(image,cmap="gray",vmin=lo,vmax=hi)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    rows = json.loads((OUT/"3.json").read_text())
    _, pos, _, _ = load_data("3")
    material = distance_transform_cdt(pos,metric="chessboard")>=2
    native = tifffile.imread(CACHE/"3/28.tif")
    records = {}
    for size in SIZES:
        candidates = [i for i,r in enumerate(rows) if r["size"]==size and not r["named"]]
        chosen, seen = [], set()
        for ix in np.random.default_rng(670+size).permutation(candidates):
            key = tuple(rows[ix]["yx"][2])
            if key in seen:
                continue
            chosen.append(int(ix))
            seen.add(key)
            if len(chosen)==24:
                break
        fig, axes = plt.subplots(4,6,figsize=(12,8.2))
        for number,(ax, ix) in enumerate(zip(axes.flat,chosen),1):
            r=rows[ix]
            target, _, bare = r["yx"]
            y,x = 3*np.array(bare)+1
            w = 3*size//2
            panel = crop(native,(y,x),w)
            display(ax,panel)
            stencil = np.repeat(np.repeat(crop(material,target,size//2),3,axis=0),3,axis=1)
            if not stencil.all():
                tint = np.zeros((*stencil.shape,4))
                tint[...,0] = .7
                tint[...,3] = (~stencil)*.45
                ax.imshow(tint)
                ax.contour(stencil,levels=[.5],colors=["#e4b866"],linewidths=.45)
            ax.set_title(str(number),fontsize=9)
        fig.suptitle(f"Fragment 3 bare-papyrus controls · {size*9.72/1000:.2f} mm · CT plane 28")
        fig.tight_layout()
        fig.savefig(OUT/f"bare_{size}.jpg",dpi=120)
        plt.close(fig)
        records[size]=chosen
    (OUT/"audit_index.json").write_text(json.dumps(records,indent=2)+"\n")
    reg = json.loads((OUT/"registration.json").read_text())["yk"]
    original = cv2.imread(str(CACHE/"handmer/yk.png"),0)
    affine=np.array(reg["native_affine"])
    # OpenCV expects the mapping from display pixels back into the native image.
    def render(im):
        return cv2.warpAffine(im,affine,original.shape[::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    ir = cv2.imread(str(CACHE/"3/ir.png"),0)
    fig, axes = plt.subplots(3,1,figsize=(7.5,9.1))
    for ax, im, title in zip(axes,(original,render(native),render(ir)),
                             ("Handmer’s Y/K close-up","Registered CT · plane 28","Registered infrared photograph")):
        display(ax,im)
        ax.set_title(title, fontsize=11)
        px=.5*1000/(3.24*np.linalg.norm(affine[:2,0]))
        ax.plot([55,55+px],[im.shape[0]-55]*2,color="white",lw=3)
        ax.text(55,im.shape[0]-72,"0.5 mm",color="white",fontsize=9,backgroundcolor="black")
    fig.tight_layout()
    fig.savefig(OUT/"yk_registration.jpg",dpi=150,bbox_inches="tight")
    plt.close(fig)
    # Pick the 1 mm site closest to the historical K close-up by geometry alone.
    kref=json.loads((OUT/"registration.json").read_text())["k"]
    center=np.mean(kref["corners_native_xy"],axis=0)[::-1]
    examples=[r for r in rows if r["named"] and r["size"]==103]
    example=min(examples,key=lambda r: np.linalg.norm(3*np.array(r["yx"][0])+1-center))
    fig,axes=plt.subplots(3,2,figsize=(5.8,8.1))
    for row,size in enumerate(SIZES):
        stencil=crop(material,example["yx"][0],size//2)
        native_mask=np.repeat(np.repeat(stencil,3,axis=0),3,axis=1)
        imgs=[crop(native,3*np.array(loc)+1,3*size//2) for loc in
              (example["yx"][0],example["yx"][2])]
        limits=np.percentile(np.stack(imgs)[:,native_mask],(2,98))
        for col,(ax,im) in enumerate(zip(axes[row],imgs)):
            ax.imshow(np.ma.array(im,mask=~native_mask),cmap="gray",vmin=limits[0],vmax=limits[1])
            ax.set_facecolor("#d9dfdf")
            ax.set_xticks([])
            ax.set_yticks([])
            if row==0:
                ax.set_title(("Marked ink","Grooved bare control")[col],fontsize=11)
        axes[row,0].set_ylabel(f"{size*9.72/1000:.2f} mm field")
    fig.suptitle("Fragment 3 · same two sites at three scales",fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT/"texture_pairs.jpg",dpi=150,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
