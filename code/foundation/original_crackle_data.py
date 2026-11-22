"""Download public texture annotations and align the historical evaluation outlines."""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
import tifffile

from crackle_data import CACHE, ROOT, download

DATA=CACHE/"original"
OUT=ROOT/"outputs/foundation/original_crackle"
BASE="https://dl.ash2txt.org/community-uploads/bruniss/labels/ink/crackle-annotated/"
BLOG="https://caseyhandmer.wordpress.com/wp-content/uploads/2023/08/"
IMAGES={"pi":"6ebf0","pi_mark":"d6d28","sigma":"6094c","sigma_mark":"295e0","overview_pi":"1bc08"}


def u8(im):
    lo,hi=np.percentile(im,[1,99])
    return np.uint8(np.clip((im.astype('float32')-lo)*255/max(1,hi-lo),0,255))


def readcase(key):
    def read(path):
        try:
            return tifffile.imread(path)
        except (ValueError,KeyError):
            from PIL import Image, ImageSequence
            with Image.open(path) as im:
                return np.stack([np.asarray(p.copy()) for p in ImageSequence.Iterator(im)]).squeeze()
    return read(DATA/"imagesTr"/f"{key}_0000.tif"),read(DATA/"labelsTr"/f"{key}.tif")


def register(name):
    raw=cv2.imread(str(CACHE/"handmer"/f"{name}.png"),0)
    marked=cv2.imread(str(CACHE/"handmer"/f"{name}_mark.png"))
    gray=cv2.cvtColor(marked,cv2.COLOR_BGR2GRAY)
    color=marked.max(-1).astype(float)-marked.min(-1)>70
    sift=cv2.SIFT_create(contrastThreshold=.012)
    ka,da=sift.detectAndCompute(gray,None)
    kb,db=sift.detectAndCompute(raw,None)
    matches=[a for a,b in cv2.BFMatcher().knnMatch(da,db,k=2) if a.distance<.77*b.distance]
    pts=np.float32([ka[a.queryIdx].pt for a in matches]);ref=np.float32([kb[a.trainIdx].pt for a in matches])
    m,keep=cv2.estimateAffinePartial2D(pts,ref,method=cv2.RANSAC,ransacReprojThreshold=2.5)
    if keep.sum()<12:
        raise ValueError(f"Insufficient matches for {name}")
    # The colored contour may barely touch the crop boundary. Pad before filling.
    c=np.pad(np.uint8(color)*255,4)
    c=cv2.morphologyEx(c,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(c,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    fill=np.zeros_like(c)
    cv2.drawContours(fill,[max(contours,key=cv2.contourArea)],-1,255,-1)
    aligned=cv2.warpAffine(fill[4:-4,4:-4],m,raw.shape[::-1],flags=cv2.INTER_NEAREST)
    fraction=(aligned>0).mean()
    if not .04<fraction<.85: raise ValueError(f"Open or invalid outline: {name} {fraction}")
    cv2.imwrite(str(OUT/f"{name}_reference.png"),aligned)
    err=np.linalg.norm(pts@m[:,:2].T+m[:,2]-ref,axis=1)
    return dict(inliers=int(keep.sum()),affine=m.tolist(),median_error=float(np.median(err[keep.ravel()>0])),
                fraction=float(fraction))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[(BLOG+v+"-unnamed.png",CACHE/"handmer"/(k+".png")) for k,v in IMAGES.items()]
    ids={}
    for folder in ("imagesTr","labelsTr"):
        r=requests.get(BASE+folder+"/",timeout=40);r.raise_for_status()
        names=sorted(set(re.findall(r'href="([\w.-]+\.tif)"',r.text)))
        jobs += [(BASE+folder+"/"+n,DATA/folder/n) for n in names]
        ids[folder]=[n.removesuffix("_0000.tif") if folder=="imagesTr" else n.removesuffix(".tif") for n in names]
    with ThreadPoolExecutor(8) as ex: list(ex.map(download,jobs))
    names=sorted(set(ids["imagesTr"])&set(ids["labelsTr"]))
    inventory={}
    for n in names:
        x,y=readcase(n);v,c=np.unique(y,return_counts=True)
        inventory[n]=dict(shape=list(x.shape),labels_shape=list(y.shape),dtype=str(x.dtype),
                          labels={str(k):int(a) for k,a in zip(v,c)})
    (OUT/"inventory.json").write_text(json.dumps(inventory,indent=1))
    regs={n:register(n) for n in ("pi","sigma")}
    (OUT/"registration.json").write_text(json.dumps(regs,indent=2))
    print(len(names),regs,flush=True)


if __name__=="__main__":
    main()
