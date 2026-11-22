"""Recover the published 16-bit frame and verify both evaluation locations."""
import hashlib
import json
import re

import cv2
import numpy as np
import requests

from original_crackle_data import CACHE, DATA, OUT
from train_cubes import write_json

ALBUM="https://photos.app.goo.gl/SM1ukfRe6FGPx8g2A"


def original():
    path=DATA/"author_original.png"
    if not path.exists():
        r=requests.get(ALBUM,timeout=40);r.raise_for_status()
        match=re.search(r"AF_initDataCallback\(\{key: 'ds:1'.+?data:(.*?), sideChannel:",r.text)
        url=json.loads(match.group(1))[1][0][1][0]+"=d"
        file=requests.get(url,timeout=60);file.raise_for_status()
        if "Monster1_7.png" not in file.headers.get("Content-Disposition",""):
            raise ValueError("Unexpected album file")
        path.write_bytes(file.content)
    raw=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if raw.shape!=(1701,3001) or raw.dtype!=np.uint16:
        raise ValueError("Expected the original 16-bit Monster1_7 frame")
    return raw


def contrast(a):
    x=a.astype("float32")
    m=cv2.GaussianBlur(x,(0,0),3.)
    return (x-m)/np.maximum(np.sqrt(cv2.GaussianBlur((x-m)**2,(0,0),5.)),1e-3)


def warp(raw, transform, shape):
    return cv2.warpAffine(raw,np.float64(transform),shape[::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def main():
    cv2.setNumThreads(3);cv2.setRNGSeed(9143)
    raw=original()
    sift=cv2.SIFT_create(nfeatures=10000,contrastThreshold=.018)
    def describe(im):
        k,d=sift.detectAndCompute(np.uint8(np.clip(128+contrast(im)*40,0,255)),None)
        return np.float32([p.pt for p in k]),d
    uv,desc=describe(raw)
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
    record={}
    for name in ("pi","sigma"):
        im=cv2.imread(str(CACHE/"handmer"/f"{name}.png"),0)
        xy,ds=describe(im)
        hits=[i for i,j in matcher.knnMatch(ds,desc,k=2) if i.distance<.77*j.distance]
        p=xy[[h.queryIdx for h in hits]];q=uv[[h.trainIdx for h in hits]]
        m,ok=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.)
        use=ok.ravel()>0
        if use.sum()<50:raise ValueError("Insufficient native matches")
        aligned=warp(raw,m,im.shape)
        corr=np.corrcoef(contrast(im).ravel(),contrast(aligned).ravel())[0,1]
        if corr<.40:raise ValueError("Unconfirmed source registration")
        err=np.linalg.norm(p@m[:,:2].T+m[:,2]-q,axis=1)
        record[name]=dict(file="Monster1_7.png",source=ALBUM,affine=m.tolist(),inliers=int(use.sum()),
            native_ncc=float(corr),native_shape=list(raw.shape),median_error=float(np.median(err[use])),
            sha256=hashlib.sha256((DATA/"author_original.png").read_bytes()).hexdigest())
        np.save(DATA/f"{name}_native.npy",aligned)
    write_json(OUT/"native_registration.json",record)
    print(record,flush=True)


if __name__=="__main__":main()
