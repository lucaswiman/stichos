"""Screen for duplicated test imagery before fitting on public crackle labels."""
import json
import cv2
import numpy as np
from original_crackle_data import CACHE,OUT,readcase,u8
from original_crackle_model import group

def main():
    cv2.setNumThreads(2)
    cv2.setRNGSeed(623)
    sift=cv2.SIFT_create(nfeatures=2200,contrastThreshold=.015)
    def kp(im):
        points,desc=sift.detectAndCompute(u8(im),None)
        return np.float32([p.pt for p in points]),desc
    cases=json.loads((OUT/"inventory.json").read_text())
    targets={k:kp(cv2.imread(str(CACHE/"handmer"/(k+".png")),0)) for k in ("pi","sigma","overview_pi","yk")}
    targets.update({k:kp(readcase(k)[0]) for k in cases if group(k) in ("s5","5956")})
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=40))
    flagged={}; audit={}
    for name in cases:
        if group(name)=="s5":continue
        xy,des=kp(readcase(name)[0]);audit[name]={}
        for dst,(uv,ref) in targets.items():
            if name==dst or group(name)==group(dst):continue
            hits=[a for a,b in matcher.knnMatch(des,ref,k=2) if a.distance<.73*b.distance]
            if len(hits)<4:continue
            p=xy[[a.queryIdx for a in hits]];q=uv[[a.trainIdx for a in hits]]
            mat,ok=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3)
            if mat is None:continue
            ok=ok.ravel()>0
            audit[name][dst]=int(ok.sum())
            if ok.sum()>=8 and np.max(np.ptp(p[ok],axis=0))>30:
                flagged.setdefault(name,[]).append(dst)
    (OUT/"overlap.json").write_text(json.dumps(dict(exclude=sorted(flagged),matches=flagged,counts=audit),indent=2))
    print("excluded",flagged,flush=True)

if __name__=="__main__":main()
