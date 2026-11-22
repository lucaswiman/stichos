"""Screen training/validation images for feature-matched duplicates in prospective CT tiles."""
import json
import cv2
import numpy as np

from extended_texture_sites import DATA, RUN
from original_crackle_data import OUT, readcase, u8
from train_cubes import write_json


def main(run=RUN):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(987)
    records = json.loads((run/"sites.json").read_text())["tiles"]
    split = json.loads((OUT/"training_0.json").read_text())
    names = split["train"] + split["validation"]
    sift = cv2.SIFT_create(nfeatures=2200,contrastThreshold=.015)
    def describe(image):
        points,desc = sift.detectAndCompute(u8(image),None)
        return np.float32([p.pt for p in points]),desc
    bank = [describe(readcase(name)[0]) for name in names]
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=80))
    matcher.add([d for points,d in bank])
    matcher.train()
    matches = []
    for row in records:
        with np.load(DATA/"tiles"/(row["tile"]+".npz")) as d:
            im = d["ct"]
        for flip in [False,True]:
            xy,desc = describe(np.fliplr(im).copy() if flip else im)
            if desc is None:
                continue
            hits = [a for a,b in matcher.knnMatch(desc,k=2) if a.distance<.76*b.distance]
            for idx in set(a.imgIdx for a in hits):
                h = [a for a in hits if a.imgIdx==idx]
                if len(h)<8:
                    continue
                pts = xy[[a.queryIdx for a in h]]
                ref = bank[idx][0][[a.trainIdx for a in h]]
                _,mask = cv2.estimateAffinePartial2D(pts,ref,method=cv2.RANSAC,ransacReprojThreshold=3)
                if mask is None:
                    continue
                ok = mask.ravel()>0
                if ok.sum()>=8 and np.ptp(pts[ok],axis=0).max()>30:
                    matches.append(dict(tile=row["tile"],source=names[idx],inliers=int(ok.sum()),flipped=flip))
    write_json(run/"overlap.json",dict(tiles=len(records),reference_images=names,matches=matches))
    print("Geometrically matched tiles",matches,flush=True)


if __name__=="__main__":
    main()

