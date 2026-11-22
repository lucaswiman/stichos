"""Register a second CT acquisition of donor 6 and verify withheld image features."""
import json
import cv2
import numpy as np
from ink_generalization_data import DATA, RUN, Z


def main():
    cv2.setNumThreads(2)
    if not (DATA/"60"/"28.npy").exists():
        # The public alternate-energy releases supply the raw acquisition without this surface rendering.
        rec=dict(accepted=False,reason="No registered 70 or 88 keV surface stack in the public working release",
                 source="https://dl.ash2txt.org/fragments/Frag6/PHerc51Cr4Fr8.volpkg/working/")
        RUN.mkdir(parents=True,exist_ok=True)
        (RUN/"repeat_registration.json").write_text(json.dumps(rec,indent=2))
        print(rec,flush=True)
        return
    def load(i,z):
        return np.load(DATA/str(i)/f"{z:02}.npy")
    def picture(i):
        a=load(i,28)
        lo,hi=np.percentile(a[a>0],[1,99])
        return np.uint8(np.clip((a.astype("float32")-lo)*255/max(hi-lo,1),0,255))
    a,b=picture(6),picture(60)
    # Verify against a held-out quarter of point matches, spatial coverage and residuals.
    sift=cv2.SIFT_create(nfeatures=9000)
    ka,da=sift.detectAndCompute(a,None)
    kb,db=sift.detectAndCompute(b,None)
    matches=[m for m,n in cv2.BFMatcher().knnMatch(db,da,k=2) if m.distance < .74*n.distance]
    rec={"matches":len(matches),"accepted":False}
    if len(matches)>=45:
        dst=np.float32([ka[m.trainIdx].pt for m in matches])
        src=np.float32([kb[m.queryIdx].pt for m in matches])
        test=np.arange(len(src))%4==0
        af,_=cv2.estimateAffine2D(src[~test],dst[~test],ransacReprojThreshold=2)
        if af is not None:
            error=np.linalg.norm(src[test]@af[:,:2].T+af[:,2]-dst[test],axis=1)
            near=error<2
            span=np.ptp(dst[test][near],axis=0)/np.array(a.shape[::-1]) if near.any() else [0,0]
            rec.update(affine=af.tolist(),test_points=len(error),test_inliers=int(near.sum()),
                       within_two_pixels=float(near.mean()),span=list(span))
            rec["accepted"]=bool(near.sum()>=20 and near.mean()>=.65 and min(span)>.35)
            if rec["accepted"]:
                for z in Z:
                    np.save(DATA/"60"/f"aligned{z:02}.npy",cv2.warpAffine(load(60,z),af,a.shape[::-1]))
    RUN.mkdir(exist_ok=True,parents=True)
    (RUN/"repeat_registration.json").write_text(json.dumps(rec,indent=2))
    print(rec,flush=True)


if __name__=="__main__":
    main()
