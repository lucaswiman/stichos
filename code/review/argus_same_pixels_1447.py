"""argus-v3 and other stored maps scored on the exact PHerc. 1447 w058/w060 pixels (certainty mask, label grid) used by EXPERIMENTS.md sections 65-69."""
import json, numpy as np, cv2
from PIL import Image
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
R="/home/lucaswiman/personal/scrollprize"
for w in ("w058","w060"):
    D=f"{R}/data/pherc1447_ymn_{w}"
    ct=np.load(f"{D}/ct96.npy",mmap_mode="r"); lb=np.load(f"{D}/lab96.npy",mmap_mode="r")
    m=np.array(Image.open(f"{R}/data/pherc1447_labels/{w}_mask.png")); m=m[...,0] if m.ndim==3 else m
    H,W=ct.shape[:2]; msk=cv2.resize((m>127).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    cj=json.load(open(f"{D}/maps/crop.json")); print(w, "ct", ct.shape, "crop.json", cj)
    ink=np.asarray(lb)>0.5
    for n in ("argus","argus256","argus256tta","argus_rev","v8in","tequila","ink9um"):
        try: M=np.load(f"{D}/maps/{n}.npy").astype(np.float32)
        except Exception as e: print(n,e); continue
        y0,x0=cj.get("origin",(0,0)); full=np.full((H,W),np.nan,np.float32)
        h=min(M.shape[0],H-y0); ww=min(M.shape[1],W-x0); full[y0:y0+h,x0:x0+ww]=M[:h,:ww]
        sel=msk&np.isfinite(full)
        print(f"  {n:12s} cover {sel.sum()/msk.sum():.3f}  AP {AP(ink[sel],full[sel]):.3f}  AUC {AUC(ink[sel],full[sel]):.3f}  prev {ink[sel].mean():.3f}")
