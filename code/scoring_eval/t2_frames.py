"""T2 stage 1: build aligned work-scale frames (official 2.4um-scan map vs 1.129um-scan map p1) over the region where both are valid.
All on the 9.6um (ds4) grid: official = area-ds4; p1 = area-ds4 of its own grid, then area-resized by 1/S0 (S0=1.0620, 1.129um-scan pixel grid is 1.062x the 2.4um grid),
then a per-frame rigid shift from NCC (search +-48 px = +-460um). Frames: 1cm native (1042 px at 9.6um -> 190 work px) and 2cm context (2083 -> 381)."""
import sys, numpy as np, cv2, zarr
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"; O2=f"{R}/outputs/scoring_eval/T2"
S0=1.0620; SC=64/1400
o=np.load(f"{O}/off_ds4.npy"); p=np.load(f"{O}/p1_ds4.npy").astype(np.float32)
q=cv2.resize(p,None,fx=1/S0,fy=1/S0,interpolation=cv2.INTER_AREA); q=np.clip(q,0,255).astype(np.uint8); del p
H=min(o.shape[0],q.shape[0]); Wd=min(o.shape[1],q.shape[1]); print(o.shape,q.shape)
lab=zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr",mode='r')['2'][:]>127; sup=zarr.open_group(f"{R}/data/T1_labels/supervision.zarr",mode='r')['2'][:]>127
print("labels",lab.shape)
def frames(S,step):
    out=[]
    for y in range(0,H-S-60,step):
        for x in range(0,Wd-S-60,step):
            a=o[y:y+S,x:x+S]; b=q[y:y+S,x:x+S]
            if (a>0).mean()<0.9 or (b>0).mean()<0.9: continue
            out.append((y,x))
    return out
def align(y,x,S,m=60,r=48):
    t=o[y+m:y+S-m,x+m:x+S-m].astype(np.float32); y0=max(0,y+m-r); x0=max(0,x+m-r)
    w=q[y0:y0+t.shape[0]+2*r,x0:x0+t.shape[1]+2*r].astype(np.float32)
    if w.shape[0]<=t.shape[0] or w.shape[1]<=t.shape[1] or t.std()<1: return 0,0,0.0
    rr=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); _,mx,_,(lx,ly)=cv2.minMaxLoc(rr)
    return ly+y0-(y+m), lx+x0-(x+m), float(mx)
res={}
for name,S,step,ws in (("n",1042,521,190),("c",2083,1042,381)):
    fr=frames(S,step); O_=[];P_=[];meta=[];L=[]
    for (y,x) in fr:
        dy,dx,ncc=align(y,x,S)
        y1,x1=y+dy,x+dx
        if y1<0 or x1<0 or y1+S>q.shape[0] or x1+S>q.shape[1]: ncc=-1
        a=cv2.resize(o[y:y+S,x:x+S],(ws,ws),interpolation=cv2.INTER_AREA)
        b=cv2.resize(q[y1:y1+S,x1:x1+S],(ws,ws),interpolation=cv2.INTER_AREA) if ncc>=0 else np.zeros_like(a)
        O_.append(a);P_.append(b);meta.append((y,x,dy,dx,ncc))
        # labels (ds4 resolution) aligned to official frame
        l=lab[y:y+S,x:x+S]; s=sup[y:y+S,x:x+S]
        ob=o[y:y+S,x:x+S]; pb=q[y1:y1+S,x1:x1+S] if ncc>=0 else ob*0
        L.append(dict(npos=int((l&s).sum()),nneg=int((s&~l).sum())))
        if S==1042:
            from sklearn.metrics import average_precision_score as ap, roc_auc_score as au
            if L[-1]["npos"]>=1500 and L[-1]["nneg"]>=1500 and ncc>0.5:
                L[-1].update(ap_off=ap(l[s],ob[s]),au_off=au(l[s],ob[s]),ap_p1=ap(l[s],pb[s]),au_p1=au(l[s],pb[s]),
                  ap_p1_noshift=ap(l[s],q[y:y+S,x:x+S][s]),ap_p1_ncc=None)
    meta=np.array(meta); res[name]=dict(off=np.array(O_),p1=np.array(P_),meta=meta,lab=L)
    print(name,len(fr),"ncc>0.5:",(meta[:,4]>0.5).sum(),"median ncc %.2f"%np.median(meta[:,4]),"shift abs median dy %.1f dx %.1f"%(np.median(abs(meta[:,2])),np.median(abs(meta[:,3]))))
import pickle; pickle.dump(res,open(f"{O2}/frames.pkl","wb"))
