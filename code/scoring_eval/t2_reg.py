"""Register 1.129um-scan map (p1) to official 2.4um grid. Patchwise NCC at ds4 (9.6um) over region both valid; robust affine fit."""
import numpy as np, cv2, tifffile, glob, zarr
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"
S0=1.0620; f=4
o=cv2.resize(tifffile.imread(glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0]),None,fx=1/f,fy=1/f,interpolation=cv2.INTER_AREA).astype(np.float32)
p=cv2.resize(tifffile.imread(f"{R}/data/T1_pred1um/pred1um.tif"),None,fx=1/f,fy=1/f,interpolation=cv2.INTER_AREA).astype(np.float32)
np.save(f"{O}/off_ds4.npy",o.astype(np.uint8)); np.save(f"{O}/p1_ds4.npy",p.astype(np.uint8))
q=cv2.resize(p,None,fx=1/S0,fy=1/S0,interpolation=cv2.INTER_AREA); print(o.shape,q.shape)
P=256; m=40; rows=[]
for y in range(0,o.shape[0]-P,160):
    for x in range(0,o.shape[1]-P,160):
        a=o[y:y+P,x:x+P]; 
        if a.std()<15: continue
        t=a[m:-m,m:-m]; y0=max(0,y-m);x0=max(0,x-m); w=q[y0:y+P+m,x0:x+P+m]
        if w.shape[0]<t.shape[0] or w.shape[1]<t.shape[1] or w[m//2:-m//2,m//2:-m//2].std()<5: continue
        r=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); _,mx,_,(lx,ly)=cv2.minMaxLoc(r)
        sp=lambda v: 0.5*(v[0]-v[2])/(v[0]-2*v[1]+v[2]+1e-9)
        dx=lx+x0-(x+m)+(sp((r[ly,lx-1],r[ly,lx],r[ly,lx+1])) if 0<lx<r.shape[1]-1 else 0)
        dy=ly+y0-(y+m)+(sp((r[ly-1,lx],r[ly,lx],r[ly+1,lx])) if 0<ly<r.shape[0]-1 else 0)
        rows.append((y+P/2,x+P/2,dy,dx,mx))
A=np.array(rows); g=A[(A[:,4]>0.6)&(abs(A[:,2])<30)&(abs(A[:,3])<30)]; print(len(A),"good",len(g),"ncc med %.2f"%np.median(g[:,4]))
np.save(f"{O}/reg_p1.npy",A)
for c,n in((2,'dy'),(3,'dx')):
    X=np.c_[np.ones(len(g)),g[:,0],g[:,1]]
    co=np.linalg.lstsq(X,g[:,c],rcond=None)[0]; r=g[:,c]-X@co
    k=abs(r)<3*r.std(); co=np.linalg.lstsq(X[k],g[k,c],rcond=None)[0]; r=g[k,c]-X[k]@co
    print(n,"raw mean %.2f sd %.2f | affine fit const %.2f, per-px y %.2e x %.2e | resid sd %.2f (ds4 px = 9.6um)"%(g[:,c].mean(),g[:,c].std(),*co,r.std()))
