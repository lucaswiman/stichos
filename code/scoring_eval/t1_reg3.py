"""Refine registration at ds2 in the crop region: patchwise NCC, robust affine fit p1_xy = A @ off_xy + b."""
import numpy as np, cv2, tifffile, glob
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"
Y0,X0,N=3584,14336,12288; S0=1.0620; M=400
off=tifffile.imread(glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0],aszarr=True)
import zarr
zo=zarr.open(off,mode='r'); zo=zo if hasattr(zo,'shape') else zo['0']
zp=zarr.open(tifffile.imread(f"{R}/data/T1_pred1um/pred1um.tif",aszarr=True),mode='r'); zp=zp if hasattr(zp,'shape') else zp['0']
oc=np.asarray(zo[Y0:Y0+N,X0:X0+N])
py0=int(Y0*S0)-M; px0=int(X0*S0)-M; pc=np.asarray(zp[py0:py0+int(N*S0)+2*M, px0:px0+int(N*S0)+2*M])
print(oc.shape,pc.shape)
np.save(f"{O}/pc_region.npy",pc) if False else None
f=2
od=cv2.resize(oc,None,fx=1/f,fy=1/f,interpolation=cv2.INTER_AREA).astype(np.float32)
pd_=cv2.resize(pc,None,fx=1/f,fy=1/f,interpolation=cv2.INTER_AREA).astype(np.float32)
P=512; rows=[]; mg=M//f
for y in range(0,od.shape[0]-P+1,512):
    for x in range(0,od.shape[1]-P+1,512):
        a=od[y:y+P,x:x+P]; t=a[48:-48,48:-48]
        # nominal location in pd_: (off coord *S0)/f + margin offset
        cy=int((Y0+ (y+48)*f)*S0/f - py0/f); cx=int((X0+(x+48)*f)*S0/f - px0/f)
        r_=40; w=pd_[cy-r_:cy+t.shape[0]+r_, cx-r_:cx+t.shape[1]+r_]
        # template must be rescaled by S0 to p1 grid
        tt=cv2.resize(t,None,fx=S0,fy=S0,interpolation=cv2.INTER_LINEAR)
        w=pd_[cy-r_:cy+tt.shape[0]+r_, cx-r_:cx+tt.shape[1]+r_]
        if w.shape[0]<tt.shape[0] or w.shape[1]<tt.shape[1] or tt.std()<3: continue
        rr=cv2.matchTemplate(w,tt,cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(rr)
        # subpixel
        lx,ly=loc
        def sp(v,i,n): 
            if 0<i<n-1: a_,b_,c_=v; return 0.5*(a_-c_)/(a_-2*b_+c_+1e-9)
            return 0
        dx=lx-r_+(sp((rr[ly,lx-1],rr[ly,lx],rr[ly,lx+1]),lx,rr.shape[1]) if 0<lx<rr.shape[1]-1 else 0)
        dy=ly-r_+(sp((rr[ly-1,lx],rr[ly,lx],rr[ly+1,lx]),ly,rr.shape[0]) if 0<ly<rr.shape[0]-1 else 0)
        rows.append((Y0+(y+P/2)*f,X0+(x+P/2)*f,dy*f,dx*f,mx))   # residual in 2.4um-ish pixels of p1 grid (f px per ds2 px)
A=np.array(rows); np.save(f"{O}/reg_fine.npy",A); print(len(A))
g=A[A[:,4]>0.6]; print("n good",len(g),"ncc med",np.median(g[:,4]))
for c,n in((2,'dy'),(3,'dx')):
    X=np.c_[np.ones(len(g)),g[:,0]-Y0,g[:,1]-X0]; co=np.linalg.lstsq(X,g[:,c],rcond=None)[0]; r=g[:,c]-X@co
    print(n,'raw mean %.2f sd %.2f'%(g[:,c].mean(),g[:,c].std()),'fit',co,'resid sd %.2f'%r.std(), 'max|resid| %.2f'%abs(r).max())
