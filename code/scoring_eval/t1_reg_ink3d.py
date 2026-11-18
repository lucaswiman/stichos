"""Register ink3d (9.6um) and labels to the official 2.4um grid; matchTemplate patchwise, report residuals."""
import numpy as np, cv2, tifffile, glob, zarr
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"
Y0,X0,N=3584,14336,12288
zo=zarr.open(tifffile.imread(glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0],aszarr=True),mode='r'); zo=zo if hasattr(zo,'shape') else zo['0']
oc=np.asarray(zo[Y0:Y0+N,X0:X0+N]); o4=cv2.resize(oc,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA).astype(np.float32)  # 9.6um
i3=np.load(f"{O}/ink3d_L0.npy"); c3=i3[Y0//4:Y0//4+N//4, X0//4:X0//4+N//4].astype(np.float32)
lab=zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr",mode='r')['0'][Y0:Y0+N,X0:X0+N]; l4=cv2.resize(lab,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA).astype(np.float32)
print("pearson ink3d vs official (9.6um, unshifted):",np.corrcoef(o4.ravel(),c3.ravel())[0,1])
def match(a,b,name,P=256,R_=24,step=192):
    rows=[]
    for y in range(R_,a.shape[0]-P-R_,step):
        for x in range(R_,a.shape[1]-P-R_,step):
            t=a[y+R_:y+P-R_,x+R_:x+P-R_]
            if t.std()<2: continue
            w=b[y:y+P,x:x+P]; r=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); _,mx,_,(lx,ly)=cv2.minMaxLoc(r)
            def sp(m,l,n): return 0.5*(m[0]-m[2])/(m[0]-2*m[1]+m[2]+1e-9) if 0<l<n-1 else 0
            dx=lx-R_+sp((r[ly,lx-1],r[ly,lx],r[ly,lx+1]) if 0<lx<r.shape[1]-1 else (0,1,0),lx,r.shape[1])
            dy=ly-R_+sp((r[ly-1,lx],r[ly,lx],r[ly+1,lx]) if 0<ly<r.shape[0]-1 else (0,1,0),ly,r.shape[0])
            rows.append((y,x,dy,dx,mx))
    A=np.array(rows); g=A[A[:,4]>0.5]
    print(name,"n",len(A),"good",len(g),"med ncc %.2f"%np.median(A[:,4]),"shift dy mean %.2f sd %.2f dx mean %.2f sd %.2f (px of this grid)"%(g[:,2].mean(),g[:,2].std(),g[:,3].mean(),g[:,3].std()))
    return A
A1=match(o4,c3,"ink3d->official 9.6um"); A2=match(o4,l4,"labels->official 9.6um (labels only where letters)",step=96)
