import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from wlib import *
ct=load_r1("ct"); T=256; PX=9.6
w=np.outer(np.hanning(T),np.hanning(T)).astype(np.float32)
def ffts(img):
    out=[]
    for y in range(0,3072-T+1,128):
        for x in range(0,3072-T+1,128):
            t=img[y:y+T,x:x+T].astype(np.float32); out.append(np.fft.fftshift(np.fft.fft2((t-t.mean())*w)))
    return np.array(out)
def coh(A,B):
    return np.abs((A*B.conj()).mean(0))**2/((np.abs(A)**2).mean(0)*(np.abs(B)**2).mean(0))
r,a=radial_angle(np.zeros((T,T)))
d0=np.minimum(a,180-a); d90=np.abs(a-90)
masks={"fx-ax":d0<5,"fy-ax":(np.abs(a-92)<5),"off":(np.minimum(np.abs(a-45),np.abs(a-135))<15)}
bands=[(0.02,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.5)]
maps={"std":load_r1("std"),"none":load_r1("none/map000"),"ent":load_r1("ent_s0/map100"),"oracle":load_r1("oracle_s0/map100")}
FM={k:ffts(v) for k,v in maps.items()}
res={}
for p in (2,6,10,14):
    FC=ffts(ct[:,:,p])
    for k,F in FM.items():
        C=coh(FC,F); 
        print(f"plane{p} {k:7s}", " | ".join(f"{mn}:"+",".join(f"{C[(masks[mn])&(r>=lo)&(r<hi)].mean():.3f}" for lo,hi in bands) for mn in masks))
# also coherence between two CT planes as ceiling
FA,FB=ffts(ct[:,:,6]),ffts(ct[:,:,10]); C=coh(FA,FB); print("CT6 vs CT10", " | ".join(f"{mn}:"+",".join(f"{C[(masks[mn])&(r>=lo)&(r<hi)].mean():.3f}" for lo,hi in bands) for mn in masks))
