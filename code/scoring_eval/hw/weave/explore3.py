import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from wlib import *
ct=load_r1("ct"); T=1024; PX=9.6
for name,img in [("ct4",ct[:,:,4].astype(np.float32)),("ct8",ct[:,:,8].astype(np.float32)),("ct12",ct[:,:,12].astype(np.float32)),("none",load_r1("none/map000")),("std",load_r1("std"))]:
    P=tile_spectra(img,T=T,step=512); r,a=radial_angle(P)
    print(name)
    for lo,hi in [(0.03,0.3)]:
        m=(r>=lo)&(r<hi); ang=np.arange(0,180,1.0)
        pr=np.array([P[m&(a>=b)&(a<b+1)].mean() for b in ang]); pr/=np.median(pr)
        top=np.argsort(-pr)[:8]; print(" top angle bins(deg,rel):",[(int(ang[i]),round(pr[i],1)) for i in top])
        for c in (0,90):
            w=[(((ang+0.5-c+90)%180)-90)]; w=np.abs(w[0]); k=w<=4
            print("  profile near",c,np.round(pr[k][np.argsort(ang[k]-c)],1) if False else np.round([pr[(int(c)+d)%180] for d in range(-6,7)],1))
    # axis ridge ratio vs radius
    for nm,c in (("fx-axis",0),("fy-axis",90)):
        d=np.abs(((a-c+90)%180)-90); 
        rr=[];
        for b in np.arange(0.02,0.5,0.02):
            mm=(r>=b)&(r<b+0.02); rr.append(P[mm&(d<2)].mean()/P[mm&(d>8)&(d<20)].mean())
        print(" ridge/bg ratio vs r(cyc/mm):",[(round(b/PX*1000,1),round(x,1)) for b,x in zip(np.arange(0.02,0.5,0.02),rr)][::2])
