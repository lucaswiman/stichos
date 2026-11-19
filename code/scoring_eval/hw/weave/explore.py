import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sys; from wlib import *
ct=load_r1("ct"); print(ct.shape)
for name,img in [("ct0",ct[:,:,0].astype(np.float32)),("ct8",ct[:,:,8].astype(np.float32)),("ct15",ct[:,:,15].astype(np.float32)),("std",load_r1("std")),("none",load_r1("none/map000")),("ent",load_r1("ent_s0/map100"))]:
    P=tile_spectra(img); r,a=radial_angle(P); T=512
    print(name, img.mean(), img.std())
    for lo,hi in [(0.02,0.05),(0.05,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.5)]:
        m=(r>=lo)&(r<hi); 
        # angular profile in 10-deg bins
        prof=[P[m&(a>=b)&(a<b+10)].mean() for b in range(0,180,10)]
        print(f"  r[{lo},{hi}) ang-profile(rel mean):",np.round(np.array(prof)/np.mean(prof),2))
