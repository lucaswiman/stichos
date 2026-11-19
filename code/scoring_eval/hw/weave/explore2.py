import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from wlib import *
ct=load_r1("ct"); T=512
def prof(img):
    P=tile_spectra(img,T=T); r,a=radial_angle(P); out={}
    d0=np.minimum(a,180-a); d90=np.abs(a-90); diag=np.abs(a-45)  # offset from axes
    bins=np.arange(0,0.5,0.01)
    for nm,m in [("fx-axis(vert fibres)",d0<4),("fy-axis(horiz fibres)",d90<4),("diag",np.minimum(np.abs(a-45),np.abs(a-135))<4)]:
        out[nm]=np.array([P[m&(r>=b)&(r<b+0.01)].mean() for b in bins])
    return out,bins
for name,img in [("ct8",ct[:,:,8].astype(np.float32)),("std",load_r1("std")),("none",load_r1("none/map000")),("ent",load_r1("ent_s0/map100"))]:
    o,b=prof(img); print(name)
    for k,v in o.items(): print(" ",k,np.round(np.log10(v[1:]+1e-12),1)[::2][:25])
