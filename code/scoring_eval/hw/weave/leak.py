import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2; from scipy.signal.windows import blackmanharris, hann
from wlib import *; import weave_index as wi
def spec_w(img,T,wf):
    w1=wf(T); w=np.outer(w1,w1).astype(np.float32); acc=np.zeros((T,T)); 
    for y in range(0,img.shape[0]-T+1,T//2):
        for x in range(0,img.shape[1]-T+1,T//2): t=img[y:y+T,x:x+T].astype(np.float32); acc+=np.abs(np.fft.fft2((t-t.mean())*w))**2
    return acc
for nm,im in [("std",load_r1("std")),("none",load_r1("none/map000")),("ent",load_r1("ent_s0/map100")),("none blur16",cv2.GaussianBlur(load_r1("none/map000"),(0,0),16)),("white noise",np.random.rand(3072,3072).astype(np.float32)),("noise+blur4",cv2.GaussianBlur(np.random.rand(3072,3072).astype(np.float32),(0,0),4))]:
    out=[]
    for wf in (hann,blackmanharris):
        S=spec_w(im,512,wf); out.append(round(wi.weave_index(im,S=S),4))
    print(nm,"hann, blackman-harris:",out)
