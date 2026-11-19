import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2; from wlib import *
ct=load_r1("ct"); y,x=1200,1500; S=384
def n(a): a=a.astype(np.float32); lo,hi=np.percentile(a,[1,99]); return (np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8)
ims=[n(ct[y:y+S,x:x+S,8]),n(ct[y:y+S,x:x+S,12]),n(load_r1("none/map000")[y:y+S,x:x+S]),n(load_r1("ent_s0/map100")[y:y+S,x:x+S]),n(load_r1("std")[y:y+S,x:x+S])]
cv2.imwrite(f"{OUT}/crops_r1.png",np.hstack(ims))
# adjacent plane coherence quick
