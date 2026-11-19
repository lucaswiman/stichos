"""CPU check: is the scan-wide correction that three letters give reproducible by a simple change of the CT input (scale, depth shift, sharpness)?
Starting weights only; agreement with the standard map on two crops each of r2 and r3."""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, dense_lib as DL
torch.set_num_threads(6); cv2.setNumThreads(2)
m,tp,base=load(); names=[n for n,_ in tp]
def crop_for(r, n=2):
    ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); C=DL.canon(r)
    c=sorted(((float((C[y:y+1024,x:x+1024]>0.5).mean()),y,x) for y in range(0,2049,512) for x in range(0,2049,512) if (np.asarray(ct[y:y+1024:16,x:x+1024:16]).max(-1)>0).mean()>0.99), reverse=True); out=[]
    for f,y,x in c:
        if all(abs(y-yy)>=1024 or abs(x-xx)>=1024 for _,yy,xx in out): out.append((f,y,x))
        if len(out)==n: break
    return ct,C,out
def agree(P,Cc):
    Pb=cv2.GaussianBlur(P,(0,0),10); Cb=cv2.GaussianBlur(Cc,(0,0),10); return float(np.mean([np.corrcoef(Pb[i:i+512,j:j+512].ravel()[::7],Cb[i:i+512,j:j+512].ravel()[::7])[0,1] for i in (0,512) for j in (0,512)]))
def scale(c,f):
    n=int(round(1024*f/128))*128; return np.stack([cv2.resize(c[:,:,k],(n,n),interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_CUBIC) for k in range(16)],-1)
def dshift(c,k): idx=np.clip(np.arange(16)+k,0,15); return c[:,:,idx]
def blur(c,s): return np.stack([cv2.GaussianBlur(c[:,:,k],(0,0),s) for k in range(16)],-1)
def sharp(c,s,a): f=c.astype(np.float32); return np.clip(f+a*(f-blur(f,s)),0,255).astype(np.uint8)
def zscale(c,f):  # resample along depth about the centre plane
    z=np.clip((np.arange(16)-7.5)*f+7.5,0,15); lo=np.floor(z).astype(int); hi=np.minimum(lo+1,15); w=(z-lo)[None,None,:]; return (c[:,:,lo]*(1-w)+c[:,:,hi]*w).astype(np.uint8)
KN=[("as is",lambda c:c)]+[(f"in-plane scale x{f}",(lambda f:lambda c:scale(c,f))(f)) for f in (0.75,0.875,1.125,1.25,1.5)]+[(f"depth shift {k:+d} planes",(lambda k:lambda c:dshift(c,k))(k)) for k in (-4,-2,2,4)]+[("depth order reversed",lambda c:c[:,:,::-1])]+[(f"depth stretch x{f}",(lambda f:lambda c:zscale(c,f))(f)) for f in (0.6,1.5)]+[("blur 0.7 px",lambda c:blur(c,0.7)),("sharpen (sigma 1.5 px, amount 1)",lambda c:sharp(c,1.5,1.0)),("sharpen (sigma 3 px, amount 1)",lambda c:sharp(c,3,1.0))]
t0=time.time(); data=[]
for r in ("r2","r3"):
    ct,C,crops=crop_for(r,2)
    for _,y,x in crops: data.append((r,np.ascontiguousarray(ct[y:y+1024,x:x+1024]),C[y:y+1024,x:x+1024]))
print("agreement with the standard map, starting weights, crops:", [d[0] for d in data], flush=True); b=None
for nm,fn in KN:
    ag=[]
    for r,c,Cc in data:
        cc=np.ascontiguousarray(fn(c)); P=crop_map(m,cc); P=cv2.resize(P,(1024,1024),interpolation=cv2.INTER_AREA) if P.shape[0]!=1024 else P; ag.append(agree(P,Cc))
    if b is None: b=ag
    print(f"  {nm:34s} " + "  ".join(f"{a:.3f} ({a-b0:+.3f})" for a,b0 in zip(ag,b)) + f"   mean change {np.mean(ag)-np.mean(b):+.3f}   [{time.time()-t0:.0f}s]", flush=True)
