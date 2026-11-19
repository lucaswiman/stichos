import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, pickle, time; from scipy.stats import spearmanr
from wlib import *; from weave_index import weave_index; from weave_torch import weave_energy
print("cuda",torch.cuda.is_available()); dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
P=torch.tensor(load_r1("none/map000")[:1024,:1024])[None,None].to(dev).requires_grad_(True)
t=time.time(); w=weave_energy(P); w.sum().backward(); torch.cuda.synchronize() if dev.type=="cuda" else None
print("device",dev,"value",w.item(),"numpy",weave_index(P.detach().cpu().numpy()[0,0]),"grad norm",P.grad.norm().item(),"time",time.time()-t)
# ordering on the 61 checkpoints (HOLD frames, 1024 crops)
d=pickle.load(open(f"{OUT}/q3_r1_sel.pkl","rb")); sel=d["sel"]; FR=[(y,x) for y in range(0,2049,512) for x in (1536,2048)]
vt=[];vn=[]
for r in sel:
    Pm=load_r1(f"{r['run']}/map{r['step']:03d}"); fr=torch.stack([torch.tensor(Pm[y:y+1024,x:x+1024]) for y,x in FR])[:,None].to(dev)
    with torch.no_grad(): vt.append(weave_energy(fr).mean().item())
    vn.append(r["W_hold_frames"])
vt,vn=np.array(vt),np.array(vn); print("max abs diff",np.abs(vt-vn).max(),"Spearman torch vs numpy",spearmanr(vt,vn).correlation,"Spearman(-torch,apR)",spearmanr(-vt,[r['apR'] for r in sel]).correlation)
# gradient sanity: small steps along -grad reduce the index
P2=P.detach().clone().requires_grad_(True); g=torch.autograd.grad(weave_energy(P2).sum(),P2)[0]; v0=weave_energy(P2).item()
for lr in (1.0,10.0,100.0):
    with torch.no_grad(): v=weave_energy(P2-lr*g).item()
    print("lr",lr,"index",v0,"->",v,"mean abs pixel change",(lr*g).abs().mean().item())
# 256-crop and batch
x=torch.rand(4,1,256,256,device=dev,requires_grad=True); print("T=256 batch random-noise index",weave_energy(x).detach().cpu().numpy())
