"""S1.5 Is the backprop gradient wrt depth offset meaningful? python -I s15_grad.py"""
import sys,time,json,numpy as np,torch,cv2
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/villa/ink-detection/optimized_inference"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/joint_unroll")
from model_resnet3d_3d_decoder import load_model
import common as C
dev=C.dev; vol=np.load(C.VOL,mmap_mode="r"); base=cv2.imread(C.BASE,0)
rng=np.random.default_rng(0); r0,r1,c0,c1=C.W_
tiles=[]
while len(tiles)<64:
    y=int(rng.integers(r0,r1-256)); x=int(rng.integers(c0,c1-256))
    if (base[y:y+256,x:x+256]>127).mean()>=0.2: tiles.append((y,x))
m=load_model(C.CKPT,dev,num_frames=62); net=m.model.eval()
for p in net.parameters(): p.requires_grad_(False)
def fwd(x):
    with torch.autocast("cuda",dtype=torch.float16): o=net(x.unsqueeze(1))
    return torch.sigmoid(o.float()).mean(dim=(1,2,3))   # per-tile mean prob
def load(y,x,z0): return torch.from_numpy(np.ascontiguousarray(vol[z0:z0+62,y:y+256,x:x+256])).to(dev).float()
ana=[];f1=[];f4=[];BS=4; t_fb=0; nfb=0
for i in range(0,64,BS):
    b=tiles[i:i+BS]
    big=torch.stack([torch.from_numpy(np.ascontiguousarray(vol[19:19+62+8+1,y:y+256,x:x+256])).to(dev).float() for y,x in b])  # layers 19..89
    clipd=big.clamp(0,200)/200.0
    def win(s): return clipd[:,23+s-19:23+s-19+62]
    x0_=win(0).clone().requires_grad_(True)
    torch.cuda.synchronize(); t0=time.time()
    o=fwd(x0_); o.sum().backward(); torch.cuda.synchronize(); t_fb+=time.time()-t0; nfb+=len(b)
    dx=win(1)-win(0)
    ana+=list((x0_.grad*dx).sum(dim=(1,2,3)).cpu().numpy())
    with torch.no_grad():
        f1+=list(((fwd(win(1))-fwd(win(-1)))/2).cpu().numpy()); f4+=list(((fwd(win(4))-fwd(win(-4)))/8).cpu().numpy())
ana,f1,f4=map(np.array,(ana,f1,f4))
def rep(f,name):
    s=np.mean(np.sign(ana)==np.sign(f)); r=np.corrcoef(ana,f)[0,1]; return dict(name=name,sign_agree=float(s),corr=float(r))
res=dict(n=64,tiles_per_s_fwd_bwd_bs4=nfb/t_fb,ana_vs_fd4=rep(f4,"fd4"),ana_vs_fd1=rep(f1,"fd1"),fd1_vs_fd4=dict(sign=float(np.mean(np.sign(f1)==np.sign(f4))),corr=float(np.corrcoef(f1,f4)[0,1])),
  rms=dict(ana=float(np.sqrt((ana**2).mean())),fd1=float(np.sqrt((f1**2).mean())),fd4=float(np.sqrt((f4**2).mean()))),peak_gb=torch.cuda.max_memory_allocated()/2**30)
res["pass"]=bool(res["ana_vs_fd4"]["sign_agree"]>=0.75 and res["ana_vs_fd4"]["corr"]>=0.5)
print(json.dumps(res,indent=1)); json.dump(res,open(f"{C.S1}/s15.json","w"),indent=1)
np.savez(f"{C.S1}/s15_raw.npz",ana=ana,f1=f1,f4=f4,tiles=np.array(tiles))
