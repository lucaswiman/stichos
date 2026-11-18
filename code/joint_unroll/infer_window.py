"""Windowed canonical-model inference (from infer_handicap.py) with .npy output and optional depth-attention readout.
--y0 --x0 --size: local crop coords (multiples of 128 keep tiles aligned). --zshift N moves the 62-layer window.
--attn saves expected depth index (in input layers 0..61) and peak softmax weight, Hann-blended at 1/4 resolution."""
import sys,time,argparse,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/villa/ink-detection/optimized_inference")
from model_resnet3d_3d_decoder import load_model
ap=argparse.ArgumentParser(); ap.add_argument("vol_p"); ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--z0",type=int,default=23); ap.add_argument("--z1",type=int,default=85)
ap.add_argument("--zshift",type=int,default=0); ap.add_argument("--y0",type=int,default=0); ap.add_argument("--x0",type=int,default=0)
ap.add_argument("--size",type=int,default=0); ap.add_argument("--attn",action="store_true"); ap.add_argument("--bs",type=int,default=8)
ap.add_argument("--max_tiles",type=int,default=0)
a=ap.parse_args()
z0,z1=a.z0+a.zshift,a.z1+a.zshift
T,S=256,128; dev=torch.device("cuda")
vol=np.load(a.vol_p,mmap_mode="r"); Z,H0,W0=vol.shape
sz=a.size or min(H0,W0)
v=torch.from_numpy(np.ascontiguousarray(vol[z0:z1,a.y0:a.y0+sz,a.x0:a.x0+sz])).to(dev); H=W=sz
m=load_model(a.ckpt,dev,num_frames=z1-z0); net=m.model.eval()
store={}
if a.attn:
    def hook(mod,inp,out): store["a"]=out.detach()
    net.decoder.depth_collapse.attn_conv.register_forward_hook(hook)
def grid(L):
    xs=list(range(0,L-T+1,S))
    if xs[-1]!=L-T: xs.append(L-T)
    return xs
pos=[(y,x) for y in grid(H) for x in grid(W)]
if a.max_tiles: pos=pos[:a.max_tiles]
acc=torch.zeros(H,W,device=dev); cnt=torch.zeros(H,W,device=dev)
hw=torch.from_numpy(np.outer(np.hanning(T),np.hanning(T)).astype(np.float32)).to(dev)
q=4; Hq=H//q; hq=F.avg_pool2d(hw[None,None],q)[0,0]; Tq=T//q
accE=torch.zeros(Hq,Hq,device=dev); accP=torch.zeros(Hq,Hq,device=dev); cntq=torch.zeros(Hq,Hq,device=dev)
t0=time.time()
with torch.inference_mode():
    for i in range(0,len(pos),a.bs):
        b=pos[i:i+a.bs]
        x=torch.stack([v[:,y:y+T,x_:x_+T] for y,x_ in b]).float().clamp(0,200)/200.0
        with torch.autocast("cuda",dtype=torch.float16): p=net(x.unsqueeze(1))
        p=torch.sigmoid(p.float()); p=F.interpolate(p,size=(T,T),mode="bilinear",align_corners=False)[:,0]
        if a.attn:
            at=store["a"].float()[:,0]            # B,D,h,w
            D=at.shape[1]; w_=F.softmax(at,1); idx=torch.arange(D,device=dev,dtype=torch.float32).view(1,D,1,1)*((z1-z0)/D) + 0.5*((z1-z0)/D-1)*0
            e=(w_*idx).sum(1); pk=w_.max(1).values
            e=F.interpolate(e[:,None],size=(Tq,Tq),mode="bilinear",align_corners=False)[:,0]; pk=F.interpolate(pk[:,None],size=(Tq,Tq),mode="bilinear",align_corners=False)[:,0]
        for k,(y,x_) in enumerate(b):
            acc[y:y+T,x_:x_+T]+=p[k]*hw; cnt[y:y+T,x_:x_+T]+=hw
            if a.attn:
                yq,xq=y//q,x_//q; accE[yq:yq+Tq,xq:xq+Tq]+=e[k]*hq; accP[yq:yq+Tq,xq:xq+Tq]+=pk[k]*hq; cntq[yq:yq+Tq,xq:xq+Tq]+=hq
        if (i//a.bs)%20==0: print(i,len(pos),f"{time.time()-t0:.0f}s",f"attnD={D if a.attn else ''}",flush=True)
pred=(acc/cnt.clamp(min=1e-6)).clamp(0,1).cpu().numpy().astype(np.float32)
np.save(a.out,pred)
if a.attn: np.savez(a.out.replace(".npy","_attn.npz"),expd=(accE/cntq.clamp(min=1e-6)).cpu().numpy(),peak=(accP/cntq.clamp(min=1e-6)).cpu().numpy(),D=D)
print("seconds",time.time()-t0,"tiles",len(pos),"mean",pred.mean(),flush=True)
