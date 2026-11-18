"""Sliding-window inference of ink_canonical_2um (ResNet3D-152 + 3D decoder) on a (Z,H,W) uint8 crop.
Mirrors villa/ink-detection/optimized_inference: clip 0..200, /200, tile 256, stride 128, 62 layers, sigmoid, hann blend."""
import sys,time,numpy as np,torch,torch.nn.functional as F,cv2
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/villa/ink-detection/optimized_inference")
from model_resnet3d_3d_decoder import load_model
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("vol_p"); ap.add_argument("ckpt"); ap.add_argument("out"); ap.add_argument("z0",type=int); ap.add_argument("z1",type=int)
ap.add_argument("--noise",type=float,default=0.0,help="Gaussian noise sigma on the 0..200 input scale (fixed seed, added to the uint8 volume once so overlapping tiles agree)")
ap.add_argument("--zshift",type=int,default=0,help="offset the layer window by N layers")
a=ap.parse_args(); vol_p,ckpt,out=a.vol_p,a.ckpt,a.out; z0,z1=a.z0+a.zshift,a.z1+a.zshift
T,S,BS=256,128,16
dev=torch.device("cuda")
vol=np.load(vol_p,mmap_mode="r"); Z,H,W=vol.shape
print("loading crop",vol.shape,flush=True)
v=torch.from_numpy(np.ascontiguousarray(vol[z0:z1])).to(dev)  # uint8 on GPU (62,H,W)
if a.noise>0:
    g=torch.Generator(device=dev); g.manual_seed(1234)
    for k in range(v.shape[0]):
        v[k]=(v[k].float()+a.noise*torch.randn(v[k].shape,device=dev,generator=g)).round().clamp(0,255).to(torch.uint8)
    print("noise added",a.noise,flush=True)
m=load_model(ckpt,dev,num_frames=z1-z0); net=m.model.eval()
def grid(L): 
    xs=list(range(0,L-T+1,S)); 
    if xs[-1]!=L-T: xs.append(L-T)
    return xs
pos=[(y,x) for y in grid(H) for x in grid(W)]
acc=torch.zeros(H,W,device=dev); cnt=torch.zeros(H,W,device=dev)
hw=torch.from_numpy(np.outer(np.hanning(T),np.hanning(T)).astype(np.float32)).to(dev)
t0=time.time()
with torch.inference_mode():
    for i in range(0,len(pos),BS):
        b=pos[i:i+BS]
        x=torch.stack([v[:,y:y+T,x_:x_+T] for y,x_ in b]).float().clamp(0,200)/200.0  # (B,Z,T,T)
        with torch.autocast("cuda",dtype=torch.float16):
            p=net(x.unsqueeze(1))
        p=torch.sigmoid(p.float()); p=F.interpolate(p,size=(T,T),mode="bilinear",align_corners=False)[:,0]
        for k,(y,x_) in enumerate(b):
            acc[y:y+T,x_:x_+T]+=p[k]*hw; cnt[y:y+T,x_:x_+T]+=hw
        if (i//BS)%10==0: print(i,len(pos),f"{time.time()-t0:.0f}s",flush=True)
pred=(acc/cnt.clamp(min=1e-6)).clamp(0,1).mul(255).byte().cpu().numpy()
cv2.imwrite(out,pred); print("inference seconds",time.time()-t0,"saved",out,pred.shape,pred.mean())
