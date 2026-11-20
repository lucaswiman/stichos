"""Sliding-window inference of ink_canonical_2um (ResNet3D-152 + 3D decoder) on a (Z,H,W) uint8 crop.
Mirrors villa/ink-detection/optimized_inference: clip 0..200, /200, tile 256, stride 128, 62 layers, sigmoid, hann blend."""
import sys,time,numpy as np,torch,torch.nn.functional as F,cv2
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/villa/ink-detection/optimized_inference")
from model_resnet3d_3d_decoder import load_model
vol_p,ckpt,out,z0,z1=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
T,S,BS=256,128,16
dev=torch.device("cuda")
vol=np.load(vol_p,mmap_mode="r"); Z,H,W=vol.shape
print("loading crop",vol.shape,flush=True)
v=torch.from_numpy(np.ascontiguousarray(vol[z0:z1])).to(dev)  # uint8 on GPU (62,H,W)
if len(sys.argv)>6 and sys.argv[6]=='rev': v=v.flip(0)  # reversed depth order (for meshes whose facing is unknown)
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
