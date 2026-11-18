"""T3 input-null floor. Canonical model (infer_crop.py recipe) on 4096^2 sub-crops of the E3 volume for: real, block64 (in-plane 64x64 block shuffle, same perm all layers),
depthperm (one random permutation of the 62 layers), colshift (independent circular depth shift per voxel column). usage: t3_null.py out_dir loc_idx..."""
import sys,time,os,numpy as np,torch,torch.nn.functional as F,cv2
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/villa/ink-detection/optimized_inference")
from model_resnet3d_3d_decoder import load_model
R="/home/lucaswiman/personal/scrollprize"; out=sys.argv[1]; locs=[int(a) for a in sys.argv[2:]]; os.makedirs(out,exist_ok=True)
LOCS=[(0,0),(0,8192),(8192,0),(8192,8192)]; SZ=4096; T,S,BS=256,128,16; Z0,Z1=23,85
dev=torch.device("cuda"); vol=np.load(f"{R}/data/crop_20230702185753_big/vol_y3584_x14336_12288.npy",mmap_mode="r")
m=load_model(f"{R}/data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt",dev,num_frames=Z1-Z0); net=m.model.eval()
hw=torch.from_numpy(np.outer(np.hanning(T),np.hanning(T)).astype(np.float32)).to(dev)
pos=[(y,x) for y in range(0,SZ-T+1,S) for x in range(0,SZ-T+1,S)]
def nullify(v,kind,seed):
    g=torch.Generator(device="cpu"); g.manual_seed(seed); Z,H,W=v.shape
    if kind=="real": return v
    if kind=="block64":
        n=H//64; perm=torch.randperm(n*n,generator=g).to(dev); b=v.reshape(Z,n,64,n,64).permute(0,1,3,2,4).reshape(Z,n*n,64,64)
        return b[:,perm].reshape(Z,n,n,64,64).permute(0,1,3,2,4).reshape(Z,H,W).contiguous()
    if kind=="depthperm": return v[torch.randperm(Z,generator=g).to(dev)].contiguous()
    if kind=="colshift":
        sh=torch.randint(0,Z,(H,W),generator=g).to(dev); idx=(torch.arange(Z,device=dev)[:,None,None]+sh[None])%Z; return torch.gather(v,0,idx)
for li in locs:
    y0,x0=LOCS[li]; v0=torch.from_numpy(np.ascontiguousarray(vol[Z0:Z1,y0:y0+SZ,x0:x0+SZ])).to(dev)
    for kind in ("real","block64","depthperm","colshift"):
        v=nullify(v0,kind,100+li); acc=torch.zeros(SZ,SZ,device=dev); cnt=torch.zeros(SZ,SZ,device=dev); t0=time.time()
        with torch.inference_mode():
            for i in range(0,len(pos),BS):
                b=pos[i:i+BS]; x=torch.stack([v[:,y:y+T,x_:x_+T] for y,x_ in b]).float().clamp(0,200)/200.0
                with torch.autocast("cuda",dtype=torch.float16): p=net(x.unsqueeze(1))
                p=F.interpolate(torch.sigmoid(p.float()),size=(T,T),mode="bilinear",align_corners=False)[:,0]
                for k,(y,x_) in enumerate(b): acc[y:y+T,x_:x_+T]+=p[k]*hw; cnt[y:y+T,x_:x_+T]+=hw
        pred=(acc/cnt.clamp(min=1e-6)).clamp(0,1).mul(255).byte().cpu().numpy(); cv2.imwrite(f"{out}/loc{li}_{kind}.png",pred)
        print(li,kind,f"{time.time()-t0:.0f}s mean {pred.mean():.1f} frac>0.5 {(pred>127).mean():.3f}",flush=True)
