"""E4 sweep inference: canonical 2um ink model with knobs. usage:
 e4_infer.py [--region y0 x0 size] [--outdir D] NAME... ; NAME parsed from CONFIGS below (or 'custom:k=v,k=v').
Knobs: scale (in-plane), dscale (depth), rev (depth reversed), mirror, rot, gain, wsig/wseed (weight noise), stride.
Window = hann + 1e-3 floor (stride-256 tiling would otherwise leave exactly-zero seam rows)."""
import sys,time,json,os,numpy as np,torch,torch.nn.functional as F,cv2,argparse
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/villa/ink-detection/optimized_inference")
from model_resnet3d_3d_decoder import load_model
R="/home/lucaswiman/personal/scrollprize"
VOL=f"{R}/data/crop_20230702185753_big/vol_y3584_x14336_12288.npy"; CK=f"{R}/data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt"
T=256; BS=16; Z0,NZ,ZC=23,62,54
D=dict(scale=1.0,dscale=1.0,rev=0,mirror=0,rot=0,gain=1.0,wsig=0.0,wseed=0,stride=256)
CONFIGS={"base256":{}, "base128":dict(stride=128)}
for s in (0.5,0.71,0.84,1.19,1.41,2.0): CONFIGS[f"k1_s{s}"]=dict(scale=s)
for d in (0.5,0.75,1.5): CONFIGS[f"k2_d{d}"]=dict(dscale=d)
CONFIGS["k3a_rev"]=dict(rev=1); CONFIGS["k3b_mirror"]=dict(mirror=1); CONFIGS["k3c_rot90"]=dict(rot=1)
for g in (0.6,0.8,1.25,1.6): CONFIGS[f"k4_g{g}"]=dict(gain=g)
def parse(n):
    if n.startswith("custom:"):
        c={}
        for kv in n[7:].split(","): k,v=kv.split("="); c[k]=type(D[k])(float(v)) if not isinstance(D[k],int) else int(v)
        return c
    return CONFIGS[n] if n in CONFIGS else {k:type(D[k])(v) for k,v in (kv.split("=") for kv in n.split("__")[1:])} if "__" in n else CONFIGS[n]
def build_vol(cfg,dev,reg):
    y0,x0,S=reg; vol=np.load(VOL,mmap_mode="r"); Zt=vol.shape[0]
    v=torch.empty((NZ,S,S),dtype=torch.uint8,device=dev)
    for k in range(NZ):
        o=(Z0+k-ZC)*cfg["dscale"]; z=ZC-o if cfg["rev"] else ZC+o; z=min(max(z,0),Zt-1); a=int(np.floor(z)); b=min(a+1,Zt-1); w=z-a
        la=torch.from_numpy(np.ascontiguousarray(vol[a,y0:y0+S,x0:x0+S])).to(dev)
        if w>1e-6 and b!=a:
            lb=torch.from_numpy(np.ascontiguousarray(vol[b,y0:y0+S,x0:x0+S])).to(dev)
            v[k]=((1-w)*la.float()+w*lb.float()).round().clamp(0,255).to(torch.uint8)
        else: v[k]=la
    return v
def gk(sig,dev):
    r=int(np.ceil(3*sig)); x=torch.arange(-r,r+1,device=dev).float(); g=torch.exp(-x**2/(2*sig**2)); return g/g.sum()
def tile_scaled(v,y,x,s,dev):
    """tile (T,T) at (y,x) of the volume resampled in-plane by s; returns (Z,T,T) float (0..255 scale)"""
    S=v.shape[1]
    ny0=int(np.floor(y/s))-3; ny1=int(np.ceil((y+T)/s))+3; nx0=int(np.floor(x/s))-3; nx1=int(np.ceil((x+T)/s))+3
    cy0,cy1,cx0,cx1=max(ny0,0),min(ny1,S),max(nx0,0),min(nx1,S)
    p=v[:,cy0:cy1,cx0:cx1].float()[None]
    if s<1:
        g=gk(0.45/s,dev); r=(len(g)-1)//2; p=F.pad(p,(r,r,r,r),mode="replicate")
        p=F.conv2d(p,g.view(1,1,1,-1).expand(p.shape[1],1,1,-1),groups=p.shape[1]); p=F.conv2d(p,g.view(1,1,-1,1).expand(p.shape[1],1,-1,1),groups=p.shape[1])
        p=p[:,:,r:-r,r:-r]
    hh,ww=p.shape[2:]
    ys=((y+torch.arange(T,device=dev)+0.5)/s-0.5-cy0); xs=((x+torch.arange(T,device=dev)+0.5)/s-0.5-cx0)
    gy=2*ys/(hh-1)-1; gx=2*xs/(ww-1)-1
    grid=torch.stack(torch.meshgrid(gy,gx,indexing="ij")[::-1],-1)[None]
    return F.grid_sample(p,grid,mode="bilinear",padding_mode="border",align_corners=True)[0]
def run(name,cfg0,out,reg,vcache):
    cfg={**D,**cfg0}; dev=torch.device("cuda"); y0,x0,S=reg; t0=time.time()
    key=(cfg["dscale"],cfg["rev"])
    if vcache.get("key")!=key: vcache.clear(); torch.cuda.empty_cache(); vcache["v"]=build_vol(cfg,dev,reg); vcache["key"]=key
    v=vcache["v"]
    m=load_model(CK,dev,num_frames=NZ); net=m.model.eval()
    if cfg["wsig"]>0:
        g=torch.Generator().manual_seed(int(cfg["wseed"])+1000)
        with torch.no_grad():
            for n_,p in net.named_parameters():
                if p.ndim>=2: p.mul_(1+cfg["wsig"]*torch.randn(p.shape,generator=g).to(p.device,p.dtype))
    s=cfg["scale"]; Ss=int(round(S*s)); st=cfg["stride"]
    grid=lambda L:(lambda xs:xs+([L-T] if xs[-1]!=L-T else []))(list(range(0,L-T+1,st)))
    pos=[(y,x) for y in grid(Ss) for x in grid(Ss)]
    acc=torch.zeros(Ss,Ss,device=dev); cnt=torch.zeros(Ss,Ss,device=dev)
    hw=torch.from_numpy(np.outer(np.hanning(T),np.hanning(T)).astype(np.float32)).to(dev)+1e-3
    with torch.inference_mode():
        for i in range(0,len(pos),BS):
            b=pos[i:i+BS]
            if s==1.0: x=torch.stack([v[:,y:y+T,x_:x_+T] for y,x_ in b]).float()
            else: x=torch.stack([tile_scaled(v,y,x_,s,dev) for y,x_ in b])
            x=(x*cfg["gain"]).clamp(0,200)/200.0
            if cfg["mirror"]: x=x.flip(-1)
            if cfg["rot"]: x=torch.rot90(x,1,(-2,-1))
            with torch.autocast("cuda",dtype=torch.float16): p=net(x.unsqueeze(1))
            p=torch.sigmoid(p.float()); p=F.interpolate(p,size=(T,T),mode="bilinear",align_corners=False)[:,0]
            if cfg["rot"]: p=torch.rot90(p,-1,(-2,-1))
            if cfg["mirror"]: p=p.flip(-1)
            for k,(y,x_) in enumerate(b): acc[y:y+T,x_:x_+T]+=p[k]*hw; cnt[y:y+T,x_:x_+T]+=hw
            if (i//BS)%50==0: print(name,i,len(pos),f"{time.time()-t0:.0f}s",flush=True)
    P=(acc/cnt.clamp(min=1e-6)).clamp(0,1).cpu().numpy()
    if Ss!=S: P=cv2.resize(P,(S,S),interpolation=cv2.INTER_AREA if Ss>S else cv2.INTER_LINEAR)
    u=(P*255).round().astype(np.uint8); cv2.imwrite(out,u)
    print(name,"done",f"{time.time()-t0:.0f}s","mean",u.mean(),"std",u.std(),flush=True)
    del net,m,acc,cnt; torch.cuda.empty_cache()
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("names",nargs="+"); ap.add_argument("--region",type=int,nargs=3,default=[0,0,12288]); ap.add_argument("--outdir",default=f"{R}/outputs/scoring_eval/E4/maps")
    a=ap.parse_args(); os.makedirs(a.outdir,exist_ok=True); vc={}
    for n in a.names:
        out=f"{a.outdir}/{n}.png"
        if os.path.exists(out): print("skip",n); continue
        run(n,parse(n),out,a.region,vc)
