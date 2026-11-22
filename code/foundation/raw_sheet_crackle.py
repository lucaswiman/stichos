"""Apply learned raw-CT interface confidence to the established 2D crackle scores."""
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
import cv2
import numpy as np
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F
from raw_sheet_model import DATA,ROOT,OUT,normalize,load_model
from raw_sheet_recto import load_recto
from raw_sheet_ink import OFFSETS,PRIOR
from crackle_transformer_evaluate import origins,summary
from dinovol_patch_compare import mesh_data
from ct_cubes import Grid
from original_crackle_model import load as load_crackle,scan

REMOTE="PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"


def measured(cases,locations,normals):
    grid=Grid(DATA/"world_l2",REMOTE)
    allcoords=np.concatenate(locations)
    centers=(allcoords-1.5)/4
    ok=np.all(np.isfinite(centers)&(centers>17)&(centers<grid.shape-17),axis=1)
    starts=np.floor(np.where(ok[:,None],centers,18)).astype(int)-16
    def keys(pos):
        return list(product(*(range(a,b+1) for a,b in zip(pos//128,(pos+32)//128))))
    needed=sorted(set(k for pos in starts[ok] for k in keys(pos)))
    def fetch(k):
        grid.read("/".join(map(str,k)))
    with ThreadPoolExecutor(10) as ex:list(ex.map(fetch,needed))
    grid.chunk=lru_cache(64)(grid.chunk)
    off=(np.arange(36,dtype="float32")-17.5)*(8/9.6)
    lattice=np.stack(np.meshgrid(off,off,off,indexing="ij"))
    xx=np.zeros((len(centers),36,36,36),dtype="uint8")
    for j in np.flatnonzero(ok):
        s=starts[j];v=grid.box(s,s+33)
        if v is None:ok[j]=False;continue
        query=lattice+(centers[j]-s)[:,None,None,None]
        xx[j]=ndi.map_coordinates(v,query,order=1,prefilter=False)
        if (xx[j]>0).mean()<.98:ok[j]=False
    return xx,ok,np.concatenate(normals)


@torch.inference_mode()
def gates(x,normal,adapt):
    result={}
    off=OFFSETS[None,:,None]*normal[:,None,:]/8
    coords=torch.from_numpy((2*off[:,:,::-1].copy()/36).astype("float32")).cuda()[:,:,None,None,:]
    branches={"boundary":[load_model(j) for j in (38,81)],"recto":[load_recto(j) for j in (38,81)]}
    if adapt:branches["adapt"]=[load_recto(j,True) for j in (38,81)]
    for k,models in branches.items():
        scores=[]
        for s in range(0,len(x),16):
            v=normalize(torch.from_numpy(x[s:s+16]).cuda().float()[:,None]);values=[]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for m in models:
                    if k=="boundary":z,_=m(v);p=z.float().softmax(1)[:,2:3]
                    else:
                        z,face,_=m(v);p=(1-z.float().softmax(1)[:,:1])*face.float().sigmoid()
                    a=F.grid_sample(p.float(),coords[s:s+len(v)],align_corners=False)
                    values.append(a[:,0,:,0,0])
            scores.append(torch.stack(values).mean(0).cpu().numpy()@PRIOR)
        result[k]=np.concatenate(scores)
    return result


def main():
    torch.set_num_threads(2);cv2.setNumThreads(2)
    path=DATA/"crackle_sites.npz"
    cases=[r for r in json.loads((ROOT/"data/crackle/transformer/test.json").read_text()) if r["name"].startswith("pilot")]
    if not path.exists():
        xyz,valid,normals,scale=mesh_data(ROOT/"data/s2_mesh")
        loc=[];axis=[];crackle=[]
        coords=origins();models=[load_crackle(j) for j in (0,1)]
        for key in sorted({r["name"] for r in cases}):
            pts=np.asarray([r["yx"] for r in cases if r["name"]==key]).reshape(-1,2)
            uv=((np.array(coords[key])+4*pts+1.5)*scale).T
            good=ndi.map_coordinates(valid.astype("float32"),uv,order=1)>.999
            def sample(v):
                return np.stack([ndi.map_coordinates(v[...,j],uv,order=1) for j in range(3)],1)
            center=sample(xyz);center[~good]=np.nan
            n=sample(normals);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-8)
            loc.append(center);axis.append(n)
            slab=np.load(ROOT/"outputs/scorer_loss"/key/"s1_ds4_16pl.npy",mmap_mode="r")
            image=cv2.resize(slab[:,:,7],None,fx=1.2,fy=1.2,interpolation=cv2.INTER_CUBIC)
            p=sum(scan(m,image) for m in models)*.5
            where=np.rint((pts+.5)*1.2-.5).astype(int)
            crackle.extend(p[where[:,0],where[:,1]])
        x,ok,n=measured(cases,loc,axis)
        np.savez_compressed(path,x=x,ok=ok,n=n,crackle=crackle)
    d=dict(np.load(path));raw=d["crackle"]
    limits=gates(d["x"],d["n"],(OUT/"adapt_recto_81.pt").exists())
    scores={"crackle":raw}
    for k,p in limits.items():
        scores[k+"_only"]=p;scores["crackle_"+k]=raw*p
    good=d["ok"].reshape(-1,3)[:,[0,2]].all(1)
    names=np.array(sorted([r["name"] for r in cases]))[good]
    def wins(a):
        v=a.reshape(-1,3)[good];diff=v[:,0]-v[:,2]
        return (diff>0)+.5*(diff==0)
    ref=wins(raw);result={}
    for name,p in scores.items():
        w=wins(p);result[name]=summary(w,names)
        result[name]["difference_vs_crackle"]=summary(w-ref,names)
    (OUT/"crackle_gate.json").write_text(json.dumps(result,indent=2))
    print(int(good.sum()),{k:round(v["mean"],3) for k,v in result.items()},flush=True)


if __name__=="__main__":main()
