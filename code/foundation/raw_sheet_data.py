"""Prepare measured CT and conservative gap references between two distinct sheets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import requests
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[2]
DATA=Path(os.environ.get("RAW_SHEET_DATA",ROOT/"data/raw_sheet"))
OUT=ROOT/"outputs/foundation/raw_sheet"
BASE="https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumetric-instance-labels/instance-labels-harmonized/"
SIDE=36
HALO=16


def nrrd(folder,name,kind):
    filename=f"{name}_{kind}.nrrd"
    path=folder/filename
    for attempt in range(3):
        try:
            if not path.exists():
                r=requests.get(BASE+name+"/"+filename,timeout=120)
                r.raise_for_status()
                if r.status_code!=200:
                    raise OSError(f"Expected a complete NRRD, got {r.status_code}")
                tmp=path.with_suffix(".part")
                tmp.write_bytes(r.content);tmp.replace(path)
            header,body=path.read_bytes().split(b"\n\n",1)
            info=dict(line.split(": ",1) for line in header.decode().splitlines() if ": " in line and not line.startswith("#"))
            dtype={"unsigned char":"u1","uchar":"u1","uint8":"u1","uint16":"<u2","unsigned short":"<u2","ushort":"<u2"}[info["type"]]
            shape=list(map(int,info["sizes"].split()))[::-1]
            buf=gzip.decompress(body) if info["encoding"] in ("gzip","gz") else body
            return np.frombuffer(buf,dtype=dtype).reshape(shape),info
        except (OSError,requests.RequestException,ValueError):
            if attempt==2:raise
            if path.exists():path.unlink()


def geometry(labels):
    """Air proxy requires two different annotated sheet IDs on opposite sides.
    Voxel counts and gray values play no role in the definition."""
    occupied=labels>0
    neighbors=ndi.generate_binary_structure(3,1)
    near=ndi.binary_dilation(occupied,neighbors,iterations=2)
    boundary=occupied&~ndi.binary_erosion(occupied,neighbors)
    gap=np.zeros(labels.shape,bool)
    for axis in range(3):
        li=np.moveaxis(labels,axis,0)
        k=np.arange(len(li),dtype="int16")[:,None,None]
        lower=np.maximum.accumulate(np.where(li>0,k,-1000),axis=0)
        upper=np.minimum.accumulate(np.where(li>0,k,1000)[::-1],axis=0)[::-1]
        ids_lo=np.take_along_axis(li,lower.clip(0,len(li)-1),axis=0)
        ids_hi=np.take_along_axis(li,upper.clip(0,len(li)-1),axis=0)
        mid=(upper-lower<=32)&(ids_lo!=ids_hi)&(ids_lo>0)&(ids_hi>0)
        gap|=np.moveaxis(mid,0,axis)
    gap&=~near
    return np.where(gap,1,np.where(boundary,3,np.where(occupied,2,0))).astype("uint8")


def preprocess(name):
    dest=DATA/"cubes"/(name+".npz")
    if dest.exists():return
    folder=DATA/"source"/name
    folder.mkdir(parents=True,exist_ok=True)
    ct,h=nrrd(folder,name,"volume");lab,hh=nrrd(folder,name,"mask")
    assert ct.shape==lab.shape==(256,256,256)
    if any(key not in h or key not in hh or h[key]!=hh[key] for key in ("space origin","space directions")):
        print("Excluded contradictory NRRD headers",name,flush=True)
        return
    # Keep original CT values. Per-volume robust normalization is applied to both raw datasets.
    if ct.dtype.itemsize==2:
        lo,hi=np.percentile(ct[::3,::3,::3],[.5,99.5])
        ct=np.uint8(np.clip((ct.astype("float32")-lo)*255/max(1,hi-lo),0,255))
    # Draw the same number of disjoint candidate boxes per cube independent of labels and CT.
    rng=np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:10],16))
    offset=rng.integers(0,8,size=3)
    coords=np.stack(np.meshgrid(*(np.arange(HALO+v,256-HALO-SIDE+1,44) for v in offset),indexing="ij"),axis=-1).reshape(-1,3)
    coords=coords[rng.permutation(len(coords))[:48]]
    xs=[];ys=[];ids=[]
    for pos in coords:
        border=tuple(slice(v-HALO,v+SIDE+HALO) for v in pos)
        core=tuple(slice(v,v+SIDE) for v in pos)
        ref=geometry(lab[border])[HALO:-HALO,HALO:-HALO,HALO:-HALO]
        xs.append(ct[core]);ys.append(ref);ids.append(len(np.unique(lab[core]))-int((lab[core]==0).any()))
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,ct=np.stack(xs),labels=np.stack(ys),starts=coords,instances=ids)
    print(name,flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    names=sorted(set(re.findall(r'href="(\d+_\d+_\d+)/"',requests.get(BASE,timeout=30).text)))
    if len(names)<70:raise ValueError("Unexpected corpus listing")
    rng=np.random.default_rng(1397)
    def pick(a,n):return sorted(rng.choice(a,min(n,len(a)),replace=False).tolist())
    splits=dict(train=pick([s for s in names if int(s[:5])<=2256],32),
                validation=pick([s for s in names if 7000<int(s[:5])<9500],8),
                test=pick([s for s in names if int(s[:5])>=10192],20))
    (OUT/"split.json").write_text(json.dumps(splits,indent=2))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(preprocess,sum(splits.values(),[])))
    kept={k:[v for v in names if (DATA/"cubes"/(v+".npz")).exists()] for k,names in splits.items()}
    (OUT/"usable.json").write_text(json.dumps(kept,indent=2))


if __name__=="__main__":main()
