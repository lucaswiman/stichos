"""Cache proofread, voxelized writing faces with separately held-out scroll and blocks."""
import sys
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import requests
import tifffile
from raw_sheet_model import OUT,DATA

BASE="https://dl.ash2txt.org/datasets/seg-derived-recto-surfaces/"


def read(name,kind):
    f=name+("_0000.tif" if kind=="imagesTr" else ".tif")
    p=DATA/"recto_source"/f
    p.parent.mkdir(exist_ok=True,parents=True)
    for attempt in range(3):
        if not p.exists():
            res=requests.get(BASE+kind+"/"+f,timeout=90);res.raise_for_status()
            tmp=p.with_suffix(".part");tmp.write_bytes(res.content);tmp.replace(p)
        try:
            return tifffile.imread(p)
        except (OSError,ValueError):
            if attempt==2:raise
            p.unlink()


def prepare(name):
    dest=DATA/"recto"/(name+".npz")
    if dest.exists():return
    x=read(name,"imagesTr");y=read(name,"labelsTr")
    assert x.shape==y.shape and x.ndim==3 and y.max() in (1,255)
    if x.dtype.itemsize>1:
        a,b=np.percentile(x[::3,::3,::3],[.5,99.5])
        x=np.uint8(np.clip((x.astype("float32")-a)*255/max(1,b-a),0,255))
    assert x.dtype==np.uint8
    y=y>0
    seed=int(hashlib.sha256(name.encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    grid=np.stack(np.meshgrid(*(np.arange(rng.integers(1,8),s-36,40) for s in x.shape),indexing="ij"),axis=-1).reshape(-1,3)
    coords=grid[rng.permutation(len(grid))[:64]]
    a=[];b=[]
    for pos in coords:
        sel=tuple(slice(v,v+36) for v in pos)
        a.append(x[sel]);b.append(y[sel])
    dest.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest,ct=np.stack(a),recto=np.stack(b),starts=coords)
    print(name,flush=True)


def main(target_geometry=False):
    names=sorted(set(re.findall(r'href="([\w]+)_0000.tif"',requests.get(BASE+"imagesTr/",timeout=30).text)))
    rng=np.random.default_rng(74621)
    split=dict(train=[],validation=[],test=[])
    for prefix,ntrain,nval in (("s4",24,6),("s5",10,4)):
        pool=rng.permutation([n for n in names if n.startswith(prefix+"_")]).tolist()
        def coord(n):return np.array(list(map(int,re.findall(r'[zyx](\d+)',n))))
        val=[]
        for n in pool:
            if all(np.abs(coord(n)-coord(v)).max()>=400 for v in val):val.append(n)
            if len(val)==nval:break
        train=[n for n in pool if all(np.abs(coord(n)-coord(v)).max()>=400 for v in val)][:ntrain]
        assert len(train)==ntrain and len(val)==nval
        split["train"]+=train;split["validation"]+=val
    test=[n for n in names if n.startswith("s1_") and int(re.search(r'z(\d+)',n)[1])>=4000]
    split["test"]=rng.choice(test,20,replace=False).tolist()
    if target_geometry:
        # Scroll 1 annotations in this arm lie below the locked recto test band.
        early=[n for n in names if n.startswith("s1_") and int(re.search(r'z(\d+)',n)[1])<=3000]
        split["train"]+=rng.choice(early,16,replace=False).tolist()
    (OUT/("adapt_recto_split.json" if target_geometry else "recto_split.json")).write_text(json.dumps(split,indent=2))
    with ThreadPoolExecutor(6) as pool:list(pool.map(prepare,sum(split.values(),[])))


if __name__=="__main__":main("--target-geometry" in sys.argv)
