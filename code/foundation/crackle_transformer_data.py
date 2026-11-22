"""Build equal-geometry ink-model crops, donor splits and matched evaluation pairs."""
import argparse
import json

import cv2
import numpy as np
import tifffile
from scipy.ndimage import distance_transform_cdt

from crackle_data import CACHE, ROOT, download, fragment_url
from crackle_probe import BLOCK, PILOTS, load_data, reduced
from crackle_scores import read, paris_regions
from crackle_transformer_ssl import FOUNDATION, RUN

WIDTH = 104
DEPTHS = tuple(range(8,54,3))
DATA = ROOT/"data/crackle/transformer"


def patch(a,y,x,width=WIDTH):
    r = width//2
    return a[y-r:y-r+width,x-r:x-r+width]


def fragment(name):
    planes = []
    for z in DEPTHS:
        path=CACHE/name/f"{z:02}.tif"
        download((fragment_url(int(name))+f"surface_volume/{z:02}.tif",path))
        im=reduced(tifffile.imread(path))
        planes.append(np.clip(np.rint(im/256),0,255).astype("uint8"))
    return np.stack(planes,axis=-1)


def native_labels(name):
    _, pos, neg, _ = load_data(name)
    return pos, np.where(pos,2,neg.astype("uint8")).astype("uint8")


def train():
    manifest=json.loads((FOUNDATION/"manifest.json").read_text())
    split=json.loads((FOUNDATION/"seen_scroll_data/data.json").read_text())
    vols=np.load(FOUNDATION/"train_ct.npy",mmap_mode="r")
    labs=np.load(FOUNDATION/"train_label.npy",mmap_mode="r")
    X,Y,meta=[],[],[]
    rng=np.random.default_rng(8721)
    part={i:"adapt" for i in split["adapt_indices"]} | {i:"cal" for i in split["calibration_indices"]}
    pitch={"PHerc0814":9.362,"PHerc0009B":8.64}
    for i,row in enumerate(manifest["train"]):
        obj=row["object"]
        # Scale both CT and traces into a common nominal 9.6 µm lateral grid.
        n=int(round(WIDTH*9.6/pitch[obj]))
        for y,x in rng.integers(n//2,128-(n+1)//2+1,size=(4,2)):
            slab=patch(vols[i],y,x,n)
            ct=np.concatenate([cv2.resize(slab[...,j:j+4],(WIDTH,WIDTH),interpolation=cv2.INTER_AREA)
                               for j in range(0,16,4)],axis=-1)
            lab=cv2.resize(patch(labs[i],y,x,n),(WIDTH,WIDTH),interpolation=cv2.INTER_NEAREST)
            if not lab[48:56,48:56].any():
                continue
            X.append(ct);Y.append(lab[48:56,48:56])
            meta.append((obj,part[i],row["segment"],i,int(y),int(x)))
    ct=fragment("1")
    _,lab=native_labels("1")
    sites=sorted({tuple(c) for r in read("1") for c in r["yx"]})
    blocks=sorted({(y//BLOCK,x//BLOCK) for y,x in sites})
    cal={blocks[i] for i in rng.permutation(len(blocks))[::5]}
    for y,x in sites:
        by,bx=y//BLOCK,x//BLOCK
        start=np.array([y,x])-WIDTH//2
        stop=start+WIDTH-1
        if (start//BLOCK!=[by,bx]).any() or (stop//BLOCK!=[by,bx]).any() or (stop>=ct.shape[:2]).any():
            continue
        X.append(patch(ct,y,x));Y.append(patch(lab,y,x,8))
        meta.append(("Fragment1","cal" if (by,bx) in cal else "adapt",f"{by}_{bx}",-1,y,x))
    DATA.mkdir(exist_ok=True,parents=True)
    np.save(DATA/"train.npy",np.stack(X))
    np.save(DATA/"labels.npy",np.stack(Y))
    (DATA/"donors.json").write_text(json.dumps(meta))
    for obj in [*pitch,"Fragment1"]:
        a={r[2] for r in meta if r[:2]==(obj,"adapt")}
        b={r[2] for r in meta if r[:2]==(obj,"cal")}
        assert a and b and not a&b
    print("donors",len(X),flush=True)


def evaluation():
    previous=FOUNDATION/"crackle"
    audited=json.loads((previous/"audit_selection.json").read_text())["visible_cleft"]
    order=json.loads((previous/"audit_index.json").read_text())
    indexes={order[s][j-1] for s,ids in audited.items() for j in ids}
    rows=[dict(r,audited=i in indexes) for i,r in enumerate(read("3"))]
    rows.extend(dict(r,audited=False) for r in paris_regions() if r["name"]!="pilot_r7")
    rows=[r for r in rows if r["size"]==103 or
          (r["name"]=="3" and r["size"]==25 and (r["named"] or r["audited"]))]
    xs, masks, result=[],[],[]
    for name in sorted({r["name"] for r in rows}):
        if name=="3":
            ct=fragment(name)
            pos,_=native_labels(name)
        else:
            ct=np.load(PILOTS/name/"s1_ds4_16pl.npy",mmap_mode="r")
            _,pos,_,_=load_data(name)
        core=distance_transform_cdt(pos,metric="chessboard")>=2
        for row in (r for r in rows if r["name"]==name):
            crops=[patch(ct,y,x) for y,x in row["yx"]]
            if any(a.shape!=(WIDTH,WIDTH,16) for a in crops):
                continue
            mask=patch(core,*row["yx"][0]).copy()
            # Align the translated stencil with the earlier odd-sized pair.
            r=row["size"]//2
            support=np.zeros_like(mask)
            support[52-r:53+r,52-r:53+r]=True
            masks.append(mask&support)
            xs.append(np.stack(crops))
            result.append({k:row[k] for k in ("name","size","block","named","audited","yx")})
    DATA.mkdir(exist_ok=True,parents=True)
    np.save(DATA/"test.npy",np.stack(xs))
    np.save(DATA/"masks.npy",np.stack(masks))
    (DATA/"test.json").write_text(json.dumps(result))
    print("test",len(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["train","eval"])
    args=parser.parse_args()
    cv2.setNumThreads(1)
    (train if args.phase=="train" else evaluation)()
