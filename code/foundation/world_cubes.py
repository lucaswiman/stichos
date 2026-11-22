"""Read out native-coordinate compact 3D features at registered mesh positions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dino_surface import CACHE, fit, score, training_pixels
from train_cubes import OUT, atomic, new_encoder, write_json


@torch.inference_mode()
def extract(net,ct,positions):
    features=[]
    for i in range(0,len(ct),8):
        x=torch.from_numpy(np.array(ct[i:i+8])).cuda().float()[:,None]
        pts=torch.from_numpy(np.nan_to_num(positions[i:i+8],nan=0)).cuda()
        # Stored positions and cubes are ZYX; grid_sample takes queries in XYZ.
        grid=(2*(pts.flip(-1)+.5)/ct.shape[-1]-1)[:,None]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            f=net(x)
        sample=F.grid_sample(f.float(),grid,mode="bilinear",align_corners=False,padding_mode="border")
        features.append(sample[:,:,0].permute(0,2,3,1).cpu().numpy())
    return np.concatenate(features)


def main(args):
    torch.set_num_threads(2)
    folder=OUT/f"volume_{args.pretrain}_{args.transfer}"
    out=folder/"world"
    out.mkdir(exist_ok=True)
    m=json.loads((OUT/"manifest.json").read_text())
    data={}
    for split in ("train","eval"):
        ct=np.load(CACHE/f"{split}_world_ct.npy",mmap_mode="r")
        coords=np.load(CACHE/f"{split}_world_points.npy",mmap_mode="r")
        lab=np.load(OUT/f"{split}_label.npy")[:,32:96,32:96]
        lab=np.where(np.isfinite(coords).all(-1),lab,0)
        idx=training_pixels(lab,m[split],512) if split=="train" else np.where(lab!=0)
        data[split]=(ct,coords,lab,idx)
    low=np.array([r["low"] for r in m["train"]])[data["train"][3][0]]
    targets=np.array([r["object"] for r in m["eval"]])
    for seed in args.seeds:
        for arm in args.arms:
            dest=out/f"{arm}_{seed}.json"
            if dest.exists():
                continue
            ck=folder/f"{arm}_{seed}_ssl.pt"
            if arm!="scratch" and not ck.exists():
                continue
            net=new_encoder(seed)
            if arm!="scratch":
                net.load_state_dict(torch.load(ck,weights_only=True)["enc"])
            X={s:extract(net,*data[s][:2])[data[s][3]] for s in ("train","eval")}
            y=data["train"][2][data["train"][3]]==2
            rows=[]
            for budget in (10,100):
                select=low if budget==10 else np.ones(len(y),bool)
                w,b=fit(X["train"][select],y[select],torch.device("cuda"))
                with torch.no_grad():
                    pred=(torch.from_numpy(X["eval"])@w+b).sigmoid().numpy()
                maps=np.full(data["eval"][2].shape,np.nan,dtype=np.float32)
                maps[data["eval"][3]]=pred
                atomic(out/f"{arm}_{seed}_{budget}_scores.npy",lambda f:np.save(f,maps))
                scores={o:score(maps,data["eval"][2],(targets==o)[:,None,None]) for o in np.unique(targets)}
                rows.append(dict(arm=arm,seed=seed,budget=budget,metrics=scores))
            write_json(dest,rows)
            print(arm,seed,[[round(s["ap"],3) for s in r["metrics"].values()] for r in rows],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrain",type=int,default=5000)
    p.add_argument("--transfer",type=int,default=400)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--arms",nargs="+",default=["scratch","cube","displaced","multihole","same_scan_shuffle","deposit","deposit_shift"])
    main(p.parse_args())
