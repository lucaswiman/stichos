"""Can frozen contextual features beat direct continuation on unseen same-scroll patches?"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_surface import Encoder, OUT, base_input, regions
from prepare_surface import ROOT, UNLABELED, mapped


def unseen(manifest):
    rng=np.random.default_rng(80191)
    trials=[]; coords=[]
    for obj,seg in UNLABELED.items():
        original={(p["y"]//128,p["x"]//128) for p in manifest["ssl"] if p["object"]==obj}
        excluded={(y+dy,x+dx) for y,x in original for dy in range(-1,2) for dx in range(-1,2)}
        path=ROOT/"data"/seg
        ct,valid=mapped(path,"ct96"),mapped(path,"valid96")
        candidates=[(y,x) for y in range(ct.shape[0]//128) for x in range(ct.shape[1]//128)
                    if (y,x) not in excluded]
        rng.shuffle(candidates)
        for y,x in candidates:
            ys,xs=y*128,x*128
            if np.mean(valid[ys:ys+128,xs:xs+128]>0)<.99:
                continue
            trials.append(np.array(ct[ys:ys+128,xs:xs+128]))
            coords.append(dict(object=obj,segment=seg,y=ys,x=xs))
            if sum(r["object"]==obj for r in coords)==16:
                break
    return torch.from_numpy(np.stack(trials)).cuda().permute(0,3,1,2),coords


def prepare(x,vis):
    x=base_input(x)
    mean=(x*vis).sum((1,2,3),keepdim=True)/(vis.sum()*16)
    std=(((x-mean).square()*vis).sum((1,2,3),keepdim=True)/(vis.sum()*16)).sqrt().clamp_min(.15)
    x=(x-mean)/std
    return x*vis,F.avg_pool2d(x,4)


def main():
    folder=OUT/"surface_5000_400"
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    tr=torch.from_numpy(np.load(OUT/"ssl_ct.npy")).cuda().permute(0,3,1,2)
    m=json.loads((OUT/"manifest.json").read_text())
    te,positions=unseen(m)
    results={"positions":positions,"models":{}}
    for arm in ("coarse","centre","outpaint"):
        vis,sc=regions(arm)
        keep=F.avg_pool2d(sc.float(),4)[0,0]>=.5
        seen=(F.avg_pool2d(vis.float(),4)[0,0]==1).cpu().numpy()
        nearest=distance_transform_edt(~seen,return_distances=False,return_indices=True)
        torch.manual_seed(91)
        enc=Encoder().cuda().eval().requires_grad_(False)
        enc.load_state_dict(torch.load(folder/f"ssl_{arm}_0.pt",weights_only=True)["enc"])
        head=nn.Conv2d(24,16,1).cuda()
        opt=torch.optim.AdamW(head.parameters(),lr=.003)
        g=torch.Generator(device="cuda").manual_seed(997)
        for _ in range(600):
            ids=torch.randint(len(tr),(16,),generator=g,device="cuda")
            obs,tgt=prepare(tr[ids],vis)
            pred=head(enc(obs))
            loss=F.smooth_l1_loss(pred[:,:,keep],tgt[:,:,keep])
            opt.zero_grad(set_to_none=True)
            loss.backward();opt.step()
        with torch.no_grad():
            obs,tgt=prepare(te,vis)
            pred=torch.cat([head(enc(b)) for b in obs.split(16)])
            pobs=F.avg_pool2d(obs,4)
            profile=(pobs[:,:,seen].mean(2,keepdim=True)).expand(-1,-1,keep.sum())
            nearest_pred=pobs[:,:,nearest[0],nearest[1]][:,:,keep]
            preds={"frozen+profile_head":pred[:,:,keep],
                   "visible_mean_profile":profile,"nearest_visible":nearest_pred}
            truth=tgt[:,:,keep]
            report={}
            for name,out in preds.items():
                per=(out-truth).abs().mean((1,2)).cpu().numpy()
                report[name]={obj:float(np.mean([per[i] for i,r in enumerate(positions)
                                         if r["object"]==obj])) for obj in sorted({r["object"] for r in positions})}
            results["models"][arm]=report
    (folder/"context_check.json").write_text(json.dumps(results,indent=2))
    print({k:{q:round(np.mean(list(v.values())),4) for q,v in val.items()}
           for k,val in results["models"].items()})

if __name__=="__main__":
    main()
