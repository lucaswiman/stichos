"""Measure within-donor transfer on segment IDs absent from the sampled training set."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_surface import DONOR, OUT, mapped
from train_surface import ARMS, Encoder, base_input, norm_observed


def main():
    torch.set_num_threads(2)
    rng=np.random.default_rng(38715)
    manifest=json.loads((OUT/"manifest.json").read_text())
    used={r["segment"] for r in manifest["train"]}
    inventory=json.loads((DONOR/"data.json").read_text())["segments"]
    rows=[];ct=[];labels=[]
    for obj,prefix in (("PHerc0814","full-814-native-acw"),("PHerc0009B","full-9b-")):
        segs=sorted(r["id"] for r in inventory if r["scroll"]==obj and
                    r["id"].startswith(prefix) and r["tiles"]>=15 and r["id"] not in used)
        rng.shuffle(segs)
        for seg in segs[:4]:
            path=DONOR/"prepared"/seg
            tiles,scan,lab=[mapped(path,n) for n in ("tiles","ct-tiles","labels")]
            choices=[]
            for k,(y,x) in enumerate(tiles):
                for dy in (0,128,256,384):
                    for dx in (0,128,256,384):
                        sub=lab[y+dy+32:y+dy+96,x+dx+32:x+dx+96]
                        if sub.shape==(64,64) and np.count_nonzero(sub)>=64:
                            choices.append((k,dy,dx))
            for i in rng.permutation(len(choices))[:24]:
                k,dy,dx=choices[i]; y,x=tiles[k]
                ct.append(np.array(scan[k,dy:dy+128,dx:dx+128]))
                labels.append(np.array(lab[y+dy+32:y+dy+96,x+dx+32:x+dx+96]))
                rows.append(dict(object=obj,segment=seg,y=int(y+dy),x=int(x+dx)))
    y=np.stack(labels)
    data=torch.from_numpy(np.stack(ct)).cuda().permute(0,3,1,2)
    folder=OUT/"surface_5000_400"
    results={}
    with torch.no_grad():
        for arm in ARMS:
            for file in sorted(folder.glob(f"{arm}_*_full_tune.pt")):
                blob=torch.load(file,weights_only=True)
                enc,head=Encoder().cuda(),nn.Conv2d(24,1,1).cuda()
                enc.load_state_dict(blob["encoder"]);head.load_state_dict(blob["head"])
                pred=[]
                for batch in data.split(32):
                    f=enc(norm_observed(base_input(batch)))
                    v=F.interpolate(head(f),size=(128,128),mode="bilinear",align_corners=False)
                    pred.append(v[:,0,32:96,32:96].cpu().numpy())
                scores=np.concatenate(pred)
                result={}
                for obj in ("PHerc0009B","PHerc0814"):
                    ids=[i for i,r in enumerate(rows) if r["object"]==obj]
                    truth=y[ids];mask=truth!=0
                    truth=truth[mask]==2
                    result[obj]=dict(ap=average_precision_score(truth,scores[ids][mask]),
                                     auc=roc_auc_score(truth,scores[ids][mask]),
                                     prevalence=truth.mean(),n=int(truth.size))
                results[file.stem]=result
    (folder/"donor_check.json").write_text(json.dumps({"rows":rows,"results":results},indent=2))

if __name__=="__main__":
    main()
