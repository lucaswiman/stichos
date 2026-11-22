"""Audit depth-order sensitivity for every full-data fine-tuned checkpoint."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_surface import ARMS, OUT, Encoder, base_input, norm_observed


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    folder=OUT/"surface_5000_400"
    manifest=json.loads((OUT/"manifest.json").read_text())
    x=torch.from_numpy(np.load(OUT/"eval_ct.npy")).cuda().permute(0,3,1,2)
    y=np.load(OUT/"eval_label.npy")[:,32:96,32:96]
    result={}
    for arm in ARMS:
        for file in sorted(folder.glob(f"{arm}_*_full_tune.pt")):
            ckpt=torch.load(file,weights_only=True)
            enc,head=Encoder().cuda(),nn.Conv2d(24,1,1).cuda()
            enc.load_state_dict(ckpt["encoder"])
            head.load_state_dict(ckpt["head"])
            pred=[]
            for batch in x.split(32):
                f=enc(norm_observed(base_input(batch.flip(1))))
                scores=F.interpolate(head(f),size=(128,128),mode="bilinear",align_corners=False)
                pred.append(scores[:,0,32:96,32:96].cpu().numpy())
            scores=np.concatenate(pred)
            result[file.stem]={}
            for obj in ("PHerc0841","PHerc1447"):
                ids=[i for i,r in enumerate(manifest["eval"]) if r["object"]==obj]
                mask=y[ids]!=0
                result[file.stem][obj]=float(average_precision_score(y[ids][mask]==2,scores[ids][mask]))
    (folder/"wrong_order.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
