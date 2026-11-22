"""Score existing supervised 814/9B readers on the foundation pilot's exact target cores."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/foundation"
sys.path.insert(0,str(ROOT/"code/llm_labels"))
import teacher_model


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    m=json.loads((OUT/"manifest.json").read_text())["eval"]
    data=torch.from_numpy(np.load(OUT/"eval_ct.npy")).cuda().permute(0,3,1,2)
    labels=np.load(OUT/"eval_label.npy")[:,32:96,32:96]
    rows=[]
    for seed,suffix in enumerate(("", "_s1", "_s2")):
        f=ROOT/f"outputs/scoring_eval/L3/ckpt/main_no0841{suffix}/step01200.pt"
        ck=torch.load(f,map_location="cpu",weights_only=True)
        model=teacher_model.HybridInk()
        model.load_state_dict(ck["model"]); model.cuda().eval()
        for reverse in (False,True):
            maps=[]
            for x in data.split(12):
                if reverse:
                    x=x.flip(1)
                x=teacher_model.robust_mad(x[:,None,ck["planes"]].float())
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    maps.append(model(x)[:,0,32:96,32:96].float().cpu().numpy())
            preds=np.concatenate(maps)
            for obj in sorted({r["object"] for r in m}):
                ids=[i for i,r in enumerate(m) if r["object"]==obj]
                mask=labels[ids]>0
                y=labels[ids][mask]==2
                pred=preds[ids][mask]
                rows.append(dict(seed=seed,reverse=reverse,object=obj,ap=float(average_precision_score(y,pred)),
                                 auc=float(roc_auc_score(y,pred))))
    (OUT/"donor_reference.json").write_text(json.dumps(rows,indent=2))
    print(rows)


if __name__=="__main__":
    main()
