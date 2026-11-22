"""Does a compact representation recover held-out Paris 4 teacher deposits in 3D?"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_cubes import DATA, OUT, new_encoder, write_json


def pool(x):
    return x.reshape(len(x),12,4,12,4,12,4).mean((2,4,6))


def matched_mask(x,y):
    # Fixed confirmatory diagnostic, drawn separately inside each held-out cube.
    rng=np.random.default_rng(129)
    mask=np.zeros(y.shape,bool)
    for a,b,m in zip(x,y,mask):
        bins=np.digitize(a,np.arange(8,248,8))
        for k in np.unique(bins):
            pos=np.flatnonzero((bins==k)&b); neg=np.flatnonzero((bins==k)&~b)
            take=min(len(pos),len(neg))
            if take:
                m.ravel()[rng.choice(pos,take,replace=False)]=True
                m.ravel()[rng.choice(neg,take,replace=False)]=True
    return mask


def main():
    torch.set_num_threads(2)
    cwd=OUT/"volume_5000_400"
    with np.load(DATA/"deposits.npz") as arc:
        x=arc["ct"]
        teacher=pool(arc["target"])/255
        ids=np.argsort(arc["origins"][:,0],kind="stable")
    cut=int(.8*len(x))
    tr,te=ids[:cut],ids[cut:]
    signal=teacher>.5
    density=pool(x)
    matched=matched_mask(density[te],signal[te])
    rows=[]
    def measure(name,seed,p):
        y=signal[te]
        rows.append(dict(method=name,seed=seed,ap=float(average_precision_score(y.ravel(),p.ravel())),
                         auc=float(roc_auc_score(y.ravel(),p.ravel())),
                         matched_auc=float(roc_auc_score(y[matched],p[matched]))))
    # Conditioning on neighbouring CT density gives a local-input reference independent of the teacher.
    fields=np.stack((density,pool(x.astype(np.float32)**2)-density**2,
                     np.stack([gaussian_filter(q,1) for q in density])),axis=-1)
    def classify(features):
        f=features[tr].reshape(-1,features.shape[-1])
        y=signal[tr].ravel()
        p=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=250))
        p.fit(f,y)
        return p.decision_function(features[te].reshape(-1,f.shape[1])).reshape(signal[te].shape)
    measure("local CT",None,classify(fields))
    for seed in range(3):
        for arm in ("scratch","cube","deposit","deposit_shift"):
            path=cwd/f"{arm}_{seed}_ssl.pt"
            if arm!="scratch" and not path.exists():
                raise RuntimeError(f"Waiting for {path.name}")
            enc=new_encoder(seed)
            if arm!="scratch":
                enc.load_state_dict(torch.load(path,weights_only=True)["enc"])
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                features=torch.cat([enc(b.cuda().float()[:,None]).float().cpu() for b in torch.from_numpy(x).split(16)])
            measure(arm,seed,classify(features.permute(0,2,3,4,1).numpy()))
    write_json(OUT/"deposit_check.json",dict(training_cubes=len(tr),heldout_cubes=len(te),
               positive_training_tokens=int(signal[tr].sum()),positive_heldout_tokens=int(signal[te].sum()),
               matched_tokens=int(matched.sum()),prevalence=float(signal[te].mean()),rows=rows))


if __name__=="__main__":
    main()
