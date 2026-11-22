"""Check the writing-face output and the retained gap head after joint supervision."""
import sys
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
from raw_sheet_model import DATA,OUT,normalize
from raw_sheet_recto import load_recto


@torch.inference_mode()
def main(adapt=False):
    torch.set_num_threads(2)
    models=[load_recto(s,adapt) for s in (38,81)]
    split=json.loads((OUT/"recto_split.json").read_text())
    def measure(names,recto):
        units=[]
        for name in names:
            d=np.load(DATA/("recto" if recto else "cubes")/(name+".npz"))
            xs=d["ct"];ys=d["recto" if recto else "labels"]
            s=[];v=[];yscore=[]
            for j in range(0,len(xs),8):
                raw=torch.from_numpy(xs[j:j+8]).cuda().float()[:,None];x=normalize(raw)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    pred=[]
                    for m in models:
                        logits,face,_=m(x);sg=logits.float().softmax(1)
                        pred.append((1-sg[:,0])*face[:,0].float().sigmoid() if recto else sg[:,0])
                core=np.s_[:,4:-4:3,4:-4:3,4:-4:3]
                ref=ys[j:j+8][core];ct=xs[j:j+8][core]
                ok=ct>0 if recto else (ct>0)&(ref>0)
                s.extend(torch.stack(pred).mean(0).cpu().numpy()[core][ok].tolist())
                yscore.extend((ref[ok] if recto else ref[ok]==1).tolist())
                v.extend((x[:,0].cpu().numpy()[core][ok]).tolist())
            y=np.array(yscore,dtype=bool)
            if not (y.any() and (~y).any()):continue
            units.append(dict(name=name,prob=np.array(s),gray=np.array(v),y=y))
        return units
    out={}
    for k in ("recto","gap"):
        is_face=k=="recto"
        if not is_face:split=json.loads((OUT/"usable.json").read_text())
        val=measure(split["validation"],is_face);test=measure(split["test"],is_face)
        # Fix the cutoff for 5% false positives using equal mass per validation cube.
        t=float(np.quantile(np.concatenate([np.quantile(u["prob"][~u["y"]],np.linspace(0,1,1001)) for u in val]),.95))
        rows=[]
        for u in test:
            y=u["y"];s=u["prob"]
            rows.append(dict(name=u["name"],auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),
                             prevalence=float(y.mean()),recall=float((s[y]>=t).mean()),fpr=float((s[~y]>=t).mean())))
        idx=np.random.default_rng(716).integers(len(rows),size=(4000,len(rows)))
        def stat(key):
            a=np.array([r[key] for r in rows]);return [float(a.mean()),*np.quantile(a[idx].mean(1),[.025,.975]).tolist()]
        out[k]=dict(cubes=rows,threshold=t,means={key:stat(key) for key in ("auc","ap","prevalence","recall","fpr")})
    (OUT/("adapt_faces.json" if adapt else "faces.json")).write_text(json.dumps(out,indent=2))
    print({k:v["means"] for k,v in out.items()},flush=True)


if __name__=="__main__":main("--target-geometry" in sys.argv)
