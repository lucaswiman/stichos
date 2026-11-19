"""Collect the 35,073-parameter deltas of every adaptation run with a saved step100.pt and its dense agreement change."""
import torch, json, glob, os, numpy as np, sys
R="/home/lucaswiman/personal/scrollprize"; S=f"{R}/outputs/scorer_loss"
b=torch.load(f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt",map_location="cpu",weights_only=True)["model"]
ref=torch.load(f"{S}/A2/i5_s0/step100.pt",map_location="cpu"); keys=list(ref.keys())
base=torch.cat([b[k].float().flatten() for k in keys]).numpy()
sizes=[ref[k].numel() for k in keys]
rows=[]; D=[]
for A in sorted(glob.glob(f"{S}/A2*")):
    reg=os.path.basename(A)
    if "high8" in reg: continue
    nb=f"{A}/none/dense.json"
    if not os.path.exists(nb): continue
    b0=json.load(open(nb))["0"]["s10"]; base_ag=(b0["left"]+b0["right"])/2
    for d in sorted(glob.glob(f"{A}/*/")):
        run=os.path.basename(d.rstrip("/"))
        for st in (10,25,50,100):
            f=f"{d}/step{st:03d}.pt"; dj=f"{d}/dense.json"
            if not (os.path.exists(f) and os.path.exists(dj)): continue
            dd=json.load(open(dj))
            if str(st) not in dd: continue
            try: sd=torch.load(f,map_location="cpu")
            except Exception as e: continue
            if list(sd.keys())!=keys: continue
            v=torch.cat([sd[k].float().flatten() for k in keys]).numpy()-base
            wj=f"{d}/weave.json"; w=json.load(open(wj)).get(str(st)) if os.path.exists(wj) else None
            x=dd[str(st)]["s10"]; rows.append(dict(reg=reg,run=run,step=st,dag=(x["left"]+x["right"])/2-base_ag,dl=x["left"]-b0["left"],dr=x["right"]-b0["right"],weave=w)); D.append(v.astype(np.float32))
D=np.stack(D); out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
np.save(f"{out}/deltas.npy",D); json.dump(dict(rows=rows,keys=keys,sizes=sizes),open(f"{out}/deltas.json","w"))
print(D.shape, len(rows)); import collections; print(collections.Counter((r["reg"]) for r in rows if r["step"]==100))
