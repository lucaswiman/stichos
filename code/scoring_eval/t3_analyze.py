"""T3 analysis: ink/legibility of null-input maps relative to real. Each 4096 map = one 1 cm frame (9.8 mm). Work scale: area-downsample to 190 px (as E3).
Metrics: mean prob, ink fraction (>0.5), component count (top-28% rank map), D2 (blur 0 / 5.12), B2. B1 needs 2 cm frames -> computed on the 2x2 mosaic of the 4 locations
(only if all 4 exist; 8192 px -> 381 work px)."""
import sys, glob, os, numpy as np, cv2, torch, torch.nn as nn, torchvision
from scipy import ndimage as ndi
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from e3_score import full_sig
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T3"; BL=5.12; kinds=("real","block64","depthperm","colshift")
dev=torch.device("cuda"); ms=[]
for f in range(5):
    m=torchvision.models.resnet18(weights=None); m.conv1=nn.Conv2d(1,64,7,2,3,bias=False); m.fc=nn.Linear(512,1)
    m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt")); ms.append(m.to(dev).eval())
@torch.no_grad()
def logit(S):
    x=torch.from_numpy(cv2.resize(S,(192,192),interpolation=cv2.INTER_LINEAR))[None,None].to(dev); l=0
    for m in ms:
        for k in range(4):
            for fl in (False,True): v=torch.rot90(x,k,(2,3)); v=v.flip(3) if fl else v; l+=m(v)[0,0].item()
    return l/40
def work(a,n): return cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32)/255
locs=[i for i in range(4) if all(os.path.exists(f"{O}/maps/loc{i}_{k}.png") for k in kinds)]
print("locations complete:",locs)
rows={k:[] for k in kinds}
for k in kinds:
    for i in locs:
        a=cv2.imread(f"{O}/maps/loc{i}_{k}.png",0); P=work(a,190); r={"mean":float(a.mean()/255),"ink_full":float((a>127).mean())}
        for b in (0.0,BL):
            s=full_sig(P,np.ones(P.shape,bool),False,b); Pb=cv2.GaussianBlur(P,(0,0),b) if b>0 else P
            r[f"B2_{b}"]=s["B2"]; r[f"ncomp_{b}"]=s["ncomp"]; r[f"d2_{b}"]=logit(E.rank_maps_eq(Pb,np.ones(P.shape,bool))[1])
        r["pear_real"]=float(np.corrcoef(a.ravel(),cv2.imread(f"{O}/maps/loc{i}_real.png",0).ravel())[0,1]); rows[k].append(r)
out=["| condition | mean prob | ink>0.5 | ncomp (blur0) | D2 blur0 | D2 blur5.12 | B2 blur0 | Pearson vs real map |","|---|---|---|---|---|---|---|---|"]
for k in kinds:
    g=lambda n:np.mean([r[n] for r in rows[k]]); out.append(f"| {k} | {g('mean'):.3f} | {g('ink_full'):.3f} | {g('ncomp_0.0'):.1f} | {g('d2_0.0'):+.2f} | {g('d2_5.12'):+.2f} | {g('B2_0.0'):.3f} | {g('pear_real'):+.2f} |")
out.append(""); out.append("per-location ink>0.5 and D2 blur0: "+"; ".join(f"{k}: "+", ".join(f"{r['ink_full']:.3f}/{r['d2_0.0']:+.1f}" for r in rows[k]) for k in kinds))
# B1 on 2x2 mosaic
if len(locs)==4:
    out.append("B1 on 2cm mosaic (blur0): "+", ".join(f"{k} "+f"{full_sig(work(np.vstack([np.hstack([cv2.imread(f'{O}/maps/loc{i}_{k}.png',0) for i in (0,1)]),np.hstack([cv2.imread(f'{O}/maps/loc{i}_{k}.png',0) for i in (2,3)])]),381),np.ones((381,381),bool),True,0.0)['B1']:.3f}" for k in kinds))
# contact sheet: loc index 0 plus loc 3 : rows=locs, cols=kinds
tiles=[]
for i in locs[:2]:
    tiles.append(np.hstack([cv2.resize(cv2.imread(f"{O}/maps/loc{i}_{k}.png",0),(512,512),interpolation=cv2.INTER_AREA) for k in kinds]))
cv2.imwrite(f"{O}/contact_sheet.png",np.vstack(tiles)); open(f"{O}/results_t3.md","w").write("\n".join(out)); print("\n".join(out))
