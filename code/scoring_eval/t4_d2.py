"""T4 D2 sanity on existing labels. Set 1: 104 Scroll-1 rating tiles (2 cm side, 4 cm^2); D2 (trained on 1 cm LimeGS frames) is applied to a 3x3 grid of
overlapping 1 cm sub-windows (stride 0.5 cm; windows with valid>=0.8), tile score = mean / max of window logits (also the whole 2 cm tile resized to the 192 px input = scale-mismatched, reported).
Set 2: 150 LimeGS tiles: out-of-fold D2 logit (oof_a.npz, GroupKFold by panel) of the underlying window."""
import sys, json, csv, glob, numpy as np, cv2, torch, torch.nn as nn, torchvision
from scipy.stats import spearmanr
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/handwriting_score"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scoring_eval"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/labeler")
import e1_core as E
from hs_core import NULLS, side_px, load_working
from frames import cut_frames
from score_raters import auroc, read_ratings
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T4"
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
def d2(P,M,blur_frac):
    P=np.ascontiguousarray(P.astype(np.float32))
    if blur_frac>0: P=cv2.GaussianBlur(P,(0,0),blur_frac*P.shape[0])
    return logit(E.rank_maps_eq(P,M)[1])
aw,vw,s=load_working(); FR={f["id"]:f for f in cut_frames(aw,vw,s)}
key=json.load(open(f"{R}/outputs/handwriting_score/rating_sheet_answer_key.json"))
H=read_ratings(f"{R}/outputs/labeler/ratings.csv"); F_=read_ratings(f"{R}/outputs/fable_labels/ratings_104.csv","rating")
n1=side_px(1.0); res={}
for BF in (0.0,0.08):
    rows=[]
    for t in key:
        f=FR[t["fid"]]; y,x,sd=f["y"],f["x"],f["side"]; M=vw[y:y+sd,x:x+sd]; Pf=aw[y:y+sd,x:x+sd]*M
        if t["kind"]=="null": Pf=NULLS[t["null"]](Pf,M,np.random.default_rng(t["seed"]))
        L=[]
        for yy in np.linspace(0,sd-n1,3).astype(int):
            for xx in np.linspace(0,sd-n1,3).astype(int):
                Mw=M[yy:yy+n1,xx:xx+n1]
                if Mw.mean()>=0.8: L.append(d2(Pf[yy:yy+n1,xx:xx+n1],Mw,BF))
        whole=d2(Pf,M,BF)
        rows.append(dict(tile=t["tile"],kind=t["kind"],mean=float(np.mean(L)) if L else np.nan,max=float(np.max(L)) if L else np.nan,whole=whole,nw=len(L)))
    res[BF]=rows
    kind=np.array([r["kind"] for r in rows]); tl=[r["tile"] for r in rows]
    print(f"\n== Set 1, blur frac {BF} (n windows/tile median {np.median([r['nw'] for r in rows])}); tiles {len(rows)}: real {sum(kind=='real')} null {sum(kind=='null')} dup {sum(kind=='dup')}")
    for sc in ("mean","max","whole"):
        v=np.array([r[sc] for r in rows]); ok=np.isfinite(v)
        pos=v[ok&(kind!="null")]; neg=v[ok&(kind=="null")]; a=auroc(pos,neg)
        # real vs null, only real+dup
        real_t=[r for r in rows if r["kind"]=="real" and np.isfinite(r[sc])]
        out=f"  {sc:5s} AUROC (real+dup > null) {a:.3f} ({len(pos)} vs {len(neg)})"
        for nm,Rt in (("human",H),("fable",F_)):
            c=[r for r in real_t if r["tile"] in Rt]; out+=f" | rho {nm} (real, n={len(c)}) {spearmanr([r[sc] for r in c],[Rt[r['tile']] for r in c])[0]:+.2f}"
            call=[r for r in rows if r["kind"]!="null" and r["tile"] in Rt and np.isfinite(r[sc])]; out+=f" (real+dup n={len(call)}: {spearmanr([r[sc] for r in call],[Rt[r['tile']] for r in call])[0]:+.2f})"
        print(out)
    # human rating of the null tiles vs real tiles reference
    for nm,Rt in (("human",H),("fable",F_)):
        ra=[Rt[r["tile"]] for r in rows if r["kind"]=="null" and r["tile"] in Rt]; rr=[Rt[r["tile"]] for r in rows if r["kind"]!="null" and r["tile"] in Rt]
        print(f"  reference: {nm} AUROC real>null {auroc(rr,ra):.3f}")
json.dump({str(k):v for k,v in res.items()},open(f"{O}/set1_d2.json","w"),indent=1,default=float)
# Set 2
rows=json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); idx={r["id"]:i for i,r in enumerate(rows)}
oof=np.load(f"{R}/outputs/scoring_eval/E2/oof_a.npz")["oof"]
key2={int(k["tile"]):k for k in json.load(open(f"{R}/outputs/hs_v2/limegs_key/key.json"))}
def haiku():
    out={}
    for fn in sorted(glob.glob(f"{R}/outputs/haiku_labels/parts/limegs_*.csv")):
        for r in csv.DictReader(open(fn)):
            try: t,v=int(r["tile"]),int(r["rating"])
            except Exception: continue
            if v>=0: out[t]=v
    return out
R2={"human":read_ratings(f"{R}/outputs/labeler_limegs/ratings.csv"),"fable":read_ratings(f"{R}/outputs/fable_labels/ratings_limegs.csv","rating"),"haiku":haiku()}
T=sorted(key2); d=np.array([oof[idx[key2[t]["id"]]] for t in T]); y=np.array([key2[t]["label"]=="positive" for t in T])
print(f"\n== Set 2: {len(T)} LimeGS rater tiles, out-of-fold D2 (blur 0). AUROC vs LimeGS label {auroc(d[y],d[~y]):.3f}")
for nm,Rt in R2.items():
    c=[i for i,t in enumerate(T) if t in Rt]; r=np.array([Rt[T[i]] for i in c]); print(f"  {nm}: n={len(c)} rho(D2,rating) {spearmanr(d[c],r)[0]:+.3f}; rater AUROC vs label {auroc(r[y[c]],r[~y[c]]):.3f}")
    # partial: rho within label class
    for lbl,nmc in ((True,'pos'),(False,'neg')):
        cc=[i for i in c if y[i]==lbl]; 
        if len(cc)>5: print(f"     within {nmc} (n={len(cc)}): rho {spearmanr(d[cc],[Rt[T[i]] for i in cc])[0]:+.3f}")
json.dump(dict(tiles=T,d2=d.tolist()),open(f"{O}/set2_d2.json","w"))
