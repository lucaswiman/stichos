"""T2 stage 2: score official(2.4um scan) vs p1(1.129um scan) maps with D2 (blur 0 / 5.12), B2 (1cm), B1 (2cm ctx); paired stats; truth = label AP."""
import sys, pickle, numpy as np, cv2, torch, torch.nn as nn, torchvision
from multiprocessing import Pool
from scipy.stats import binomtest, spearmanr
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from e3_score import frame_job
R="/home/lucaswiman/personal/scrollprize"; O2=f"{R}/outputs/scoring_eval/T2"; BL=5.12
D=pickle.load(open(f"{O2}/frames.pkl","rb"))
dev=torch.device("cuda"); ms=[]
for f in range(5):
    m=torchvision.models.resnet18(weights=None); m.conv1=nn.Conv2d(1,64,7,2,3,bias=False); m.fc=nn.Linear(512,1)
    m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt")); ms.append(m.to(dev).eval())
@torch.no_grad()
def logit(S):
    x=torch.from_numpy(cv2.resize(S,(192,192),interpolation=cv2.INTER_LINEAR))[None,None].to(dev); l=0
    for m in ms:
        for k in range(4):
            for fl in (False,True):
                v=torch.rot90(x,k,(2,3)); v=v.flip(3) if fl else v; l+=m(v)[0,0].item()
    return l/40
def d2(f,blur):
    f=np.ascontiguousarray(f.astype(np.float32)/255)
    if blur>0: f=cv2.GaussianBlur(f,(0,0),blur)
    return logit(E.rank_maps_eq(f,np.ones(f.shape,bool))[1])
out={}
rows=[]
for kind in ("n","c"):
    d=D[kind]; meta=d["meta"]; ok=[i for i in range(len(meta)) if meta[i,4]>0.5 and (d["p1"][i]==0).mean()<0.01 and (d["off"][i]==0).mean()<0.01]
    print(kind,"usable frames",len(ok),"of",len(meta),flush=True)
    r={"idx":ok,"meta":meta[ok]}
    for name in ("off","p1"):
        r[name]={}
        for b in (0.0,BL):
            jobs=[(np.ascontiguousarray(d[name][i].astype(np.float32)/255),np.ones(d[name][i].shape,bool),kind,b) for i in ok]
            with Pool(8) as pl: sg=pl.map(frame_job,jobs,chunksize=2)
            r[name][b]=dict(sig=sg, d2=np.array([d2(d[name][i],b) for i in ok]) if kind=="n" else None)
            print(kind,name,b,"done",flush=True)
    out[kind]=r
pickle.dump(out,open(f"{O2}/t2_scores.pkl","wb"))
L=[]
def stat(a,b,label):
    dd=a-b; w,l=int((dd>0).sum()),int((dd<0).sum()); p=binomtest(w,w+l,.5).pvalue if w+l else 1
    L.append(f"| {label} | {a.mean():.4f} | {b.mean():.4f} | {dd.mean()/np.sqrt((a.var()+b.var())/2+1e-12):+.2f} | {w}/{len(dd)} ({w/len(dd):.0%}) | {p:.2g} |")
L+=["| measure (official=2.4um scan, p1=1.129um scan) | mean official | mean p1 | diff (pooled SD) | official wins | sign p |","|---|---|---|---|---|---|"]
n=out["n"]; c=out["c"]
for b in (0.0,BL):
    stat(n["off"][b]["d2"],n["p1"][b]["d2"],f"D2 blur {b}")
    stat(np.array([s["B2"] for s in n["off"][b]["sig"]]),np.array([s["B2"] for s in n["p1"][b]["sig"]]),f"B2 blur {b}")
    stat(np.array([s["B1"] for s in c["off"][b]["sig"]]),np.array([s["B1"] for s in c["p1"][b]["sig"]]),f"B1 ctx blur {b}")
    for k in ("ink","ncomp"):
        stat(np.array([s[k] for s in n["off"][b]["sig"]],float),np.array([s[k] for s in n["p1"][b]["sig"]],float),f"covariate {k} (n) blur {b} (not a score)")
# truth: label AP
lab=[(j,D["n"]["lab"][i]) for j,i in enumerate(n["idx"])]; lab=[(j,l) for j,l in lab if "ap_off" in l]
L.append(""); L.append(f"Label truth axis: {len(lab)} native frames with >=1500 label-positive and >=1500 supervised-negative px (9.6um grid, overlap 50%).")
if lab:
    jj=[j for j,_ in lab]; apo=np.array([l["ap_off"] for _,l in lab]); app=np.array([l["ap_p1"] for _,l in lab]); auo=np.array([l["au_off"] for _,l in lab]); aup=np.array([l["au_p1"] for _,l in lab])
    L.append(f"Mean AP official {apo.mean():.3f} vs p1 {app.mean():.3f} (official higher in {(apo>app).sum()}/{len(apo)}); mean AUROC {auo.mean():.3f} vs {aup.mean():.3f}")
    tr=np.sign(apo-app)
    for b in (0.0,BL):
        for nm,a,bb in (("D2",n["off"][b]["d2"][jj],n["p1"][b]["d2"][jj]),("B2",np.array([n['off'][b]['sig'][j]['B2'] for j in jj]),np.array([n['p1'][b]['sig'][j]['B2'] for j in jj]))):
            sg=np.sign(a-bb); agree=(sg==tr).mean(); L.append(f"- {nm} blur {b}: agrees with label-AP winner in {agree:.0%} of {len(jj)} frames; Spearman(score diff, AP diff) {spearmanr(a-bb,apo-app)[0]:+.2f}")
open(f"{O2}/results_t2.md","w").write("\n".join(L)); print("\n".join(L))
