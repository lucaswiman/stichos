"""T1: agreement of baseline/noise20/noise40/zshift12/official with (a) ink labels (+supervision mask), (b) ink3d map (3rd model, 9.6um).
The 1.129um-scan map has NO data in this crop (rows < ~19760 of the 2.4um grid), see REPORT."""
import sys, json, numpy as np, cv2, zarr, tifffile, glob
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e3_score import boxes, SC
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"; E=f"{R}/outputs/scoring_eval/E3"
Y0,X0,N=3584,14336,12288
M={"official":None,"baseline":f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png","noise20":f"{E}/pred_noise20.png","noise40":f"{E}/pred_noise40.png","zshift12":f"{E}/pred_zshift12.png"}
zo=zarr.open(tifffile.imread(glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0],aszarr=True),mode='r'); zo=zo if hasattr(zo,'shape') else zo['0']
maps={k:(np.asarray(zo[Y0:Y0+N,X0:X0+N]) if v is None else cv2.imread(v,0)) for k,v in M.items()}
lab=zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr",mode='r')['0'][Y0:Y0+N,X0:X0+N]>127
sup=zarr.open_group(f"{R}/data/T1_labels/supervision.zarr",mode='r')['0'][Y0:Y0+N,X0:X0+N]>127
print("sup frac %.4f lab frac of sup %.3f (lab outside sup: %d px)"%(sup.mean(),lab[sup].mean(),(lab&~sup).sum()))
out={"labels":{}, "ink3d":{}}
# registration check labels<->official: AP of official vs labels under integer shifts
best=[]
for dy in range(-16,17,4):
    for dx in range(-16,17,4):
        l2=np.roll(lab,(dy,dx),(0,1)); s2=np.roll(sup,(dy,dx),(0,1))
        best.append((average_precision_score(l2[s2],maps["official"][s2]),dy,dx))
best.sort(reverse=True); print("label shift scan (AP,dy,dx) top3:",best[:3], "zero-shift:",[b for b in best if b[1]==0 and b[2]==0])
out["label_shift_scan_top3"]=best[:3]
# pooled
for k,m in maps.items():
    out["labels"][k]=dict(AP=float(average_precision_score(lab[sup],m[sup])),AUROC=float(roc_auc_score(lab[sup],m[sup])))
    print("labels pooled",k,out["labels"][k])
# per-native-frame
cb,nb=boxes(); rows=[]
for fi,(y,x,s) in enumerate(nb):
    y0,x0,S=[int(round(v/SC)) for v in (y,x,s)]
    sl=(slice(y0,y0+S),slice(x0,x0+S)); l=lab[sl]; sp=sup[sl]
    if sp.sum()<20000 or (l&sp).sum()<2000 or (sp&~l).sum()<2000: continue
    r={"frame":fi,"npos":int((l&sp).sum()),"nneg":int((sp&~l).sum())}
    for k,m in maps.items(): r[k]=(float(average_precision_score(l[sp],m[sl][sp])),float(roc_auc_score(l[sp],m[sl][sp])))
    rows.append(r)
print("frames with labels",len(rows)); out["labels_frames"]=rows
for k in maps:
    if rows: print("per-frame",k,"mean AP %.3f AUROC %.3f"%(np.mean([r[k][0] for r in rows]),np.mean([r[k][1] for r in rows])))
# ink3d: 9.6um grid, validity = local nonzero density
i3=np.load(f"{O}/ink3d_L0.npy")[Y0//4:Y0//4+N//4,X0//4:X0//4+N//4].astype(np.float32)
dens=cv2.blur((i3>0).astype(np.float32),(33,33)); valid=dens>0.3
print("ink3d valid frac",valid.mean())
m4={k:cv2.resize(m,(N//4,N//4),interpolation=cv2.INTER_AREA).astype(np.float32) for k,m in maps.items()}
# global shift of ink3d vs official on valid area
best=[]
for dy in range(-6,7,2):
    for dx in range(-6,7,2):
        a=np.roll(i3,(dy,dx),(0,1)); best.append((float(np.corrcoef(a[valid],m4["official"][valid])[0,1]),dy,dx))
best.sort(reverse=True); print("ink3d shift scan top3",best[:3],"zero",[b for b in best if b[1]==0 and b[2]==0]); out["ink3d_shift_top3"]=best[:3]
for k in m4: out["ink3d"][k]=float(np.corrcoef(i3[valid],m4[k][valid])[0,1]); print("ink3d pearson (valid)",k,round(out["ink3d"][k],4))
# per-frame (8x8 native, 9.6um)
fr=[]
for fi,(y,x,s) in enumerate(nb):
    y0,x0,S=[int(round(v/SC/4)) for v in (y,x,s)]; sl=(slice(y0,y0+S),slice(x0,x0+S)); v=valid[sl]
    if v.mean()<0.6: continue
    fr.append({"frame":fi,**{k:float(np.corrcoef(i3[sl][v],m4[k][sl][v])[0,1]) for k in m4}})
out["ink3d_frames"]=fr; print("ink3d frames",len(fr))
for k in m4:
    print("ink3d per-frame mean r",k,round(np.mean([r[k] for r in fr]),4))
for k in ("noise20","noise40","zshift12"):
    d=np.array([r["baseline"]-r[k] for r in fr]); print("ink3d: baseline-%s r wins %d/%d mean diff %+.4f"%(k,(d>0).sum(),len(d),d.mean()))
for k in ("noise20","noise40","zshift12"):
    if rows:
        d=np.array([r["baseline"][0]-r[k][0] for r in rows]); print("labels AP: baseline-%s wins %d/%d mean %+.4f"%(k,(d>0).sum(),len(d),d.mean()))
json.dump(out,open(f"{O}/t1_truth.json","w"),indent=1,default=float)
