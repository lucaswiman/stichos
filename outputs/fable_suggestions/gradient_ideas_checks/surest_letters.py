"""If only the handwriting model's MOST confident letters on the weak map are kept, scroll-wide, how many are real, and how good are its ink traces there?"""
import sys, json, numpy as np, cv2
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss"); import dense_lib as DL
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/letterseg"; LET=list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ")
T=[t for t in json.load(open(f"{R}/outputs/letters_truth/truth.json")) if t["ed_status"] in ("r","u")]
rows=[]
for reg in ["r1","r2","r3","r4","r6","r7"]:
    dets=json.load(open(f"{O}/letters_foldA_{reg}_weak.json")); Tr=[t for t in T if t["reg"]==reg]; C=DL.canon(reg); V=np.load(f"{O}/ink_foldA_{reg}_weak.npy").astype(np.float32); P0=np.load(f"{R}/outputs/scorer_loss/wtl/P0_{reg}.npy").astype(np.float32)
    for d in dets:
        hit=None
        for t in Tr:
            if t["x0"]<=d["x"]<=t["x1"] and t["y0"]<=d["y"]<=t["y1"]: hit=t; break
        y0,x0=max(d["y"]-208,0),max(d["x"]-208,0); box=(slice(y0,y0+416),slice(x0,x0+416)); v=V[box]; c=C[box]; ink=v>=0.6; bg=v<=0.1
        rows.append(dict(reg=reg,centre=d["centre"],share=d["share"],found=hit is not None,ident=(hit is not None and hit["ed"]==d["ch"]),ident_clf=(hit is not None and hit["ed"]==d.get("ch_classifier")),agree_names=d["ch"]==d.get("ch_classifier"),
                         n_ink=int(ink.sum()),prec=float((c[ink]>0.5).mean()) if ink.sum()>200 else np.nan,bg_ok=float((c[bg]<0.5).mean()) if bg.sum()>200 else np.nan,true_ink_share=float((c>0.5).mean()),rec=float(ink[c>0.5].mean()) if (c>0.5).sum()>200 else np.nan,
                         weak_prec=float((c[P0[box]>=np.quantile(P0[box],0.88)]>0.5).mean())))
print("detections stored (N strongest per region, N = true letters there):",len(rows),"| on a true letter:",sum(r["found"] for r in rows),"| right name:",sum(r["ident"] for r in rows))
for key,name in (("centre","centre strength"),("cs","centre strength x share of the named class"),("csa","the same, only where LetterSeg and the single-letter classifier give the same name")):
    for r in rows: r["cs"]=r["centre"]*r["share"]; r["csa"]=r["cs"] if r["agree_names"] else -1
    o=sorted(rows,key=lambda r:-r[key]); print(f"\nranked by {name}, all six regions pooled:")
    for k in (5,10,20,40):
        s=o[:k]
        if key=="csa": s=[r for r in s if r["csa"]>0]
        print(f"  top {k:2d}: on a true letter {sum(r['found'] for r in s):2d}/{len(s)}, right name {sum(r['ident'] for r in s):2d} | in the 4 mm box around them: traced ink that is real {np.nanmean([r['prec'] for r in s]):.2f} (weak map's own top-12% marks there: {np.mean([r['weak_prec'] for r in s]):.2f}), traced background that is right {np.nanmean([r['bg_ok'] for r in s]):.2f}, share of the real ink traced {np.nanmean([r['rec'] for r in s]):.2f}, real ink share of the box {np.mean([r['true_ink_share'] for r in s]):.2f} | regions {sorted(set(r['reg'] for r in s))}")
print("\nper region, boxes around ALL stored detections: traced ink that is real"); 
for reg in ["r1","r2","r3","r4","r6","r7"]:
    s=[r for r in rows if r["reg"]==reg]; print(f"  {reg}: {np.nanmean([r['prec'] for r in s]):.2f}; top 5 by centre x share: {np.nanmean([r['prec'] for r in sorted(s,key=lambda r:-r['cs'])[:5]]):.2f}, on a true letter {sum(r['found'] for r in sorted(s,key=lambda r:-r['cs'])[:5])}/5")
# box-level precision as a function of rank across all
o=sorted(rows,key=lambda r:-r["cs"]); pr=np.array([r["prec"] for r in o]); 
from scipy.stats import spearmanr
ok=np.isfinite(pr); print("\nSpearman(confidence, traced-ink precision in the box) over all detections: %.2f (n=%d)"%(spearmanr([r['cs'] for r,k in zip(o,ok) if k],pr[ok])[0],ok.sum()))
