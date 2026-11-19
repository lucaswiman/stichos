import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle, glob, json; from sklearn.metrics import average_precision_score as aps; from scipy.stats import spearmanr
from wlib import *; from weave_index import *
rows=pickle.load(open(f"{OUT}/q3_r1_rows.pkl","rb")); L=[]
def bandshare(P,pitch=9.6):
    S,_=spectrum(P); b=get_mask(512,pitch)[1]; S2=S.copy(); S2[0,0]=0; return float((b*S2).sum()/S2.sum())
L.append("### Region 1 (step 100 unless stated; W_L/W_R = index on left (ADAPT) / right (HOLD) half; AP_L/AP_R from eval.json)\n\n| map | W (full) | W_L | W_R | ridge ratio | band share of power | AP_L | AP_R |\n|---|---|---|---|---|---|---|---|")
P=load_r1("std"); z=np.load(f"{R}/outputs/scorer_loss/pilot/s1_ds4_lab.npz")
def ap_h(P,zz): return [float(aps(zz["ink"][:,sl][zz["sup"][:,sl]],P[:,sl][zz["sup"][:,sl]])) for sl in (slice(0,1536),slice(1536,3072))]
a=ap_h(P,z); L.append(f"| standard model | {weave_index(P):.4f} | {weave_index(P[:,:1536]):.4f} | {weave_index(P[:,1536:]):.4f} | {ridge_ratio(P):.2f} | {bandshare(P):.1e} | {a[0]:.3f} | {a[1]:.3f} |")
r0=[r for r in rows if r['run']=='none'][0]; P0=load_r1("none/map000")
L.append(f"| weak model before (none, step 0) | {r0['W_full']:.4f} | {r0['W_left']:.4f} | {r0['W_right']:.4f} | {r0['ratio']:.2f} | {bandshare(P0):.1e} | {r0['apL']:.3f} | {r0['apR']:.3f} |")
for r in rows:
    if r['step']==100: 
        Pm=load_r1(f"{r['run']}/map100"); L.append(f"| {r['run']} | {r['W_full']:.4f} | {r['W_left']:.4f} | {r['W_right']:.4f} | {r['ratio']:.2f} | {bandshare(Pm):.1e} | {r['apL']:.3f} | {r['apR']:.3f} |")
# Region 2
z2=np.load(f"{R}/outputs/scorer_loss/pilot_r2/s1_ds4_lab.npz"); A2R=f"{R}/outputs/scorer_loss/A2_r2"
L.append("\n### Region 2 (own AP computation, left/right half of the 3072 map)\n\n| map | W (full) | W_L | W_R | ridge ratio | AP_L | AP_R |\n|---|---|---|---|---|---|---|")
cn=np.load(f"{R}/outputs/scorer_loss/pilot_r2/canon.npy").astype(np.float32); a=ap_h(cn,z2)
L.append(f"| standard (canon) | {weave_index(cn):.4f} | {weave_index(cn[:,:1536]):.4f} | {weave_index(cn[:,1536:]):.4f} | {ridge_ratio(cn):.2f} | {a[0]:.3f} | {a[1]:.3f} |")
r2=[]
for d in sorted(glob.glob(A2R+"/*/")):
    run=os.path.basename(d.rstrip("/")); 
    for step,fn in ([(0,"map000")] if run=="none" else [(100,"map100")]):
        f=f"{d}{fn}.npy"
        if not os.path.exists(f): continue
        P=np.load(f).astype(np.float32); a=ap_h(P,z2); w=weave_index(P); r2.append((run,step,w,a[1]))
        L.append(f"| {run} step {step} | {w:.4f} | {weave_index(P[:,:1536]):.4f} | {weave_index(P[:,1536:]):.4f} | {ridge_ratio(P):.2f} | {a[0]:.3f} | {a[1]:.3f} |")
x=[r for r in r2]; L.append(f"\nRegion 2, {len(x)} maps: Spearman(-W, AP_R) = {spearmanr([-r[2] for r in x],[r[3] for r in x]).correlation:+.3f}")
open(f"{OUT}/q3a_tables.md","w").write("\n".join(L)); print("\n".join(L))
