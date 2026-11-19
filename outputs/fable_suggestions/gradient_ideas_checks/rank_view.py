"""What does the rank normalisation let the handwriting model see of the weak map? Per 1 cm frame (192 px), pixels are 0 below the top-28% value, 1 above the top-5% value, linear between."""
import sys, numpy as np, cv2
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss"); import dense_lib as DL
S=DL.S; cv2.setNumThreads(2)
print("region | frames | true ink share | of true-ink pixels: hidden (below the 28% cut) / on the ramp / saturated (top 5%) | share that is true ink: among saturated / ramp / hidden | ramp width in probability (median t05 - t28) | same, weak map blurred 0.3 mm first: hidden / ramp / saturated ; true among saturated / ramp")
for r in ["r1","r2","r3","r4","r6","r7"]:
    P=np.load(f"{S}/wtl/P0_{r}.npy").astype(np.float32); C=DL.canon(r); ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); ne=np.asarray(ct[:,:,::4]).max(-1)>0
    Pb=cv2.GaussianBlur(P,(0,0),32)
    acc={k:[] for k in ("hid","ramp","sat","p_sat","p_ramp","p_hid","w","bh","br","bs","bp_sat","bp_ramp","ink")}; n=0
    for y in range(0,2049,512):
        for x in range(0,2049,512):
            if ne[y:y+1024:16,x:x+1024:16].mean()<0.98: continue
            c=cv2.resize(C[y:y+1024,x:x+1024],(192,192),interpolation=cv2.INTER_AREA)>0.5
            if c.mean()<0.03: continue
            n+=1; acc["ink"].append(c.mean())
            for src,pre in ((P,""),(Pb,"b")):
                p=cv2.resize(src[y:y+1024,x:x+1024],(192,192),interpolation=cv2.INTER_AREA); t28,t05=np.quantile(p,[0.72,0.95]); hid=p<=t28; sat=p>=t05; ramp=~hid&~sat
                if pre=="": acc["hid"].append(hid[c].mean()); acc["ramp"].append(ramp[c].mean()); acc["sat"].append(sat[c].mean()); acc["p_sat"].append(c[sat].mean()); acc["p_ramp"].append(c[ramp].mean()); acc["p_hid"].append(c[hid].mean()); acc["w"].append(t05-t28)
                else: acc["bh"].append(hid[c].mean()); acc["br"].append(ramp[c].mean()); acc["bs"].append(sat[c].mean()); acc["bp_sat"].append(c[sat].mean()); acc["bp_ramp"].append(c[ramp].mean())
    a={k:float(np.mean(v)) for k,v in acc.items()}
    print(f"{r} | {n} | {a['ink']:.2f} | {a['hid']:.2f} / {a['ramp']:.2f} / {a['sat']:.2f} | {a['p_sat']:.2f} / {a['p_ramp']:.2f} / {a['p_hid']:.2f} | {np.median(acc['w']):.3f} | {a['bh']:.2f} / {a['br']:.2f} / {a['bs']:.2f} ; {a['bp_sat']:.2f} / {a['bp_ramp']:.2f}")
