import json, glob, os, numpy as np, cv2
S="/home/lucaswiman/personal/scrollprize/outputs/joint_unroll/S1_6/"
R={os.path.basename(f)[4:-5]:json.load(open(f)) for f in sorted(glob.glob(S+"res_*.json"))}
keys=[("letter_topk","letter top5 (surr)"),("T10","T10 (NMS)"),("D2_f012","D2 f012"),("D2_f34","D2 f34 (held out)"),("B2","B2"),("ink","ink frac"),("AP","label AP"),("r_ink3d","3D-ink r")]
md=["| run | steps | "+" | ".join(f"d {n}" for _,n in keys)+" | d RMS end |","|---|---|"+"---|"*(len(keys)+1)]
for k,r in R.items():
    md.append(f"| {k} | {r['steps']} | "+" | ".join(f"{r['after'][a]-r['before'][a]:+.4f}" for a,_ in keys)+f" | {r['d']['rms_end']:.2f} |")
md+=["","Before values (per condition):","| run | "+" | ".join(n for _,n in keys)+" |","|---|"+"---|"*len(keys)]
for k,r in R.items(): md.append(f"| {k} | "+" | ".join(f"{r['before'][a]:.4f}" for a,_ in keys)+" |")
for k,r in R.items():
    if "corr_correction_vs_minus_inj" in r["d"]: md.append(f"\n{k}: injected-field recovery: corr(correction, -injected)={r['d']['corr_correction_vs_minus_inj']:.3f}, RMS error {r['d']['rms_err_before']:.2f} -> {r['d']['rms_err_after']:.2f}")
open(S+"s16_table.md","w").write("\n".join(md)+"\n"); print("\n".join(md))
# contact sheets
for k in R:
    c=k.split("_",1)[1] if k.count("_")>=1 else k; cond=k.split("_")[1]
    b=cv2.imread(S+f"map_before_{cond}.png",0); a=cv2.imread(S+f"map_after_{k}.png",0); d=np.load(S+f"d_{k}.npy")
    dn=cv2.applyColorMap(np.clip((d+8)/16*255,0,255).astype(np.uint8),cv2.COLORMAP_COOL)
    im=np.concatenate([cv2.cvtColor(b,cv2.COLOR_GRAY2BGR),cv2.cvtColor(a,cv2.COLOR_GRAY2BGR),cv2.cvtColor(cv2.absdiff(a,b)*3,cv2.COLOR_GRAY2BGR),dn],1)
    cv2.imwrite(S+f"sheet_{k}.png",cv2.resize(im,(2048,512)))
