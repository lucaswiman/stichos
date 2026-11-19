"""Dense yardstick for the Scroll 1 adaptation runs. The hand labels of each 3 cm region cover 6-21% of a half, i.e. 2-5 letters, so label AP
per half is a statement about a few letters. The standard model's map of the region reads every line (tile AUROC 0.93-0.99 against the
labels where they exist) and is used here as a reference for all 36 tiles (512 px = 4.9 mm) of a region:
  agreement = mean over tiles of the correlation between the map and the standard map inside the tile, both blurred by 0.1 mm (also 0.3 mm,
  to check that a change is not just smoothing).
Writes dense.json into every run directory (per step: left, right, tiles) and prints a table by variant. usage: dense_eval.py [--table-only]"""
import sys, os, json, glob, re, numpy as np, cv2
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; REGS = {"region 1": ("A2", "pilot"), "region 2": ("A2_r2", "pilot_r2")}
import os as _os
if _os.environ.get("A2_CTF"): REGS = {k: (a + "_" + _os.environ["A2_CTF"], p) for k, (a, p) in REGS.items()}      # runs on filtered CT (A2_CTF=high8): same reference, separate directories
def canon(reg): return np.load(f"{S}/{REGS[reg][1]}/canon.npy").astype(np.float32) if reg != "region 1" else cv2.resize(cv2.imread("/home/lucaswiman/personal/scrollprize/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
def tiles(Pb, Cb): return np.array([[np.corrcoef(Pb[y:y + 512, x:x + 512].ravel()[::7], Cb[y:y + 512, x:x + 512].ravel()[::7])[0, 1] for x in range(0, 3072, 512)] for y in range(0, 3072, 512)])
def measure(P, CB): return {f"s{sg}": tiles(cv2.GaussianBlur(P, (0, 0), sg), CB[sg]) for sg in (10, 30)}
if "--table-only" not in sys.argv:
    for reg, (A, _) in REGS.items():
        C = canon(reg); CB = {sg: cv2.GaussianBlur(C, (0, 0), sg) for sg in (10, 30)}
        for d in sorted(glob.glob(f"{S}/{A}/*/")):
            r = os.path.basename(d.rstrip("/")); out = f"{d}/dense.json"
            steps = [0] if r == "none" else [k for k in (10, 25, 50, 100) if os.path.exists(f"{d}/map{k:03d}.npy")]
            if not steps: continue
            if os.path.exists(out) and len(json.load(open(out))) == len(steps): continue
            res = {}
            for k in steps:
                m = measure(np.load(f"{d}/map{k:03d}.npy").astype(np.float32), CB); res[str(k)] = {sg: dict(left=float(t[:, :3].mean()), right=float(t[:, 3:].mean()), tiles=np.round(t, 4).tolist()) for sg, t in m.items()}
            json.dump(res, open(out, "w")); print("dense", reg, r, flush=True)
VAR = [("real labels (2-3 letters of the left half)", "oracle_s{}"), ("pseudo-labels", "pl_s{}"), ("Idea 5, no anchor", "i5_s{}"), ("  moving average of weights", "i5_s{}_ema"), ("Idea 5 + coarse agreement", "i5_s{}_cons"), ("  moving average of weights", "i5_s{}_cons_ema"), ("  same, weights averaged over steps 25-100", "i5_s{}_cons_avg"), ("  rerun", "i5_s{}_cons_e"), ("  rerun, moving average of weights", "i5_s{}_cons_e_ema"),
       ("Idea 5 + cons + fibre-scale penalty", "i5_s{}_consfib"), ("Idea 5 + cons + spectral", "i5_s{}_consspec"), ("pseudo-labels + 0.3 x Idea 5", "pl_s{}_i5w"), ("pseudo-labels + 0.3 x Idea 5 + cons", "pl_s{}_i5wcons"), ("pseudo-labels + spectral", "pl_s{}_spec"), ("pseudo-labels + TV", "pl_s{}_tv"),
       ("Idea 5 + cons, 4 frames per step", "i5_s{}_cons_n4"), ("Idea 5 + cons, learning rate 3e-4", "i5_s{}_cons_lr3"), ("  moving average of weights", "i5_s{}_cons_lr3_ema"), ("Idea 5 + gestalt agreement + cons", "i5_s{}_cons_gest"), ("Idea 5 + cons + turned-copy agreement", "i5_s{}_cons_eqv"),
       ("Idea 5 + cons, same-tiling anchor", "i5_s{}_cons_same"), ("pseudo-labels filtered by the cleaner", "pplf_s{}"), ("Idea 5 + cons + online heads", "i5_s{}_cons_adv"), ("  moving average of weights", "i5_s{}_cons_adv_ema"), ("Idea 5 + online heads, no anchor", "i5_s{}_adv"), ("  moving average of weights", "i5_s{}_adv_ema"),
       ("Idea 5 + weave penalty, no anchor", "i5_s{}_weave"), ("  moving average of weights", "i5_s{}_weave_ema"), ("Idea 5 + cons + weave penalty", "i5_s{}_cons_weave"), ("  moving average of weights", "i5_s{}_cons_weave_ema"),
       ("gradient of the weave-trained scorer (Idea 7), no anchor", "i5_s{}_i7w"), ("  moving average of weights", "i5_s{}_i7w_ema"), ("gradient of the weave-trained scorer + cons", "i5_s{}_cons_i7w"), ("  moving average of weights", "i5_s{}_cons_i7w_ema"),
       ("Idea 5 + cons, top third of frames by starting score", "i5_s{}_cons_sel"), ("  moving average of weights", "i5_s{}_cons_sel_ema"), ("Idea 5, top third of frames, no anchor", "i5_s{}_sel"),
       ("Idea 5 + cons, adapted on the RIGHT half", "i5_s{}_consR"), ("Idea 5, no anchor, adapted on the RIGHT half", "i5_s{}_R"),
       ("Idea 5 gradient from the ImageNet-backbone control scorer", "i5_s{}_img"), ("Idea 5 gradient from the untrained-backbone control scorer", "i5_s{}_rnd"), ("scrambled-input control (Idea 5)", "i5_null_s{}")]
out = []; P_ = lambda s="": (out.append(s), print(s))
P_("Change in agreement with the standard model's map at step 100 (mean per-tile correlation, 0.1 mm blur; 36 tiles per region), mean over seeds [per seed: both halves]; in brackets the same at 0.3 mm blur; then label-AP change left / right for comparison.")
P_("| variant | region 1: left / right | region 1 per seed (whole region) | region 1 label AP | region 2: left / right | region 2 per seed | region 2 label AP |"); P_("|---|---|---|---|---|---|---|")
for name, pat in VAR:
    cells = []; any_ = False
    for reg, (A, _) in REGS.items():
        b = json.load(open(f"{S}/{A}/none/dense.json"))["0"]; e0 = json.load(open(f"{S}/{A}/none/eval.json"))["0"]; rows = []
        for seed in range(4):
            f = f"{S}/{A}/{pat.format(seed)}/dense.json"
            if os.path.exists(f) and "100" in json.load(open(f)):
                d = json.load(open(f))["100"]; ej = f"{S}/{A}/{pat.format(seed)}/eval.json"; e = json.load(open(ej))["100"] if os.path.exists(ej) and "100" in json.load(open(ej)) else None
                rows.append((d["s10"]["left"] - b["s10"]["left"], d["s10"]["right"] - b["s10"]["right"], d["s30"]["left"] - b["s30"]["left"], d["s30"]["right"] - b["s30"]["right"], (e["ADAPT"]["AP"] - e0["ADAPT"]["AP"]) if e else np.nan, (e["HOLD"]["AP"] - e0["HOLD"]["AP"]) if e else np.nan))
        if rows: any_ = True; r = np.array(rows); cells += [f"{r[:, 0].mean():+.3f} / {r[:, 1].mean():+.3f} ({r[:, 2].mean():+.3f} / {r[:, 3].mean():+.3f})", ", ".join(f"{(x[0] + x[1]) / 2:+.2f}" for x in rows), f"{np.nanmean(r[:, 4]):+.3f} / {np.nanmean(r[:, 5]):+.3f}"]
        else: cells += ["-", "-", "-"]
    if any_: P_(f"| {name} | " + " | ".join(cells) + " |")
open(f"{S}/dense_summary{'_' + _os.environ['A2_CTF'] if _os.environ.get('A2_CTF') else ''}.md", "w").write("\n".join(out) + "\n")
