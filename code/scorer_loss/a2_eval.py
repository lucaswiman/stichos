"""A2 evaluation of an arm's checkpoints. usage: a2_eval.py ARMDIR [--steps 0,10,25,50,100] [--null] [--smoke]
ARMDIR under outputs/scorer_loss/A2 (e.g. d3_s0, d3_null_s0, post_s0, pl_s0, ent_s0, oracle_s0, none). Maps are computed on the full-width crop.
--null: also the arm's shuffled-ADAPT-input evaluation (map on the shuffled ADAPT half, labels shuffled alike) and the matching source baseline."""
import sys, json, glob, os, argparse, numpy as np, torch, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score, roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--steps", default="0,10,25,50,100"); ap.add_argument("--null", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--maps_only", action="store_true"); a = ap.parse_args()
od = f"{A2}/{a.arm}"; os.makedirs(od, exist_ok=True); steps = [int(s) for s in a.steps.split(",")]
ct, ink, sup, canon, pub = load_data()
if not a.maps_only: L = load_ens("L", [f"{D3}/L{i}.pt" for i in range(3)]); V = load_ens("V", [f"{D3}/V{i}.pt" for i in range(2)]); D2 = load_d2("a", (0, 1, 2, 3, 4))
HALVES = {"ADAPT": (0, HALF), "HOLD": (HALF, 3072)}; FRAMES = {"ADAPT": [(y, x) for y in range(0, 2049, 512) for x in (0, 512)], "HOLD": [(y, x) for y in range(0, 2049, 512) for x in (1536, 2048)]}
def metrics(P, ink_, sup_, canon_, pub_, halves=HALVES, frames=FRAMES):
    r = {}
    for h, (c0, c1) in halves.items():
        Ph, ih, sh = P[:, c0:c1], ink_[:, c0:c1], sup_[:, c0:c1]; idx = np.flatnonzero(sh.ravel()); idx = np.random.default_rng(0).choice(idx, min(len(idx), 400000), replace=False)
        y = ih.ravel()[idx] > 0; m = dict(AP=float(average_precision_score(y, Ph.ravel()[idx])), AUROC=float(roc_auc_score(y, Ph.ravel()[idx])))
        m["corr_canon"] = float(np.corrcoef(Ph[::4, ::4].ravel(), canon_[:, c0:c1][::4, ::4].ravel())[0, 1]); m["corr_public"] = float(np.corrcoef(Ph[::4, ::4].ravel(), pub_[:, c0:c1][::4, ::4].ravel())[0, 1])
        m["ink"] = float((Ph > .5).mean()); m["ncomp"] = int(ndi.label(Ph > .5)[1]); m["meanP"] = float(Ph.mean())
        F_ = torch.from_numpy(np.stack([P[y0:y0 + 1024, x0:x0 + 1024] for y0, x0 in frames[h]]).astype(np.float32)).to(dev)
        with torch.no_grad(): m["L"] = float(L.value(F_).mean()); m["V"] = float(V.value(F_).mean()); m["D2"] = float(D2.mean(F_).mean())
        m["invalid_frames"] = int((invalid_frames(torch.nn.functional.adaptive_avg_pool2d(F_[:, None], 192)[:, 0]) | invalid_frames(torch.nn.functional.adaptive_avg_pool2d(F_[:, None], 160)[:, 0], lo=(.68, .72), hi=(.92, .96))).sum())
        r[h] = m
    return r
vfull = to_vol(ct); model, tp = load_model(train=False)
src_path = f"{A2}/none/map0.npy"
if os.path.exists(src_path): P0 = np.load(src_path).astype(np.float32)
else: P0 = full_map(model, vfull).astype(np.float16).astype(np.float32); os.makedirs(f"{A2}/none", exist_ok=True); np.save(src_path, P0.astype(np.float16))
res = {}
is_post = a.arm.startswith("post")
for st in steps:
    mp = f"{od}/map{st:03d}.npy"
    if os.path.exists(mp) and st != 0: P = np.load(mp).astype(np.float32)
    elif st == 0: P = P0
    else:
        f = f"{od}/step{st:03d}.pt"
        if not os.path.exists(f): print("missing", f); continue
        if is_post:
            net = PostNet().to(dev); net.load_state_dict(torch.load(f)); 
            with torch.no_grad(): P = net(torch.from_numpy(P0).cuda()[None])[0].cpu().numpy()
        else:
            sd = torch.load(f, map_location="cuda")
            for n_, p in tp: p.data.copy_(sd[n_])
            P = full_map(model, vfull)
    P = P.astype(np.float16).astype(np.float32)
    if a.maps_only: np.save(mp, P.astype(np.float16)); continue
    res[st] = metrics(P, ink, sup, canon, pub)
    np.save(f"{od}/map{st:03d}.npy", P.astype(np.float16))
    print(a.arm, st, {h: {k: round(v, 3) for k, v in m.items() if k in ("AP", "V", "L", "ink", "corr_canon")} for h, m in res[st].items()}, flush=True)
if a.null and not a.maps_only:   # shuffled-input evaluation on ADAPT (as in training), plus the shuffled source baseline
    cs, is_, ss = shuf64(ct[:, :HALF].copy()), shuf64(ink[:, :HALF]), shuf64(sup[:, :HALF]); csh = shuf64(canon[:, :HALF]); psh = shuf64(pub[:, :HALF]); vs = to_vol(cs); resn = {}
    model2, tp2 = load_model(train=False)
    for st in steps:
        if st == 0: sd = None
        else:
            sd = torch.load(f"{od}/step{st:03d}.pt", map_location="cuda")
            for n_, p in tp2: p.data.copy_(sd[n_])
        P = full_map(model2, vs); resn[st] = metrics(P, is_, ss, csh, psh, {"ADAPT": (0, HALF)}, {"ADAPT": FRAMES["ADAPT"]}); print(a.arm, "shuffled", st, {k: round(v, 3) for k, v in resn[st]["ADAPT"].items() if k in ("AP", "V", "L", "ink")}, flush=True)
    res["shuffled_input"] = resn
if not a.maps_only: json.dump(res, open(f"{od}/eval{'_smoke' if a.smoke else ''}.json", "w"), indent=1)
