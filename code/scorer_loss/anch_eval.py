"""Did the anchor hold, and did the model learn to treat the scrolls differently? (2026-11-19)
For one Scroll 1 region and a list of adapted weights:
  on Scroll 1: agreement with the standard model's map (left = adapted half, right = untouched half) and the weave-copy index of the map
               (weave_copy.py: largest correlation of the map with band-passed CT; about 0.1 for honest maps, 0.3-0.6 for collapsed ones);
  on the three other scrolls: label AP and the mean weave-copy index over 150 hand-labelled tiles that were NOT used as anchor
               (they are, like all of these tiles, part of the weak model's original training set).
If a run keeps the other scrolls clean while Scroll 1 turns to mesh, the anchor has only taught the model to tell the scrolls apart.
usage: A2_REGION=rK anch_eval.py NAME=PATH [NAME=PATH ...]   -> outputs/scorer_loss/anch/<region>.json (start first)"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
import dense_lib as DL, weave_copy as WC
from sklearn.metrics import average_precision_score
reg = REG or "r1"; os.makedirs(f"{OUT}/anch", exist_ok=True); fn = f"{OUT}/anch/{reg}{os.environ.get('ANCH_TAG', '')}.json"; res = json.load(open(fn)) if os.path.exists(fn) else {}
ct, ink, sup, canon, pub = load_data(); v = to_vol(ct); model, tp = load_model(train=False); base = {n: p.detach().clone() for n, p in tp}; ref = DL.Ref(reg); Wt = WC.weave_images(ct)
C = f"{R}/outputs/scoring_eval/L3/cache"; lab = np.load(f"{C}/lab.npy", mmap_mode="r"); ctm = np.load(f"{C}/ct.npy", mmap_mode="r")
sh = np.array([float((np.asarray(lab[i][::4, ::4]) > 0).mean()) for i in range(len(lab))]); ok = np.nonzero(sh > 0.05)[0]; ids = np.sort(np.random.default_rng(900).permutation(ok)[240:390])
SCT = [np.asarray(ctm[i]) for i in ids]; SL = [np.asarray(lab[i]) for i in ids]; SW = [WC.weave_images(c, sub=2) for c in SCT]; w = np.hanning(130)[1:-1]; HWs = torch.from_numpy(np.outer(w, w).astype(np.float32)).cuda() + 1e-3; pos = [(y, x) for y in range(0, 385, 64) for x in range(0, 385, 64)]
@torch.no_grad()
def src():
    ps, ls, wv = [], [], []
    for c, l, W in zip(SCT, SL, SW):
        vv = torch.from_numpy(c).cuda().permute(2, 0, 1)[FWD]; z = fwd(model, vv, pos, 96, False).sigmoid(); acc = torch.zeros(512, 512, device="cuda"); ws = torch.zeros(512, 512, device="cuda")
        for (y, x), zz in zip(pos, z): acc[y:y + 128, x:x + 128] += zz * HWs; ws[y:y + 128, x:x + 128] += HWs
        P = (acc / ws).cpu().numpy(); m = l[::2, ::2] > 0; ps.append(P[::2, ::2][m]); ls.append(l[::2, ::2][m] == 2); wv.append(WC.index(P, W, sub=2)[0])
    return float(average_precision_score(np.concatenate(ls), np.concatenate(ps))), float(np.mean(wv))
def run(sd):
    for n, p in tp: p.data.copy_(base[n] if sd is None else sd[n].to(p.device))
    P = full_map(model, v).astype(np.float32); d = ref(P); ap, sw = src(); return dict(all=d["all"], left=d["left"], right=d["right"], weave=WC.index(P, Wt)[0], src_ap=ap, src_weave=sw)
if "start" not in res: res["start"] = run(None); json.dump(res, open(fn, "w"), indent=1)
s0 = res["start"]; print(f"{reg} start: agreement left {s0['left']:.3f} right {s0['right']:.3f}, weave index {s0['weave']:.3f} | other scrolls: label AP {s0['src_ap']:.3f}, weave index {s0['src_weave']:.3f}", flush=True)
for a in sys.argv[1:]:
    name, path = a.split("=", 1)
    if name not in res:
        if not os.path.exists(path): print("missing", name); continue
        res[name] = run(torch.load(path, map_location="cpu")); json.dump(res, open(fn, "w"), indent=1)
    r = res[name]; print(f"{reg} {name:28s} Scroll 1: adapted half {r['left'] - s0['left']:+.3f}, untouched half {r['right'] - s0['right']:+.3f}, weave index {r['weave']:.3f} | other scrolls: label AP {r['src_ap'] - s0['src_ap']:+.3f}, weave index {r['src_weave']:.3f}", flush=True)
