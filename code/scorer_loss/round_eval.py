"""Score adapted weights on one Scroll 1 region two ways: agreement with the dense reference (truth, never used for training) and the
label-free arrangement contrast (LetterSeg centre strength on 1 cm frames minus the same frames with their 128 px tiles shuffled).
usage: A2_REGION=rK round_eval.py LETTERSEG_TAG|none NAME=PATH [NAME=PATH ...]
A second truth: average precision of the map on the region's own hand-labelled pixels (ink against labelled background).
-> prints one line per NAME and appends to outputs/scorer_loss/rounds/<region>.json {name: {all, left, right, contrast, lab_ap}}; 'start' = the weak model."""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
from a2_common import *
import dense_lib as DL
tag = sys.argv[1]; reg = REG or "r1"; os.makedirs(f"{OUT}/rounds", exist_ok=True); fn = f"{OUT}/rounds/{reg}.json"
res = json.load(open(fn)) if os.path.exists(fn) else {}
net = None
if tag != "none":
    import letterseg as LSM, pages as PG
    net = LSM.load(tag)
rng = np.random.default_rng(0); frames = [(int(rng.integers(0, 2049)), int(rng.integers(0, 2049))) for _ in range(48)]
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]
    return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def ctr(P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192))
    return float(torch.sigmoid(zh.float())[0, 0].flatten().topk(40).values.mean())
def contrast(M):
    if net is None: return None
    T = torch.from_numpy(M).cuda(); g = torch.Generator(device="cuda"); g.manual_seed(0); d = []
    for fy, fx in frames:
        P = T[fy:fy + 1024, fx:fx + 1024]; d.append(ctr(P) - ctr(shuf(P, g)))
    return float(np.mean(d))
ct, ink, sup, canon, pub = load_data(); v = to_vol(ct); model, tp = load_model(train=False); ref = DL.Ref(reg)
allp = dict(model.named_parameters()); base = {n: p.detach().clone() for n, p in allp.items()}   # weight files may hold the adapted subset or all weights
from sklearn.metrics import average_precision_score
SUP = np.flatnonzero(np.asarray(sup).ravel()); SUP = SUP[::max(1, len(SUP) // 300000)]; INK = np.asarray(ink).ravel()[SUP]
def lab_ap(M): return float(average_precision_score(INK, M.ravel()[SUP]))
def run(sd):
    for n, p in allp.items(): p.data.copy_(base[n])
    if sd is not None:
        for n, t in sd.items(): allp[n].data.copy_(t.to(allp[n].device))
    M = full_map(model, v).astype(np.float32); d = ref(M)
    return dict(all=float(d["all"]), left=float(d["left"]), right=float(d["right"]), contrast=contrast(M), lab_ap=lab_ap(M))
def save(name):   # re-read before writing: several scripts may score the same region at once
    cur = json.load(open(fn)) if os.path.exists(fn) else {}; cur[name] = res[name]; json.dump(cur, open(fn, "w"), indent=1)
def show(name):
    r, s = res[name], res["start"]; c = "" if r["contrast"] is None else " | arrangement contrast %+.3f" % r["contrast"]
    print("%s %-14s agreement %.3f (%+.3f vs weak start; left %+.3f, right %+.3f) | AP on the region's hand labels %.3f (%+.3f)%s" % (reg, name, r["all"], r["all"] - s["all"], r["left"] - s["left"], r["right"] - s["right"], r["lab_ap"], r["lab_ap"] - s["lab_ap"], c), flush=True)
if "start" not in res or (net is not None and res["start"]["contrast"] is None):
    res["start"] = run(None); save("start")
show("start")
for a in sys.argv[2:]:
    name, path = a.split("=", 1)
    if name not in res or (net is not None and res[name]["contrast"] is None):
        if not os.path.exists(path): print("missing", name, path); continue
        res[name] = run(torch.load(path, map_location="cpu")); save(name)
    show(name)
