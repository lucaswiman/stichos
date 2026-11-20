"""Label-free scoring on sections of an UNREAD scroll (2026-11-19). For each named weight file (or 'start' = the weak model), the full ink map
of the section and its arrangement contrast (LetterSeg centre strength on 1 cm frames minus the same frames with their 128 px tiles shuffled),
averaged over both LetterSeg folds (neither ever saw this scroll), on frames that are >= 90% non-empty CT. Maps are cached for pictures.
usage: A2_REGION=<section> unread_eval.py NAME=PATH ...   -> outputs/scorer_loss/unread/<section>.json, maps in the scratchpad"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
from a2_common import *
import letterseg as LSM, pages as PG
reg = REG; os.makedirs(f"{OUT}/unread", exist_ok=True); fn = f"{OUT}/unread/{reg}.json"
MAPS = "/tmp/claude-1000/-home-lucaswiman-personal-scrollprize/a6958616-0678-4e14-9e73-9c0207e21910/scratchpad/unread_maps"; os.makedirs(MAPS, exist_ok=True)
nets = [LSM.load(t) for t in ("foldA", "foldB")]
ct = np.load(f"{PILOT}/s1_ds4_16pl.npy"); ne = ct.max(-1) > 0; v = to_vol(ct)
frames = [(y, x) for y in range(0, 2049, 256) for x in range(0, 2049, 256) if ne[y:y + 1024, x:x + 1024].mean() >= 0.9]
model, tp = load_model(train=False); allp = dict(model.named_parameters()); base = {n: p.detach().clone() for n, p in allp.items()}
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]
    return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def ctr(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return float(torch.sigmoid(zh.float())[0, 0].flatten().topk(40).values.mean())
def contrast(M, frames_=None):
    frames_ = frames if frames_ is None else frames_; T = torch.from_numpy(M).cuda(); out = []
    for net in nets:
        g = torch.Generator(device="cuda"); g.manual_seed(0); out.append(np.mean([ctr(net, T[y:y + 1024, x:x + 1024]) - ctr(net, shuf(T[y:y + 1024, x:x + 1024], g)) for y, x in frames_]))
    return float(np.mean(out)), [float(o) for o in out]
REF = np.load(f"{PILOT}/ref.npy").astype(np.float32) if os.path.exists(f"{PILOT}/ref.npy") else None   # a published prediction of the same pixels: diagnostic reference only, never used for selection
def ref_agree(M, j0=0):
    if REF is None: return None
    import cv2; Mb = cv2.GaussianBlur(M, (0, 0), 10); Cb = cv2.GaussianBlur(REF, (0, 0), 10); t = [float(np.corrcoef(Mb[i:i + 512, j:j + 512].ravel()[::7], Cb[i:i + 512, j:j + 512].ravel()[::7])[0, 1]) for i in range(0, 3072, 512) for j in range(j0 * 512, 3072, 512) if ne[i:i + 512, j:j + 512].mean() > 0.95]
    return float(np.mean(t)) if t else None
res = json.load(open(fn)) if os.path.exists(fn) else {}
for a in sys.argv[1:]:
    name, path = a.split("=", 1)
    for n, p in allp.items(): p.data.copy_(base[n])
    if path != "start":
        for n, t in torch.load(path, map_location="cpu").items(): allp[n].data.copy_(t.to(allp[n].device))
    M = full_map(model, v).astype(np.float32); M[~ne] = 0; np.save(f"{MAPS}/{reg}_{name}.npy", M.astype(np.float16))
    c, cs = contrast(M); res[name] = dict(contrast=c, contrast_folds=cs, frames=len(frames), mean_p=float(M[ne].mean()), ref_agreement=ref_agree(M))
    res[name]["contrast_right"] = contrast(M, [f for f in frames if f[1] >= 1536])[0] if any(f[1] >= 1536 for f in frames) else None; res[name]["ref_agreement_right"] = ref_agree(M, 3)   # right half only (never trained on when runs use the left halves)
    cur = json.load(open(fn)) if os.path.exists(fn) else {}; cur[name] = res[name]; json.dump(cur, open(fn, "w"), indent=1)
    print(f"{reg} {name:14s} arrangement contrast {c:+.4f} (folds {cs[0]:+.4f} / {cs[1]:+.4f}) over {len(frames)} frames | mean ink prob {res[name]['mean_p']:.3f}" + ("" if res[name]["ref_agreement"] is None else f" | agreement with the published reference {res[name]['ref_agreement']:+.3f} (right half {res[name]['ref_agreement_right']:+.3f}; right-half contrast {res[name]['contrast_right']:+.4f})"), flush=True)
