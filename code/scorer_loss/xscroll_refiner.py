"""A tracer learned from OTHER scrolls: real (weak map -> hand label) pairs from PHerc 0814, 0841 and 0009B, tested on Scroll 1. (2026-11-19)
No Scroll 1 map, label or CT is used to train it. For each other scroll the weak map of its training tiles is made with the ink model that
was trained WITHOUT that scroll (leave-one-out checkpoints no<scroll>_s0), so the maps are as poor as the weak model's map of Scroll 1 is.
A U-Net (the Idea 4 cleaner class) then learns map -> label on the labelled pixels (about 10% of each 4.9 mm tile), all 8 orientations.
  xscroll_refiner.py maps                  -> outputs/scorer_loss/xscroll/P_loo.npy  [1800, 512, 512] uint8
  xscroll_refiner.py train TAG [steps=3000] [seed=0] [exclude=<scroll>]   -> outputs/scorer_loss/xscroll/<TAG>.pt
  xscroll_refiner.py eval TAG r1 r2 ...    -> stroke AUROC, agreement, label files outputs/letterseg/lab_xs_<TAG>_<region>.npy, maps xscroll/<TAG>_<region>.npy
Working scale as everywhere else: 1024 map px -> 192 px, so a 512 px tile is a 96 px input, rank-normalised on its own."""
import sys, os, json, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"; X = f"{S}/xscroll"; C = f"{R}/outputs/scoring_eval/L3/cache"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw"); sys.path.insert(0, f"{R}/code/scoring_eval/hw/idea4"); sys.path.insert(0, f"{R}/code/llm_labels")
import pages
from cleaner import Cleaner, dice_loss
dev = "cuda"; key = lambda q: "0814" if "814" in q else "0841" if "841" in q else "0009B"
def cmd_maps():
    import teacher_model as TM
    ct = np.load(f"{C}/ct.npy", mmap_mode="r"); meta = json.load(open(f"{C}/meta.json")); P = np.zeros((len(meta), 512, 512), np.uint8); w = np.hanning(130)[1:-1]; HW = torch.from_numpy(np.outer(w, w).astype(np.float32)).to(dev) + 1e-3
    pos = [(y, x) for y in range(0, 385, 64) for x in range(0, 385, 64)]
    for sc in ("0814", "0841", "0009B"):
        m = TM.HybridInk(); m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/L3/ckpt/no{sc}_s0/step01200.pt", map_location="cpu", weights_only=True)["model"]); m = m.to(dev).eval(); idx = [i for i in range(len(meta)) if key(meta[i][0]) == sc]
        for n, i in enumerate(idx):
            v = torch.from_numpy(np.ascontiguousarray(ct[i])).to(dev).permute(2, 0, 1)[list(range(16)) + [15]]; x = TM.robust_mad(torch.stack([v[:, y:y + 128, xx:xx + 128] for y, xx in pos]).float()[:, None])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): z = m(x)[:, 0].float().sigmoid()
            acc = torch.zeros(512, 512, device=dev); ws = torch.zeros(512, 512, device=dev)
            for (y, xx), zz in zip(pos, z): acc[y:y + 128, xx:xx + 128] += zz * HW; ws[y:y + 128, xx:xx + 128] += HW
            P[i] = (acc / ws * 255).round().clamp(0, 255).byte().cpu().numpy()
            if n % 200 == 0: print(sc, n, len(idx), flush=True)
    np.save(f"{X}/P_loo.npy", P); lab = np.load(f"{C}/lab.npy", mmap_mode="r")
    from sklearn.metrics import average_precision_score
    for sc in ("0814", "0841", "0009B"):
        idx = [i for i in range(len(meta)) if key(meta[i][0]) == sc][::6]; l = np.concatenate([np.asarray(lab[i])[::4, ::4].ravel() for i in idx]); p = np.concatenate([P[i][::4, ::4].ravel() for i in idx]); print(sc, "leave-one-out weak map, label AP on its own tiles %.3f (ink share of labels %.2f)" % (average_precision_score(l[l > 0] == 2, p[l > 0]), (l[l > 0] == 2).mean()))
def dih(t, k, fl): t = torch.rot90(t, k, (-2, -1)); return t.flip(-1) if fl else t
def cmd_train(tag, steps=3000, seed=0, exclude=""):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); meta = json.load(open(f"{C}/meta.json")); keep = [i for i in range(len(meta)) if key(meta[i][0]) != exclude]
    P = torch.from_numpy(np.load(f"{X}/P_loo.npy")[keep]).to(dev); L = torch.from_numpy(np.load(f"{C}/lab.npy")[keep]).to(dev); n = len(keep); val = rng.permutation(n)[:n // 10]; tr = np.setdiff1d(np.arange(n), val)
    net = Cleaner(load=True).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    best = 0.0
    def batch(ids, aug=True):
        p = P[ids].float() / 255; l = L[ids]
        if aug: k, fl = int(rng.integers(4)), bool(rng.integers(2)); p, l = dih(p, k, fl), dih(l, k, fl)
        Sx = pages.soft_rank(F.interpolate(p[:, None], size=96, mode="area")).view(len(ids), 1, 96, 96); ink = F.interpolate((l == 2).float()[:, None], size=96, mode="area"); bg = F.interpolate((l == 1).float()[:, None], size=96, mode="area")
        return Sx, (ink > 0.5).float(), ((ink > 0.5) | (bg > 0.5)).float()
    for it in range(steps):
        net.train(); Sx, T, w = batch(torch.from_numpy(rng.choice(tr, 64)).to(dev)); z = net(Sx); loss = (F.binary_cross_entropy_with_logits(z, T, reduction="none") * w).sum() / w.sum().clamp(min=1) + dice_loss(torch.sigmoid(z) * w, T * w)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 100 == 0 or it == steps - 1:
            net.eval(); from sklearn.metrics import average_precision_score
            with torch.no_grad(): Sx, T, w = batch(torch.from_numpy(val).to(dev), aug=False); zv = torch.cat([net(Sx[i:i + 64]) for i in range(0, len(val), 64)]); m = w > 0; ap1 = average_precision_score(T[m].cpu().numpy(), torch.sigmoid(zv)[m].cpu().numpy()); ap0 = average_precision_score(T[m].cpu().numpy(), F.interpolate(P[torch.from_numpy(val).to(dev)].float()[:, None] / 255, size=96, mode="area")[m].cpu().numpy())
            print(it, round(float(loss.detach()), 4), "held-out tiles of the other scrolls: label AP of the weak map %.3f -> refined %.3f" % (ap0, ap1), flush=True)
            if it > 0 and ap1 > best: best = ap1; torch.save(net.state_dict(), f"{X}/{tag}.pt"); print("   saved (best so far)", flush=True)   # it overfits within a few hundred steps: keep the best held-out point
@torch.no_grad()
def refine(net, P):
    """P [3072,3072] numpy -> refined map, 512 px tiles (96 px inputs, ranked per tile) at stride 128, 8 orientations"""
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).to(dev); acc = torch.zeros_like(Pt); n = torch.zeros_like(Pt); pos = [(y, x) for y in range(0, Pt.shape[0] - 511, 128) for x in range(0, Pt.shape[1] - 511, 128)]
    for i in range(0, len(pos), 64):
        Sx = pages.soft_rank(F.interpolate(torch.stack([Pt[y:y + 512, x:x + 512] for y, x in pos[i:i + 64]])[:, None], size=96, mode="area")).view(-1, 1, 96, 96); a = 0
        for k in range(4):
            for fl in (False, True):
                v = torch.rot90(Sx, k, (-2, -1)); v = v.flip(-1) if fl else v; o = torch.sigmoid(net(v)); o = o.flip(-1) if fl else o; a = a + torch.rot90(o, -k, (-2, -1))
        a = F.interpolate(a / 8, size=512, mode="bilinear", align_corners=False)[:, 0]
        for (y, x), v in zip(pos[i:i + 64], a): acc[y:y + 512, x:x + 512] += v; n[y:y + 512, x:x + 512] += 1
    return (acc / n.clamp(min=1)).cpu().numpy()
def cmd_eval(tag, regs):
    import dense_lib as DL
    from sklearn.metrics import roc_auc_score
    net = Cleaner(load=False).to(dev); net.load_state_dict(torch.load(f"{X}/{tag}.pt")); net.eval(); out = {}
    for r in regs:
        P0 = np.load(f"{S}/wtl/P0_{r}.npy").astype(np.float32); Cm = DL.canon(r); ne = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0; V = refine(net, P0); ref = DL.Ref(r)
        st = (P0 > 0.5) & ne; yes = st & (Cm > 0.5); no = st & (Cm < 0.2); sel = yes | no; au = float(roc_auc_score(yes[sel][::17], V[sel][::17])); k = (V >= 0.6) & ne; b = (V <= 0.1) & ne
        lab = np.zeros(V.shape, np.uint8); lab[b] = 1; lab[k] = 2; np.save(f"{R}/outputs/letterseg/lab_xs_{tag}_{r}.npy", lab); np.save(f"{X}/{tag}_{r}.npy", V.astype(np.float16))
        out[r] = dict(auroc=au, agree_weak=ref(P0)["all"], agree_refined=ref(V)["all"], agree_blur=ref(cv2.GaussianBlur(P0, (0, 0), 30))["all"], ink_area=float(k.mean()), precision=float((Cm[k] > 0.5).mean()) if k.any() else None, recall=float(k[Cm > 0.5].mean()), bg_area=float(b.mean()), bg_real=float((Cm[b] > 0.5).mean()) if b.any() else None)
        print(r, {a: (round(v, 3) if v is not None else None) for a, v in out[r].items()}, flush=True)
    json.dump(out, open(f"{X}/eval_{tag}.json", "w"), indent=1)
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "maps": cmd_maps()
    elif c == "train": cmd_train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3000, int(sys.argv[4]) if len(sys.argv) > 4 else 0, sys.argv[5] if len(sys.argv) > 5 else "")
    elif c == "eval": cmd_eval(sys.argv[2], sys.argv[3:])
