"""Shared for the label checks (2026-11-20): per labelled segment (default the PHerc. 1447 windings data/pherc1447_ymn_<w>; env LABEL_SEGS for others), the labels / mask / non-empty mask cropped
to the map grid, and the baseline argus letter score per 256 px cell (arrangement contrast of the 1 cm frame centred on the cell, LetterSeg
fold A, MEAN OVER 4 SHUFFLES so that cells near 0 do not change group with the shuffle seed; frames >= 90% non-empty; NaN elsewhere),
cached in <wrap>/maps/argus_cellscore.npy."""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG
SEGS = dict(x.split("=") for x in os.environ.get("LABEL_SEGS", "w058=pherc1447_ymn_w058,w060=pherc1447_ymn_w060").split(","))   # LABEL_SEGS="name=datadir,...": other labelled segments (same layout)
WR = tuple(SEGS); GR = ("no letters (argus <= 0)", "between", "letters (argus >= 0.10)", "whole mask")
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]; return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def lscore(net, P, nshuf=4):
    pr = lambda Q: float(torch.sigmoid(net(PG.soft_rank(F.adaptive_avg_pool2d(Q[None, None], 192)).view(1, 1, 192, 192))[2].float())[0, 0].flatten().topk(40).values.mean()); a = pr(P); out = []
    for s in range(nshuf): g = torch.Generator(device="cuda"); g.manual_seed(s); out.append(a - pr(shuf(P, g)))
    return float(np.mean(out))
def load(w):
    D = f"{R}/data/{SEGS[w]}"; (y0, x0) = json.load(open(f"{D}/maps/crop.json"))["origin"]; base = np.load(f"{D}/maps/argus.npy").astype(np.float32); h, wd = base.shape
    def crop(a):
        out = np.zeros((h, wd), a.dtype); s = a[y0:y0 + h, x0:x0 + wd]; out[:s.shape[0], :s.shape[1]] = s; return out
    lab = crop(np.load(f"{D}/lab96.npy").astype(np.float32)) > 0.5; msk = crop(np.load(f"{D}/mask96.npy")); ne = crop(np.load(f"{D}/valid96.npy")); fp = f"{D}/maps/argus_cellscore.npy"
    if not os.path.exists(fp):
        net = LSM.load("foldA"); T = torch.from_numpy(base).cuda(); S = np.full((h, wd), np.nan, np.float32)
        for y in range(0, h - 1023, 256):
            for x in range(0, wd - 1023, 256):
                if ne[y:y + 1024, x:x + 1024].mean() >= 0.9: S[y + 384:y + 640, x + 384:x + 640] = lscore(net, T[y:y + 1024, x:x + 1024])
        np.save(fp, S)
    S = np.load(fp); grp = np.full((h, wd), -1, np.int8); grp[S <= 0] = 0; grp[(S > 0) & (S < 0.10)] = 1; grp[S >= 0.10] = 2
    return dict(D=D, base=base, lab=lab, msk=msk, ne=ne, S=S, grp=grp, origin=(y0, x0), sel=[msk & (grp == 0), msk & (grp == 1), msk & (grp == 2), msk])
