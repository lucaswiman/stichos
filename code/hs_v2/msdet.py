"""Multi-scale, ensemble letter detector (hs_v2).

- Ens: loads several greek_htr-style checkpoints (resnet18; prep copied from greek_htr/train.py incl. --center) and
  returns per-model softmax so several ensembles (subsets of members) can be scored from one forward pass.
- detect(): sliding windows whose letter height spans mults * H_nom (default 0.6..2.5x), window side = 1.5 x letter
  height (same convention as eval_data.py crops), stride = stride_frac * side, cross-scale greedy NMS.
  mirror=1 flips the image along x (handedness hypothesis); theta rotates by multiples of 90 deg.
  Returns, per ensemble subset, the kept detections and T10 (mean of top-10 kept confidences, zero padded),
  plus asymmetric-class evidence for the handedness test.
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from torchvision.ops import roi_align

P = "/home/lucaswiman/personal/scrollprize"
S = 128
ASYM = set("ΡΕϹΝΚΓΒΖ")
MULTS = (0.6, 0.8, 1.05, 1.4, 1.85, 2.5)
OLD = ["A_plain", "B_curriculum", "C_realbg", "F_curriculum_center"]
NEW = ["I_realbg_hn", "J_center_hn"]
def run_path(r):
    import os
    old = f"{P}/outputs/greek_htr/runs/{r}/model.pt"
    return old if os.path.exists(old) else f"{P}/outputs/hs_v2/runs/{r}/model.pt"

_yy, _xx = np.meshgrid(np.arange(S) - S / 2 + 0.5, np.arange(S) - S / 2 + 0.5, indexing="ij")
CW = torch.from_numpy((0.2 + 0.8 * np.exp(-(_xx ** 2 + _yy ** 2) / (2 * (0.28 * S) ** 2))).astype(np.float32)).view(1, 1, S, S)

class Ens:
    def __init__(self, runs, dev="cuda", flip=False):
        """flip=True: mirror-invariant scoring, probs averaged over the crop and its left-right mirror."""
        self.runs = list(runs); self.models = []; self.center = []; self.dev = dev; self.flip = flip
        for r in self.runs:
            ck = torch.load(run_path(r), map_location="cpu", weights_only=False)
            assert ck["arch"] == "resnet18" and ck["variant"] in ("plain", "curriculum", "realbg", "physics"), (r, ck["variant"])
            m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, len(ck["letters"]))
            m.load_state_dict(ck["model"]); self.models.append(m.to(dev).eval().to(memory_format=torch.channels_last))
            self.center.append(bool(ck.get("args", {}).get("center", 0)))
            self.letters = [str(l) for l in ck["letters"]]
        self.NOISE = len(self.letters) - 1
        self.asym_idx = np.array([self.letters.index(c) for c in ASYM])
        self.cw = CW.to(dev)

    @torch.no_grad()
    def probs(self, x):
        """x (B,1,128,128) in [0,1] -> (n_models, B, 25)"""
        if self.flip:
            self.flip = False
            try: return 0.5 * (self.probs(x) + self.probs(x.flip(3)))
            finally: self.flip = True
        out = []
        for m, c in zip(self.models, self.center):
            xx = x * self.cw if c else x
            xx = ((xx.repeat(1, 3, 1, 1) - 0.45) / 0.25).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(F.softmax(m(xx).float(), 1))
        return torch.stack(out)

    def index(self, names):
        return [self.runs.index(n) for n in names]


def windows(h, w, M, H, mults=MULTS, stride_frac=0.33, min_valid=0.5):
    """(cx, cy, side) windows; centre must lie inside the frame; >= min_valid of the window must be valid frame pixels."""
    Mp = np.pad(M.astype(np.float64), 1)
    ii = np.pad(np.cumsum(np.cumsum(M.astype(np.float64), 0), 1), ((1, 0), (1, 0)))
    def vsum(x0, y0, x1, y1):
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0: return 0.0
        return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    out = []
    for c in mults:
        s = 1.5 * c * H; st = max(2.0, stride_frac * s)
        # grid of centres, symmetric in the frame
        nx = max(1, int(math.floor((w - min(s, w)) / st)) + 1); ny = max(1, int(math.floor((h - min(s, h)) / st)) + 1)
        xs = (w - (nx - 1) * st) / 2 + st * np.arange(nx); ys = (h - (ny - 1) * st) / 2 + st * np.arange(ny)
        for cy in ys:
            for cx in xs:
                v = vsum(int(cx - s / 2), int(cy - s / 2), int(math.ceil(cx + s / 2)), int(math.ceil(cy + s / 2)))
                if v >= min_valid * s * s: out.append((cx, cy, s))
    return np.array(out, np.float32).reshape(-1, 3)


def nms(win, conf, thr=0.3, iou_thr=0.25):
    idx = np.nonzero(conf >= thr)[0]; idx = idx[np.argsort(-conf[idx])]; kept = []
    for i in idx:
        ok = True
        for j in kept:
            si, sj = win[i, 2], win[j, 2]
            d = math.hypot(win[i, 0] - win[j, 0], win[i, 1] - win[j, 1])
            if d < 0.5 * min(si, sj) / 1.5: ok = False; break       # centres closer than half a (smaller) letter height
            ix = max(0, min(win[i, 0] + si / 2, win[j, 0] + sj / 2) - max(win[i, 0] - si / 2, win[j, 0] - sj / 2))
            iy = max(0, min(win[i, 1] + si / 2, win[j, 1] + sj / 2) - max(win[i, 1] - si / 2, win[j, 1] - sj / 2))
            I = ix * iy
            if I / (si * si + sj * sj - I) > iou_thr: ok = False; break
        if ok: kept.append(i)
    return kept


@torch.no_grad()
def window_probs(ens, img, win, bs=1024):
    t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None].to(ens.dev)
    boxes = torch.from_numpy(np.stack([win[:, 0] - win[:, 2] / 2, win[:, 1] - win[:, 2] / 2, win[:, 0] + win[:, 2] / 2, win[:, 1] + win[:, 2] / 2], 1)).to(ens.dev)
    P_ = []
    for i in range(0, len(boxes), bs):
        crops = roi_align(t, [boxes[i:i + bs]], output_size=S, spatial_scale=1.0, sampling_ratio=2, aligned=True)
        P_.append(ens.probs(crops))
    return torch.cat(P_, 1).cpu().numpy() if P_ else np.zeros((len(ens.models), 0, len(ens.letters)), np.float32)


def summarize(ens, win, Pm, subsets, thr=0.3, topk=10):
    """Pm (n_models, n_win, 25) -> {subset: dict(T10, n50, dets, asym)}"""
    res = {}
    for name, members in subsets.items():
        p = Pm[members].mean(0) if Pm.shape[1] else np.zeros((0, len(ens.letters)))
        conf = p[:, :ens.NOISE].max(1) if len(p) else np.zeros(0); cls = p[:, :ens.NOISE].argmax(1) if len(p) else np.zeros(0, int)
        kept = nms(win, conf, thr)
        kc = conf[kept]
        T10 = float(np.pad(kc[:topk], (0, max(0, topk - len(kc)))).mean()) if len(kc) else 0.0
        asym_mass = float(p[kept][:, ens.asym_idx].sum()) if len(kept) else 0.0   # summed asym-class prob over kept dets
        dets = [dict(cx=float(win[i, 0]), cy=float(win[i, 1]), side=float(win[i, 2]), letter=ens.letters[cls[i]], p=float(conf[i])) for i in kept]
        res[name] = dict(T10=T10, n50=int((kc >= 0.5).sum()), n=len(kept), asym_mass=asym_mass,
                         asym_n50=int(sum(1 for i in kept if conf[i] >= 0.5 and cls[i] in ens.asym_idx)), dets=dets)
    return res


def detect(ens, img, M, H, subsets, mirror=0, theta=0, mults=MULTS, stride_frac=0.33, thr=0.3, return_raw=False):
    """img (h,w) [0,1] white ink with invalid = 0; M valid mask. Detections are reported in the TRANSFORMED frame."""
    k = theta // 90
    I = np.rot90(img, k); Mv = np.rot90(M, k)
    if mirror: I = I[:, ::-1]; Mv = Mv[:, ::-1]
    I = np.ascontiguousarray(I); Mv = np.ascontiguousarray(Mv)
    win = windows(*I.shape, Mv, H, mults, stride_frac)
    Pm = window_probs(ens, I, win)
    res = summarize(ens, win, Pm, subsets, thr)
    if return_raw: return res, win, Pm
    return res
