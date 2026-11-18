"""A1: top-10 letter confidence from the ResNet-18 letter classifier (copied preprocessing/model def from code/greek_htr/train.py; not imported)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from torchvision.ops import roi_align
from hs_core import H

NOISE = 24
class Letter:
    def __init__(self, ckpt, dev="cuda"):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert ck["arch"] == "resnet18"
        m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, 25)
        m.load_state_dict(ck["model"]); self.m = m.to(dev).eval().to(memory_format=torch.channels_last)
        self.dev = dev; self.letters = ck["letters"]; self.variant = ck["variant"]
    @staticmethod
    def prep(x):                      # copy of train.py::prep for variants plain/curriculum/realbg/physics (no unet/center/shape)
        x = x.repeat(1, 3, 1, 1)
        return (x - 0.45) / 0.25
    @torch.no_grad()
    def probs(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return F.softmax(self.m(self.prep(x).contiguous(memory_format=torch.channels_last)).float(), 1)

SCALES = (1.0, 1.25, 1.6)
def windows(h, w, M):
    """list of (cx, cy, side) for valid windows in a (h,w) frame; windows with <50% valid pixels are skipped."""
    ii = np.pad(np.cumsum(np.cumsum(M.astype(np.float64), 0), 1), ((1, 0), (1, 0)))
    out = []
    for c in SCALES:
        s = int(round(c * H)); st = H // 4
        for y in range(0, h - s + 1, st):
            for x in range(0, w - s + 1, st):
                v = ii[y+s, x+s] - ii[y, x+s] - ii[y+s, x] + ii[y, x]
                if v >= 0.5 * s * s: out.append((x + s / 2, y + s / 2, s))
    return np.array(out, np.float32)

def detect(net, Sm, M, thetas=(0, 90, 180, 270), bs=2048, inp=None):
    """Sm: float32 (h,w) map in [0,1], invalid pixels already 0. returns {theta: dict(conf, cls, T10, n50)}"""
    res = {}
    for th in thetas:
        k = th // 90
        S_ = np.rot90(Sm, k).copy(); M_ = np.rot90(M, k).copy()
        win = windows(*S_.shape, M_)
        t = torch.from_numpy(S_)[None, None].to(net.dev)
        boxes = torch.from_numpy(np.stack([win[:, 0] - win[:, 2] / 2, win[:, 1] - win[:, 2] / 2, win[:, 0] + win[:, 2] / 2, win[:, 1] + win[:, 2] / 2], 1)).to(net.dev)
        P = []
        for i in range(0, len(boxes), bs):
            b = boxes[i:i+bs]
            crops = roi_align(t, [b], output_size=128, spatial_scale=1.0, sampling_ratio=2, aligned=True)
            P.append(net.probs(crops))
        P = torch.cat(P).cpu().numpy()
        conf = P[:, :24].max(1); cls = P[:, :24].argmax(1)
        keep = conf >= 0.3; idx = np.nonzero(keep)[0]; idx = idx[np.argsort(-conf[idx])]
        kept = []
        for i in idx:
            if all((win[i, 0] - win[j, 0]) ** 2 + (win[i, 1] - win[j, 1]) ** 2 >= (0.6 * H) ** 2 for j in kept): kept.append(i)
        kc = np.array([conf[i] for i in kept])
        T10 = float(np.pad(kc[:10], (0, max(0, 10 - len(kc)))).mean()) if len(kc) else 0.0
        res[th] = dict(T10=T10, n50=int((kc >= 0.5).sum()), n=len(kept), nwin=len(win))
    return res
