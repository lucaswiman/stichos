"""S1.6 library: differentiable depth-offset sampling, tile ink model, differentiable scorers, truth axes, overlapped eval."""
import sys, time, json, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/villa/ink-detection/optimized_inference")
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/joint_unroll")
from model_resnet3d_3d_decoder import load_model
import common as C
from torchvision.ops import roi_align
import msdet
dev = C.dev
R0 = (7680, 1536, 2048)   # local row, col, size
T = 256; NZ = 62; Z0 = 23; CS = 64   # control spacing

def load_volume(y0, x0, sz):
    v = np.load(C.VOL, mmap_mode="r"); return torch.from_numpy(np.ascontiguousarray(v[:, y0:y0 + sz, x0:x0 + sz])).to(dev)  # uint8 (109,sz,sz)

def smooth_field(sz, amp=12.0, wavelength=1500.0, seed=0):
    rng = np.random.default_rng(seed); yy, xx = np.meshgrid(np.arange(sz), np.arange(sz), indexing="ij"); f = np.zeros((sz, sz))
    for _ in range(3):
        th = rng.uniform(0, 2 * np.pi); ph = rng.uniform(0, 2 * np.pi); k = 2 * np.pi / wavelength
        f += np.cos(k * (np.cos(th) * xx + np.sin(th) * yy) + ph)
    return (f / np.abs(f).max() * amp).astype(np.float32)

def d_from_ctrl(ctrl, sz):   # ctrl (1,1,n,n) raw -> bounded offset field (sz,sz), layers
    up = F.interpolate(ctrl, size=(sz, sz), mode="bilinear", align_corners=True)[0, 0]
    return 22.0 * torch.tanh(up / 22.0)
def raw_from_d(d, n):   # inverse for init: d (sz,sz) numpy -> ctrl raw (1,1,n,n)
    t = torch.from_numpy(d)[None, None].float(); c = F.interpolate(t, size=(n, n), mode="bilinear", align_corners=True).clamp(-21.5, 21.5)
    return (22.0 * torch.atanh(c / 22.0)).to(dev)

def tile_input(vol, d, y, x):
    """vol uint8 (109,H,W) gpu; d (H,W) offsets in layers; -> (62,256,256) float in [0,1], differentiable wrt d (linear interp along depth)."""
    Vt = vol[:, y:y + T, x:x + T].float(); dt = d[y:y + T, x:x + T]
    zf = Z0 + torch.arange(NZ, device=dev, dtype=torch.float32).view(NZ, 1, 1) + dt[None]
    z0 = zf.detach().floor().clamp(0, 107); w = zf - z0
    z0 = z0.long(); a = Vt.gather(0, z0); b = Vt.gather(0, z0 + 1)
    return ((1 - w) * a + w * b).clamp(0, 200) / 200.0

class Ink:
    def __init__(self):
        m = load_model(C.CKPT, dev, num_frames=NZ); self.net = m.model.eval()
        for p in self.net.parameters(): p.requires_grad_(False)
    def __call__(self, x):   # x (B,62,256,256) -> (B,256,256) sigmoid probability
        with torch.autocast("cuda", dtype=torch.float16): o = self.net(x.unsqueeze(1))
        return F.interpolate(torch.sigmoid(o.float()), size=(T, T), mode="bilinear", align_corners=False)[:, 0]

# ------------------------------------------------------------------ differentiable scorers
def soft_norm(Pw, leak=0.05):
    """hs_core.rank_maps soft map S = clip((v-t28)/(t05-t28),0,1) with detached quantile thresholds + straight-through leak."""
    v = Pw.detach().flatten(); t28 = torch.quantile(v, 0.72); t05 = torch.quantile(v, 0.95)
    z = (Pw - t28) / (t05 - t28).clamp(min=1e-6)
    return z.clamp(0, 1) + leak * (z - z.detach())

class LetterLoss:
    def __init__(self, n, mults=(0.6, 0.8, 1.05), stride_frac=0.15, topk=5):
        self.E, _, self.FL = C.letter_ens(); self.topk = topk
        self.win = msdet.windows(n, n, np.ones((n, n), bool), 64, mults, stride_frac)
        w = self.win; self.boxes = torch.from_numpy(np.stack([w[:, 0] - w[:, 2] / 2, w[:, 1] - w[:, 2] / 2, w[:, 0] + w[:, 2] / 2, w[:, 1] + w[:, 2] / 2], 1)).to(dev)
    def probs(self, x):
        def one(x):
            out = []
            for m, c in zip(self.E.models, self.E.center):
                xx = x * self.E.cw if c else x
                xx = ((xx.repeat(1, 3, 1, 1) - 0.45) / 0.25).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16): out.append(F.softmax(m(xx).float(), 1))
            return torch.stack(out).mean(0)
        return 0.5 * (one(x) + one(x.flip(3)))
    def conf(self, S):   # S (n,n) -> per-window max non-noise class prob
        crops = roi_align(S[None, None], [self.boxes], output_size=128, spatial_scale=1.0, sampling_ratio=2, aligned=True)
        p = self.probs(crops); return p[:, :self.E.NOISE].max(1).values
    def score(self, S): return self.conf(S).topk(min(self.topk, len(self.boxes))).values.mean()

class D2Loss:
    def __init__(self, folds=(0, 1, 2)): self.ms = C.d2_models(); self.folds = folds
    def logit(self, S, folds=None):
        x = F.interpolate(S[None, None], size=(192, 192), mode="bilinear", align_corners=False); l = 0; n = 0
        for f in (folds or self.folds):
            for k in range(4):
                for fl in (False, True):
                    v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l = l + self.ms[f](v)[0, 0]; n += 1
        return l / n

def work_map(P, n):   # P (H,W) tensor -> (n,n)
    return F.adaptive_avg_pool2d(P[None, None], n)[0, 0]

# ------------------------------------------------------------------ truth axes
class Truth:
    def __init__(self, y0, x0, sz, perm=None):
        import zarr
        R = C.R; yy, xx = C.Y0 + y0, C.X0 + x0
        self.lab = zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr", mode="r")["0"][yy:yy + sz, xx:xx + sz] > 127
        self.sup = zarr.open_group(f"{R}/data/T1_labels/supervision.zarr", mode="r")["0"][yy:yy + sz, xx:xx + sz] > 127
        i3 = np.load(f"{R}/outputs/scoring_eval/T1/ink3d_L0.npy"); i3c = i3[C.Y0 // 4:C.Y0 // 4 + C.N // 4, C.X0 // 4:C.X0 // 4 + C.N // 4].astype(np.float32)
        valid = cv2.blur((i3c > 0).astype(np.float32), (33, 33)) > 0.3
        s4 = sz // 4; self.i3 = i3c[y0 // 4:y0 // 4 + s4, x0 // 4:x0 // 4 + s4]; self.valid = valid[y0 // 4:y0 // 4 + s4, x0 // 4:x0 // 4 + s4]
        if perm is not None:   # permute cells identically with the shuffled volume
            self.lab, self.sup = [cell_permute(a, perm, sz) for a in (self.lab, self.sup)]
            self.i3, self.valid = [cell_permute(a, perm, s4) for a in (self.i3, self.valid)]
    def metrics(self, P):   # P (sz,sz) float numpy
        from sklearn.metrics import average_precision_score
        rs = np.random.default_rng(0); idx = np.flatnonzero(self.sup.ravel()); idx = rs.choice(idx, min(len(idx), 1_500_000), replace=False)
        ap = average_precision_score(self.lab.ravel()[idx], P.ravel()[idx])
        p4 = cv2.resize(P, (self.i3.shape[1], self.i3.shape[0]), interpolation=cv2.INTER_AREA)
        r = float(np.corrcoef(self.i3[self.valid], p4[self.valid])[0, 1]) if self.valid.sum() > 100 else float("nan")
        return dict(AP=float(ap), r_ink3d=r, sup_frac=float(self.sup.mean()))

def cell_perm(sz, seed=0, cell=T):
    n = sz // cell; rng = np.random.default_rng(seed); return rng.permutation(n * n).reshape(n, n)
def cell_permute(a, perm, sz):
    n = perm.shape[0]; c = sz // n; out = np.empty_like(a)
    for i in range(n):
        for j in range(n):
            s = perm[i, j]; si, sj = divmod(int(s), n); out[i * c:(i + 1) * c, j * c:(j + 1) * c] = a[si * c:(si + 1) * c, sj * c:(sj + 1) * c]
    return out
def permute_volume(vol, perm):
    n = perm.shape[0]; c = vol.shape[-1] // n; out = torch.empty_like(vol)
    for i in range(n):
        for j in range(n):
            si, sj = divmod(int(perm[i, j]), n); out[:, i * c:(i + 1) * c, j * c:(j + 1) * c] = vol[:, si * c:(si + 1) * c, sj * c:(sj + 1) * c]
    return out

# ------------------------------------------------------------------ overlapped (seamless) evaluation inference
@torch.no_grad()
def infer_overlap(ink, vol, d, stride=128, bs=4):
    H = vol.shape[-1]; pos = [(y, x) for y in range(0, H - T + 1, stride) for x in range(0, H - T + 1, stride)]
    if (H - T) % stride: pos = [(y, x) for y in sorted(set(list(range(0, H - T + 1, stride)) + [H - T])) for x in sorted(set(list(range(0, H - T + 1, stride)) + [H - T]))]
    acc = torch.zeros(H, H, device=dev); cnt = torch.zeros(H, H, device=dev)
    hw = torch.from_numpy(np.outer(np.hanning(T), np.hanning(T)).astype(np.float32) + 1e-3).to(dev)
    for i in range(0, len(pos), bs):
        b = pos[i:i + bs]; x = torch.stack([tile_input(vol, d, y, x_) for y, x_ in b]); p = ink(x)
        for k, (y, x_) in enumerate(b): acc[y:y + T, x_:x_ + T] += p[k] * hw; cnt[y:y + T, x_:x_ + T] += hw
    return acc / cnt

def region_metrics(P, truth, d2, ll, d2_np_models):
    """P (sz,sz) float tensor/array (full-res map). Non-differentiable, consistent with the E3 scoring pipeline on the 94 px work map."""
    from e3_score import full_sig
    from hs_core import rank_maps
    Pn = P.cpu().numpy() if torch.is_tensor(P) else P; sz = Pn.shape[0]; n = int(round(sz * C.SC))
    Pw = cv2.resize(Pn, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = dict(**truth.metrics(Pn), ink=float((Pn > 0.5).mean()))
    S = C.E.rank_maps_eq(Pw, np.ones(Pw.shape, bool))[1]
    out["D2_f012"] = C.d2_logit_np(d2_np_models, S, (0, 1, 2)); out["D2_f34"] = C.d2_logit_np(d2_np_models, S, (3, 4)); out["D2_all"] = C.d2_logit_np(d2_np_models, S)
    out["B2"] = full_sig(Pw, np.ones(Pw.shape, bool), False, 0.0)["B2"]
    out["T10"] = C.letter_t10(Pw, [(0, 0, n)])[0]
    with torch.no_grad():
        Sg = soft_norm(torch.from_numpy(Pw).to(dev)); out["letter_topk"] = float(ll.score(Sg)); out["D2_surr_f012"] = float(d2.logit(Sg))
    return out
