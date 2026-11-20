"""A2 shared: volume/labels/model loading, tiled forward, whole-crop map."""
import sys, json, numpy as np, cv2, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/llm_labels"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from d3_common import *
import teacher_model
PILOT = f"{OUT}/pilot"; A2 = f"{OUT}/A2"; HALF = 1536; FWD = list(range(16)) + [15]
import os
REG = os.environ.get("A2_REGION", "")       # e.g. A2_REGION=r2: a second Scroll 1 region (data in pilot_r2/, results in A2_r2/); see r2_make.py
if REG: PILOT = f"{OUT}/pilot_{REG}"; A2 = f"{OUT}/A2_{REG}"
CTF = os.environ.get("A2_CTF", "")       # e.g. A2_CTF=high8: every run reads CT with everything coarser than ~0.08 mm removed (ct_prefilter_lib); results in A2[_r2]_high8/
if CTF: A2 = A2 + "_" + CTF

def shuf64(x, seed=1):   # in-plane shuffle of 64 px blocks (as p4_adapt.shuf)
    h, w = x.shape[:2]; b = x.reshape(h // 64, 64, w // 64, 64, *x.shape[2:]).swapaxes(1, 2); s = b.shape; b = b.reshape(s[0] * s[1], *s[2:])
    return b[np.random.default_rng(seed).permutation(len(b))].reshape(s).swapaxes(1, 2).reshape(x.shape)

def load_data(null=False):
    ct = np.load(f"{PILOT}/s1_ds4_16pl.npy", mmap_mode="r"); L = np.load(f"{PILOT}/s1_ds4_lab.npz"); ink, sup = L["ink"], L["sup"]
    if CTF:
        fp = f"{PILOT}/s1_ds4_16pl_{CTF}.npy"
        if not os.path.exists(fp):
            import ct_prefilter_lib as PF; np.save(fp + ".tmp.npy", PF.filt_ct(np.ascontiguousarray(ct), CTF)); os.replace(fp + ".tmp.npy", fp)
        ct = np.load(fp, mmap_mode="r")
    if REG: canon = np.load(f"{PILOT}/canon.npy").astype(np.float32); pub = np.load(f"{PILOT}/pub.npy").astype(np.float32)
    else:
        canon = cv2.resize(cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        pub = np.load(f"{PILOT}/p3_map_villa9_fwd.npy").astype(np.float32)
    return np.ascontiguousarray(ct), ink, sup, canon, pub

def to_vol(ct):   # (h,w,16) uint8 -> [17,h+256,w+256] uint8 on GPU, 128 px reflect pad
    return torch.from_numpy(np.pad(ct, ((128, 128), (128, 128), (0, 0)), mode="reflect")[:, :, FWD]).cuda().permute(2, 0, 1).contiguous()

ALLW = os.environ.get("A2_ALLW", "") == "1"   # A2_ALLW=1: adapt ALL 34.5M weights instead of the first layer + norms (capacity test, 2026-11-19)
def load_model(ckpt=None, train=True):   # env A2_CKPT: another starting model (e.g. per-scroll first layers, l3_train_stems.py)
    d = torch.load(os.environ.get("A2_CKPT", f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt"), map_location="cpu", weights_only=True); m = teacher_model.HybridInk(); m.load_state_dict(d["model"]); m = m.cuda().eval()
    tp = []
    for n_, p in m.named_parameters():
        ok = n_.startswith("depth_fusion.") or ".norm." in n_ or ALLW; p.requires_grad_(ok and train)
        if ok: tp.append((n_, p))
    if ckpt is not None:
        sd = torch.load(ckpt, map_location="cuda"); 
        for n_, p in tp: p.data.copy_(sd[n_])
    return m, tp

def fwd(model, v, pos, bs=81, grad=True):
    out = []
    for s in range(0, len(pos), bs):
        x = teacher_model.robust_mad(torch.stack([v[:, y:y + 128, x_:x_ + 128] for y, x_ in pos[s:s + bs]]).float()[:, None])
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x)[:, 0].float())
    return torch.cat(out)

_w = np.hanning(130)[1:-1]; HW = torch.from_numpy(np.outer(_w, _w).astype(np.float32)).cuda()
@torch.no_grad()
def full_map(model, v, return_logit=False):
    """whole map from padded volume v (stride 64, Hann). returns P (and logits) of the unpadded area."""
    ve = v[:, 64:-64, 64:-64]; n0, n1 = ve.shape[1], ve.shape[2]; pos = [(y, x) for y in range(0, n0 - 127, 64) for x in range(0, n1 - 127, 64)]
    acc = torch.zeros(n0, n1, device="cuda"); ws = torch.zeros(n0, n1, device="cuda"); acl = torch.zeros(n0, n1, device="cuda"); z = fwd(model, ve, pos, 96, False)
    for (y, x), zz in zip(pos, z): acc[y:y + 128, x:x + 128] += zz.sigmoid() * HW; ws[y:y + 128, x:x + 128] += HW; acl[y:y + 128, x:x + 128] += zz * HW
    P = (acc / ws.clamp_min(1e-6))[64:-64, 64:-64].cpu().numpy()
    return (P, (acl / ws.clamp_min(1e-6))[64:-64, 64:-64].cpu().numpy()) if return_logit else P

def frame_plan(rng):
    fy = int(rng.integers(0, 3072 - 1024 + 1)); fx = int(rng.integers(0, HALF - 1024 + 1)); ph = rng.integers(0, 128, 2); return fy, fx, ph

def frame_logits(model, v, fy, fx, ph, rot=0, flip=False):
    """logit map of the 1024 px frame at (fy,fx) in the (unpadded) crop; crops tiled with grid phase ph; optional input rotation/flip (undone on the output)."""
    y0 = fy + 128 - int(ph[0]); x0 = fx + 128 - int(ph[1]); reg = v[:, y0:y0 + 1152, x0:x0 + 1152]
    if flip: reg = reg.flip(2)
    if rot: reg = torch.rot90(reg, rot, (1, 2))
    pos = [(y, x) for y in range(0, 1152, 128) for x in range(0, 1152, 128)]; z = fwd(model, reg, pos).view(9, 9, 128, 128).permute(0, 2, 1, 3).reshape(1152, 1152)
    if rot: z = torch.rot90(z, -rot, (0, 1))
    if flip: z = z.flip(1)
    return z[int(ph[0]):int(ph[0]) + 1024, int(ph[1]):int(ph[1]) + 1024]
