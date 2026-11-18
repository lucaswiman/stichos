"""A3 shared: 48 other-scroll frames, ADAPT/HOLD split, public 9um model, e6-style full-frame eval, differentiable frame forward."""
import sys, json, os, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *          # fwd, frame_logits, shuf64, FWD, teacher_model, R, ...
import l3_infer as L3, e6_infer as E6
from l3_score import truth
A3 = f"{R}/outputs/scorer_loss/A3"; L3O = f"{R}/outputs/scoring_eval/L3"; CKPT = E6.CK
SCRATCH = "/tmp/claude-1000/-home-lucaswiman-personal-scrollprize/a6958616-0678-4e14-9e73-9c0207e21910/scratchpad"
FR = json.load(open(f"{L3O}/frames.json")); LAB = np.load(f"{L3O}/frame_lab.npy"); VAL = np.load(f"{L3O}/frame_valid.npy")
SEGS = sorted(set(f["seg"] for f in FR), key=lambda s: [f["seg"] for f in FR].index(s))
SCROLL = ["0814" if "814" in f["seg"] else "0841" if "841" in f["seg"] else "0009B" for f in FR]
IDX = [sum(1 for g in FR[:i] if g["seg"] == f["seg"]) for i, f in enumerate(FR)]
ADAPT = [i for i in range(48) if IDX[i] % 2 == 0]; HOLD = [i for i in range(48) if IDX[i] % 2 == 1]
def regions():
    p = f"{SCRATCH}/regs.npy"
    if os.path.exists(p): return np.load(p, mmap_mode="r")
    r = np.stack(L3.regions()); np.save(p, r); return r
def load_public():
    d = torch.load(CKPT, map_location="cpu", weights_only=True); m = teacher_model.HybridInk(); m.load_state_dict(d["model"]); m = m.cuda().eval(); tp = []
    for n_, p in m.named_parameters():
        ok = n_.startswith("depth_fusion.") or ".norm." in n_; p.requires_grad_(ok)
        if ok: tp.append((n_, p))
    return m, tp
def shuf_region(reg, seed): return shuf64(np.ascontiguousarray(reg), seed)   # 1152 = 18 blocks
def train_vol(reg):   # (1152,1152,16) -> [17,1408,1408] uint8 on GPU (reflect pad 128)
    return torch.from_numpy(np.pad(np.asarray(reg), ((128, 128), (128, 128), (0, 0)), mode="reflect")[:, :, FWD]).cuda().permute(2, 0, 1).contiguous()
def eval_maps(model, regs):
    c = E6.parse("base"); return np.stack([E6.predict(model, np.asarray(r), c) for r in regs])
def metrics(P):
    ap = np.array([truth(P[i].astype(np.float32), LAB[i])["ap"] for i in range(48)]); return ap
