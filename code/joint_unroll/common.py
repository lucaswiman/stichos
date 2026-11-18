"""Shared helpers for the joint-unroll Stage 1 experiments (read-only reuse of scoring_eval / hs_v2 code)."""
import sys, os, glob, json, numpy as np, cv2, torch, torch.nn as nn, torchvision
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/scoring_eval", "code/hs_v2", "code/handwriting_score"): sys.path.insert(0, f"{R}/{p}")
import e1_core as E
from e3_score import boxes, full_sig, SC, load_work
Y0, X0, N = 3584, 14336, 12288
BASE = f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png"
VOL = f"{R}/data/crop_20230702185753_big/vol_y3584_x14336_12288.npy"
CKPT = f"{R}/data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt"
OUT = f"{R}/outputs/joint_unroll"; S1 = f"{OUT}/S1"; S16 = f"{OUT}/S1_6"
os.makedirs(S1, exist_ok=True); os.makedirs(S16, exist_ok=True)
dev = torch.device("cuda")
W_ = (6144, 12288, 1024, 7168)   # rows r0:r1, cols c0:c1 (local)
W4_ = (6144, 10240, 1024, 5120)
_off = None
def official_full():
    import tifffile, zarr
    global _off
    if _off is None:
        z = zarr.open(tifffile.imread(glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0], aszarr=True), mode="r")
        _off = z if hasattr(z, "shape") else z["0"]
    return _off
def d2_models():
    ms = []
    for f in range(5):
        m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1)
        m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt")); ms.append(m.to(dev).eval())
        for p in m.parameters(): p.requires_grad_(False)
    return ms
@torch.no_grad()
def d2_logit_np(ms, S, folds=(0, 1, 2, 3, 4)):
    """S: rank-normalised frame (h,w) float32 -> mean logit over folds x 8 views (as e3_d2.py)."""
    x = torch.from_numpy(cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR))[None, None].to(dev); l = 0; n = 0
    for f in folds:
        for k in range(4):
            for fl in (False, True):
                v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l += ms[f](v)[0, 0].item(); n += 1
    return l / n
def d2_frame_scores(ms, P, boxes_, folds=(0, 1, 2, 3, 4)):
    """blur-0 D2 logits for work-map frames P (float 0..1)."""
    out = []
    for y, x, s in boxes_:
        f = np.ascontiguousarray(P[y:y + s, x:x + s]); out.append(d2_logit_np(ms, E.rank_maps_eq(f, np.ones(f.shape, bool))[1], folds))
    return np.array(out)
_ens = None
def letter_ens():
    global _ens
    if _ens is None:
        import msdet
        FL = [m for m in ["FA_plain", "FB_curriculum", "FC_realbg", "FF_curriculum_center", "FK_center_shuf", "FL_realbg_shuf"] if os.path.exists(msdet.run_path(m))]
        _ens = (msdet.Ens(FL, flip=True), {"FLIP6": list(range(len(FL)))}, FL)
    return _ens
def letter_t10(P, boxes_):
    import msdet; from hs_core import rank_maps
    E_, sub, _ = letter_ens(); out = []
    for y, x, s in boxes_:
        f = np.ascontiguousarray(P[y:y + s, x:x + s]); M = np.ones(f.shape, bool)
        S = rank_maps(f.astype(np.float32), M)[1]
        out.append(msdet.detect(E_, S, M, 64, sub, mirror=0)["FLIP6"]["T10"])
    return np.array(out)
def gpu_free_gb():
    f, t = torch.cuda.mem_get_info(); return f / 2**30
