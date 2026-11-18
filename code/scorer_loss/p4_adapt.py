"""Pilot 4: unlabeled-target adaptation prototype. HybridInk trained on Studio scrolls (L3 main_s1200) adapted on Scroll 1 at 9.6 um
(left half of s1_ds4_16pl.npy) with a label-free loss. Only norm affines + the 3D depth-fusion stem are trained.
usage: p4_adapt.py LOSS(d2|ent|none) [--null] [--steps 60] [--lr 1e-3] [--tag X]"""
import sys, json, time, argparse, numpy as np, torch, cv2, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/llm_labels")
import p_common as C, teacher_model
from sklearn.metrics import average_precision_score
ap = argparse.ArgumentParser(); ap.add_argument("loss"); ap.add_argument("--null", action="store_true"); ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--tag", default=""); ap.add_argument("--eval_every", type=int, default=30); a = ap.parse_args()
torch.manual_seed(0); rng = np.random.default_rng(0); O = C.OUT; name = f"p4_{a.loss}{'_null' if a.null else ''}{a.tag}"
HALF = 1536; FWD = list(range(16)) + [15]
ct = np.load(f"{O}/s1_ds4_16pl.npy", mmap_mode="r")[:, :HALF]; L = np.load(f"{O}/s1_ds4_lab.npz"); ink, sup = L["ink"][:, :HALF], L["sup"][:, :HALF]
canon = cv2.resize(cv2.imread(f"{C.R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA)[:, :HALF].astype(np.float32) / 255
ct = np.ascontiguousarray(ct)
if a.null:   # in-plane shuffle of 64 px blocks (same for all planes, labels and reference)
    def shuf(x):
        h, w = x.shape[:2]; b = x.reshape(h // 64, 64, w // 64, 64, *x.shape[2:]).swapaxes(1, 2); s = b.shape; b = b.reshape(s[0] * s[1], *s[2:])
        return b[np.random.default_rng(1).permutation(len(b))].reshape(s).swapaxes(1, 2).reshape(x.shape)
    ct, ink, sup, canon = shuf(ct), shuf(ink), shuf(sup), shuf(canon)
v = torch.from_numpy(np.pad(ct, ((128, 128), (128, 128), (0, 0)), mode="reflect")[:, :, FWD]).cuda().permute(2, 0, 1)   # [17,H+256,W+256] uint8, 128 px reflect pad
V_TRAIN = v
d = torch.load(f"{C.R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt", map_location="cpu", weights_only=True); model = teacher_model.HybridInk(); model.load_state_dict(d["model"]); model = model.cuda().eval()
train_p = []
for n_, p in model.named_parameters():
    ok = n_.startswith("depth_fusion.") or ".norm." in n_; p.requires_grad_(ok)
    if ok: train_p.append(p)
print("trainable params", sum(p.numel() for p in train_p), "of", sum(p.numel() for p in model.parameters()), flush=True)
m012 = C.load_d2("a", (0, 1, 2)); m34 = C.load_d2("a", (3, 4)); mb = C.load_d2("b", (0,))
def band_norm(P, leak=0.05):
    s, _ = torch.sort(P.flatten()); n = len(s); t_lo = s[int(.70 * n):int(.74 * n)].mean(); t_hi = s[int(.93 * n):int(.97 * n)].mean()
    z = (P - t_lo) / (t_hi - t_lo).clamp(min=1e-6); return z.clamp(0, 1) + leak * (z - z.detach())
def fwd(pos, bs=81, v=None):
    v = V_TRAIN if v is None else v; out = []
    for s in range(0, len(pos), bs):
        x = teacher_model.robust_mad(torch.stack([v[:, y:y + 128, x_:x_ + 128] for y, x_ in pos[s:s + bs]]).float()[:, None])
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x)[:, 0].float())
    return torch.cat(out)
w1 = np.hanning(130)[1:-1]; HW = torch.from_numpy(np.outer(w1, w1).astype(np.float32)).cuda()
@torch.no_grad()
def full_map():
    ve = v[:, 64:-64, 64:-64]; n0, n1 = ve.shape[1], ve.shape[2]; pos = [(y, x) for y in range(0, n0 - 127, 64) for x in range(0, n1 - 127, 64)]
    acc = torch.zeros(n0, n1, device="cuda"); ws = torch.zeros(n0, n1, device="cuda"); z = fwd(pos, 96, ve).sigmoid()
    for (y, x), p in zip(pos, z): acc[y:y + 128, x:x + 128] += p * HW; ws[y:y + 128, x:x + 128] += HW
    return (acc / ws.clamp_min(1e-6))[64:-64, 64:-64].cpu().numpy()
FR = [(y, x) for y in range(0, 3072 - 1023, 512) for x in (0, 512)]   # 10 overlapping 1024 px (0.98 cm) frames in the half
idx = np.flatnonzero(sup.ravel()); idx = np.random.default_rng(0).choice(idx, min(len(idx), 400000), replace=False)
def evaluate(tag):
    P = full_map(); fr = [cv2.resize(P[y:y + 1024, x:x + 1024], (192, 192), interpolation=cv2.INTER_AREA) for y, x in FR]
    r = dict(tag=tag, AP=float(average_precision_score(ink.ravel()[idx], P.ravel()[idx])), corr_canon=float(np.corrcoef(P[::4, ::4].ravel(), canon[::4, ::4].ravel())[0, 1]), ink=float((P > .5).mean()), meanP=float(P.mean()),
             d2_f012=float(np.mean([C.d2_hard(m012, f) for f in fr])), d2_f34=float(np.mean([C.d2_hard(m34, f) for f in fr])), d2_armb=float(np.mean([C.d2_hard(mb, f) for f in fr])))
    print(r, flush=True); return r, P
log = []; r0, P0 = evaluate("step0"); log.append(r0); cv2.imwrite(f"{O}/{name}_before.png", (P0[1024:2048, :1024] * 255).astype(np.uint8))
opt = torch.optim.Adam(train_p, lr=a.lr); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
for step in range(1, a.steps + 1 if a.loss != "none" else 1):
    fy = int(rng.integers(0, 3072 - 1024 + 1)); fx = int(rng.integers(0, HALF - 1024 + 1)); ph = rng.integers(0, 128, 2)   # frame origin, random grid phase (seams move every step)
    gy = [fy + 128 - int(ph[0]) + 128 * i for i in range(9)]; gx = [fx + 128 - int(ph[1]) + 128 * i for i in range(9)]   # padded coords, grid covers frame
    pos = [(y, x) for y in gy for x in gx]; z = fwd(pos).view(9, 9, 128, 128).permute(0, 2, 1, 3).reshape(1152, 1152)
    zf = z[int(ph[0]):int(ph[0]) + 1024, int(ph[1]):int(ph[1]) + 1024]; P = zf.sigmoid()
    if a.loss == "d2": loss = -C.d2_logit(m012, band_norm(F.adaptive_avg_pool2d(P[None, None], 192)[0, 0]))
    elif a.loss == "ent": loss = -(P * torch.log(P + 1e-6) + (1 - P) * torch.log(1 - P + 1e-6)).mean()
    opt.zero_grad(); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(train_p, 1.0)); opt.step()
    if step % 5 == 0: print(step, f"loss {float(loss.detach()):+.3f} gnorm {gn:.3f} {time.time()-t0:.0f}s", flush=True)
    if step % a.eval_every == 0 or step == a.steps: r, P1 = evaluate(f"step{step}"); r["train_s"] = time.time() - t0; log.append(r)
if a.loss != "none": cv2.imwrite(f"{O}/{name}_after.png", (P1[1024:2048, :1024] * 255).astype(np.uint8))
json.dump(dict(name=name, args=vars(a), peak_gb=torch.cuda.max_memory_allocated() / 2**30, log=log), open(f"{O}/{name}.json", "w"), indent=1); print("peak GB", torch.cuda.max_memory_allocated() / 2**30)
