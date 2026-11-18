"""S1.6 one condition: python -I s16_run.py LOSS(A|B|C) COND(real0|realinj|null) [--minutes M] [--K 6] [--lr 2] [--smoke]
Block-coordinate gradient optimisation of a smooth depth-offset field through the frozen ink model + a legibility/letter loss."""
import sys, os, time, json, argparse, numpy as np, cv2, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/joint_unroll")
import s16_lib as L
C = L.C; dev = L.dev
ap = argparse.ArgumentParser(); ap.add_argument("loss"); ap.add_argument("cond"); ap.add_argument("--minutes", type=float, default=22); ap.add_argument("--K", type=int, default=8)
ap.add_argument("--lr", type=float, default=1.5); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--stride", type=int, default=128); ap.add_argument("--tag", default="")
ap.add_argument("--ref0", type=float, default=1e-9); ap.add_argument("--task_scale", type=float, default=1.0); ap.add_argument("--lam_s", type=float, default=None); ap.add_argument("--lam_d", type=float, default=None)
a = ap.parse_args()
LAM = {"A": (0.01, 2e-4), "B": (0.2, 0.01), "C": (0.01, 2e-4)}
lam_s, lam_d = LAM[a.loss]
if a.lam_s is not None: lam_s = a.lam_s
if a.lam_d is not None: lam_d = a.lam_d
y0, x0, sz = L.R0 if not a.smoke else (7680, 1536, 1024)
name = f"{a.loss}_{a.cond}{a.tag}" + ("_smoke" if a.smoke else ""); O = C.S16; os.makedirs(O, exist_ok=True)
torch.manual_seed(0); np.random.seed(0)
print("free GPU GB", C.gpu_free_gb(), flush=True)
vol = L.load_volume(y0, x0, sz); perm = None
if a.cond == "null": perm = L.cell_perm(sz, seed=1); vol = L.permute_volume(vol, perm)
truth = L.Truth(y0, x0, sz, perm)
ink = L.Ink(); n = int(round(sz * C.SC)); ll = L.LetterLoss(n); d2 = L.D2Loss((0, 1, 2)); d2np = d2.ms
nc = sz // L.CS + 1
inj = L.smooth_field(sz, 12.0, 1500.0, seed=0) if a.cond == "realinj" else np.zeros((sz, sz), np.float32)
ctrl = L.raw_from_d(inj, nc).clone().requires_grad_(True)
d_start = L.d_from_ctrl(ctrl, sz).detach()
def save_png(P, fn): cv2.imwrite(fn, (np.clip(P.cpu().numpy() if torch.is_tensor(P) else P, 0, 1) * 255).astype(np.uint8))
# ---- before
bf = f"{O}/before_{a.cond}{'_smoke' if a.smoke else ''}.npz"
if os.path.exists(bf): z = np.load(bf, allow_pickle=True); Pb = z["P"]; mb = json.loads(str(z["m"]))
else:
    t0 = time.time(); Pb = L.infer_overlap(ink, vol, d_start, a.stride).cpu().numpy(); mb = L.region_metrics(Pb, truth, d2, ll, d2np)
    np.savez(bf, P=Pb, m=json.dumps(mb)); print("before eval", round(time.time() - t0), "s", mb, flush=True)
save_png(Pb, f"{O}/map_before_{a.cond}{'_smoke' if a.smoke else ''}.png")
# ---- initial cache: overlapped tiles (stride 128, Hann-blended, as the eval map)
TS = 128
pos = [(y, x) for y in range(0, sz - L.T + 1, TS) for x in range(0, sz - L.T + 1, TS)]
hw = torch.from_numpy(np.outer(np.hanning(L.T), np.hanning(L.T)).astype(np.float32) + 1e-3).to(dev)
cache = torch.zeros(len(pos), L.T, L.T, device=dev, dtype=torch.float16); cnt = torch.zeros(sz, sz, device=dev); acc_c = torch.zeros(sz, sz, device=dev)
with torch.no_grad():
    for i in range(0, len(pos), 4):
        b = pos[i:i + 4]; o = ink(torch.stack([L.tile_input(vol, d_start, y, x) for y, x in b]))
        for k, (y, x) in enumerate(b):
            cache[i + k] = o[k].half(); acc_c[y:y + L.T, x:x + L.T] += o[k] * hw; cnt[y:y + L.T, x:x + L.T] += hw
print("cache built", flush=True)
def task_loss(P):
    S = L.soft_norm(L.work_map(P, n))
    if a.loss in ("A", "C"): return -ll.score(S)
    return -d2.logit(S)
def reg_loss(ctrl):
    c = ctrl[0, 0]; sm = ((c[2:] - 2 * c[1:-1] + c[:-2]) ** 2).mean() + ((c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) ** 2).mean()
    return lam_s * sm + lam_d * (torch.sqrt(ctrl ** 2 + 1.0) - 1.0).mean(), sm
ref = 1e-9; mom = torch.zeros_like(ctrl)   # normalised-gradient descent with momentum (Adam would rescale reg-only gradients to full steps)
log = []; t_end = time.time() + 60 * a.minutes; step = 0; order = []; t0 = time.time(); ntile = 0
K = a.K if not a.smoke else 2
while time.time() < t_end and (not a.smoke or step < 3):
    if len(order) < K: order = list(np.random.permutation(len(pos))) + order
    sel = [order.pop() for _ in range(K)]; tp = [pos[i] for i in sel]
    # phase 1: forward the K tiles (no grad), build map with leaves
    d_full = L.d_from_ctrl(ctrl, sz).detach(); outs = []
    with torch.no_grad():
        for i in range(0, K, 2): outs.append(ink(torch.stack([L.tile_input(vol, d_full, y, x) for y, x in tp[i:i + 2]])))
    outs = torch.cat(outs).clone().requires_grad_(True)
    acc = acc_c.clone()
    for k, (y, x) in enumerate(tp): acc[y:y + L.T, x:x + L.T] = acc[y:y + L.T, x:x + L.T] - cache[sel[k]].float() * hw + outs[k] * hw
    P = acc / cnt
    lt = task_loss(P); (a.task_scale * lt).backward(); g = outs.grad.detach()
    with torch.no_grad():
        for k, (y, x) in enumerate(tp):
            acc_c[y:y + L.T, x:x + L.T] += (outs[k].detach() - cache[sel[k]].float()) * hw; cache[sel[k]] = outs[k].detach().half()
    # phase 2: recompute with grad, backprop the stored output gradient into ctrl
    ctrl.grad = None; d_full = L.d_from_ctrl(ctrl, sz)
    for i in range(0, K, 2):
        o = ink(torch.stack([L.tile_input(vol, d_full, y, x) for y, x in tp[i:i + 2]])); o.backward(g[i:i + 2], retain_graph=True)
    gt = ctrl.grad.norm().item(); rl, sm = reg_loss(ctrl); gtmp = ctrl.grad.clone(); ctrl.grad = None
    # reg gradient (separate graph)
    rl.backward(); gr = ctrl.grad.norm().item(); ctrl.grad = ctrl.grad + gtmp
    gg = ctrl.grad; ref = max(0.9 * ref, gtmp.abs().max().item(), a.ref0); mom = 0.7 * mom + gg / ref
    with torch.no_grad(): ctrl -= a.lr * mom
    ctrl.grad = None; step += 1; ntile += K
    dd = L.d_from_ctrl(ctrl, sz).detach()
    log.append(dict(step=step, task=float(lt), gnorm_task=gt, gnorm_reg=gr, d_rms=float(dd.pow(2).mean().sqrt()), t=time.time() - t0))
    print(log[-1], flush=True)
print("steps", step, "tiles fwd+bwd", ntile, "s/tile", (time.time() - t0) / max(ntile, 1), flush=True)
# ---- after
d_end = L.d_from_ctrl(ctrl, sz).detach()
Pa = L.infer_overlap(ink, vol, d_end, a.stride).cpu().numpy(); ma = L.region_metrics(Pa, truth, d2, ll, d2np)
save_png(Pa, f"{O}/map_after_{name}.png")
res = dict(name=name, loss=a.loss, cond=a.cond, steps=step, tiles=ntile, seconds=time.time() - t0, before=mb, after=ma, lam=(lam_s, lam_d), lr=a.lr, K=K, region=(y0, x0, sz), log=log)
dn, ds = d_end.cpu().numpy(), d_start.cpu().numpy()
res["d"] = dict(rms_start=float(np.sqrt((ds ** 2).mean())), rms_end=float(np.sqrt((dn ** 2).mean())), mean_end=float(dn.mean()), absmax_end=float(np.abs(dn).max()))
if a.cond == "realinj":
    corr = dn - ds; res["d"]["corr_correction_vs_minus_inj"] = float(np.corrcoef(corr.ravel(), (-inj).ravel())[0, 1]); res["d"]["corr_final_vs_inj"] = float(np.corrcoef(dn.ravel(), inj.ravel())[0, 1])
    res["d"]["rms_err_before"] = float(np.sqrt((inj ** 2).mean())); res["d"]["rms_err_after"] = float(np.sqrt((dn ** 2).mean()))
np.save(f"{O}/d_{name}.npy", dn); json.dump(res, open(f"{O}/res_{name}.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("before", "after", "d")}, indent=1, default=float))
