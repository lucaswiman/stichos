"""Is the published surface prediction (pretrained model 'surface-m7', threshold 0.2; no labels from this scroll) accurate enough in depth
for argus? (2026-11-20). Uses the slab frame of ds_slab.py (the (u, v) grid still comes from the published w058 surface; ONLY THE DEPTH is
taken from the prediction here). a) occupancy of the prediction per depth plane; b) per pixel, the predicted sheet nearest to a target depth
(centre of the run of predicted voxels within +-REACH planes): offset from the published surface, holes; c) argus (both orders) on the slab
re-centred per pixel on that predicted sheet (holes filled and smoothed, sigma 8 px), against the w058 labels, with the letter score.
usage: ds_surf.py -> outputs/depthscan/surf.md / .json"""
import sys, os, json, numpy as np, torch, cv2
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; SC = f"{R}/data/pherc1447_scan"; O = f"{R}/outputs/depthscan"; TILE = 256; KMIN = -84; REACH = 10
for p in ("code/scorer_loss", "code/unread", "code/depthscan"): sys.path.insert(0, f"{R}/{p}")
os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
import a2_common as AC, teacher_model, a1447_lib as LIB
slab = np.load(f"{SC}/w058_slab.npy", mmap_mode="r"); S = np.load(f"{SC}/w058_surfslab.npy", mmap_mode="r"); valid = np.load(f"{SC}/valid.npy"); K, h, w = slab.shape; ks = np.arange(K) + KMIN
wj = json.load(open(f"{O}/window.json")); D58 = f"{R}/data/pherc1447_ymn_w058"; lab = np.load(f"{D58}/lab96.npy")[:h, :w] > 0.5; msk = (np.load(f"{D58}/mask96.npy")[:h, :w] > 0) & valid
T = ["### Published surface prediction vs the published surface (PHerc. 1447, w058 window)", ""]; res = {}
occ = np.array([float((np.asarray(S[i][::4, ::4])[valid[::4, ::4]] > 127).mean()) for i in range(K)]); res["occupancy"] = occ.tolist()
pk = [int(ks[i]) for i in range(1, K - 1) if occ[i] > occ[i - 1] and occ[i] >= occ[i + 1] and occ[i] > 0.15]; T += [f"a) Share of pixels where the prediction is on, per depth plane: peaks (> 0.15) at k = {pk} planes of 9.6 um; overall mean {occ.mean():.3f}, at k = 0: {occ[-KMIN]:.3f}.", ""]
# b) predicted sheet nearest the published surface
i0 = -KMIN; sub = torch.from_numpy(np.ascontiguousarray(S[i0 - REACH:i0 + REACH + 1])).cuda() > 127; d = torch.arange(-REACH, REACH + 1, device="cuda").float()[:, None, None]
dist = torch.where(sub, d.abs().expand_as(sub), torch.full_like(d, 99.).expand_as(sub)); near = dist.argmin(0); found = dist.min(0).values < 99
# centre of the contiguous run containing the nearest predicted voxel
run = torch.zeros_like(found, dtype=torch.float32); cnt = torch.zeros_like(run); alive_u = found.clone(); alive_d = found.clone(); idx = torch.arange(2 * REACH + 1, device="cuda")[:, None, None]
lo = near.clone(); hi = near.clone()
for _ in range(2 * REACH):
    nl = (lo - 1).clamp_min(0); ok = alive_d & (lo > 0) & sub.gather(0, nl[None])[0]; lo = torch.where(ok, nl, lo); alive_d = ok
    nh = (hi + 1).clamp_max(2 * REACH); ok = alive_u & (hi < 2 * REACH) & sub.gather(0, nh[None])[0]; hi = torch.where(ok, nh, hi); alive_u = ok
kS = ((lo + hi).float() / 2 - REACH).cpu().numpy(); thick = (hi - lo + 1).float().cpu().numpy(); found = found.cpu().numpy() & valid
res["found_share"] = float(found[valid].mean()); pc = np.percentile(kS[found], [5, 25, 50, 75, 95]); res["offset_pct"] = pc.tolist(); res["thickness_median"] = float(np.median(thick[found]))
T += [f"b) A predicted sheet within +-{REACH} planes of the published surface exists for {found[valid].mean():.1%} of pixels. Its centre sits at {pc[2]:+.1f} planes (5/25/75/95%: {pc[0]:+.1f} / {pc[1]:+.1f} / {pc[3]:+.1f} / {pc[4]:+.1f}), i.e. {pc[2] * 9.6:+.0f} um; predicted thickness median {np.median(thick[found]):.0f} planes.", ""]
# c) argus on the slab re-centred on the predicted sheet
wgt = cv2.GaussianBlur(found.astype(np.float32), (0, 0), 24); fill = cv2.GaussianBlur(np.where(found, kS, 0).astype(np.float32), (0, 0), 24) / np.maximum(wgt, 1e-3); kf = np.where(found, kS, fill); kf = cv2.GaussianBlur(kf.astype(np.float32), (0, 0), 8) * valid
model, _ = AC.load_model(train=False); wv = np.hanning(TILE + 2)[1:-1]; HW = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).cuda(); BS = 24
vp = np.pad(valid, TILE, mode="reflect"); n0, n1 = vp.shape; pos = [(y, x) for y in range(0, n0 - TILE + 1, TILE // 2) for x in range(0, n1 - TILE + 1, TILE // 2) if vp[y:y + TILE, x:x + TILE].any()]
@torch.no_grad()
def run_argus(c):   # c [16, h, w] uint8 cuda, planes in the order to feed
    v = torch.nn.functional.pad(c[None].float(), (TILE, TILE, TILE, TILE), mode="reflect")[0].byte()[AC.FWD]; acc = torch.zeros(n0, n1, device="cuda"); ws = torch.zeros(n0, n1, device="cuda")
    for s in range(0, len(pos), BS):
        x = torch.stack([v[:, y:y + TILE, x_:x_ + TILE] for y, x_ in pos[s:s + BS]]).float()
        with torch.autocast("cuda", dtype=torch.bfloat16): pr = model(teacher_model.robust_mad(x[:, None]))[:, 0].float().sigmoid()
        for (y, x_), p in zip(pos[s:s + BS], pr): acc[y:y + TILE, x_:x_ + TILE] += p * HW; ws[y:y + TILE, x_:x_ + TILE] += HW
    return (acc / ws.clamp_min(1e-6))[TILE:TILE + h, TILE:TILE + w].cpu().numpy() * valid
def recentre(kmap, shift=0.0):   # 16 planes at kmap + shift + (j - 7.5), linear interpolation along depth
    out = torch.zeros(16, h, w, dtype=torch.uint8, device="cuda"); kt = torch.from_numpy(kmap.astype(np.float32)).cuda()
    for y in range(0, h, 512):
        blk = torch.from_numpy(np.ascontiguousarray(slab[:, y:y + 512])).cuda().float(); z = (kt[y:y + 512][None] + shift - KMIN + torch.arange(16, device="cuda").float()[:, None, None] - 7.5).clamp(0, K - 1.001); a = z.floor().long(); f = z - a
        out[:, y:y + 512] = ((1 - f) * blk.gather(0, a) + f * blk.gather(0, a + 1)).round().byte()
    return out
nets = {f: LIB.LSM.load(f) for f in ("foldA", "foldB")}; frames = [(y, x) for y in range(0, h - 1023, 384) for x in range(0, w - 1023, 384) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]; ms = np.zeros_like(msk); ms[::2, ::2] = msk[::2, ::2]; yl = lab[ms]
def score(M):
    Tm = torch.from_numpy(M.astype(np.float32)).cuda(); ls = {f: np.array([LIB.lscore(n, Tm[y:y + 1024, x:x + 1024]) for y, x in frames]) for f, n in nets.items()}
    return dict(ink=float((M[valid] > 0.5).mean()), auc=float(roc_auc_score(yl, M[ms])), ap=float(average_precision_score(yl, M[ms])), lsA=float(ls["foldA"].mean()), lsB=float(ls["foldB"].mean()), lsA15=float((ls["foldA"] >= 0.15).mean()))
T += ["c) argus on 16 planes centred per pixel on a surface (256 px tiles, no augmentation; AUC / AP against the w058 human labels; letter score = mean of %d frames of 1 cm):" % len(frames), "", "| Surface used for depth | order | ink share | AUC | AP | letter score A / B | frames >= 0.15 |", "|---|---|---|---|---|---|---|"]; zero = np.zeros((h, w), np.float32); res["argus"] = {}
for name, km, sh in (("published surface (k = 0)", zero, 0.0), ("surface prediction, nearest sheet", kf, 0.0), ("surface prediction, shifted -4 planes", kf, -4.0), ("surface prediction, shifted +4 planes", kf, 4.0), ("surface prediction, shifted -8 planes", kf, -8.0), ("surface prediction, shifted +8 planes", kf, 8.0)):
    c = recentre(km, sh)
    for order in (("up", "down") if sh == 0 else ("up",)):
        M = run_argus(c if order == "up" else c.flip(0)); r = score(M); res["argus"][f"{name}|{order}"] = r; T.append(f"| {name} | {order} | {r['ink']:.3f} | {r['auc']:.3f} | {r['ap']:.3f} | {r['lsA']:+.3f} / {r['lsB']:+.3f} | {r['lsA15']:.0%} |"); print(T[-1], flush=True)
        if name.startswith("surface prediction, nearest") and order == "up": np.save(f"{SC}/argus_on_prediction.npy", M.astype(np.float16)); np.save(f"{SC}/kS.npy", kf.astype(np.float16))
T.append(""); json.dump(res, open(f"{O}/surf.json", "w"), indent=1); open(f"{O}/surf.md", "w").write("\n".join(T) + "\n"); print("\n".join(T[:6]))
