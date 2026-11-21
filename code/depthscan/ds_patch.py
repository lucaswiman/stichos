"""1 cm patches grown on the published surface PREDICTION, without any published mesh (2026-11-20). From a seed voxel on a predicted sheet:
normal from the structure tensor of the prediction; a grid of 3D points is grown ring by ring on the predicted sheet in local frames
(step 4 voxels, +-5 voxel snap along the local normal; grow()); the grid is the flattening; 16 planes of the scan are sampled along the
patch normals at 9.6 um; argus in both depth orders; letter score of the 1 cm frame.
The published meshes and human labels are used ONLY to place seeds inside the downloaded region and to evaluate: 3D distance of every
patch point to the nearest published surface, AUC against the labels, and the same label points read on the published surface.
usage: ds_patch.py [N_PER_GROUP=8] -> outputs/depthscan/patch.md / .json, patches in data/pherc1447_scan/patches/"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F, cv2
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
R = "/home/lucaswiman/personal/scrollprize"; SC = f"{R}/data/pherc1447_scan"; O = f"{R}/outputs/depthscan"; NG = int(sys.argv[1]) if len(sys.argv) > 1 else 8; TILE = 256
for p in ("code/scorer_loss", "code/unread", "code/depthscan"): sys.path.insert(0, f"{R}/{p}")
os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
import a2_common as AC, teacher_model, a1447_lib as LIB, ds_lib as L, ds_vol
V, S = ds_vol.pherc1447() if "DS_SAMPLE" not in os.environ else ds_vol.from_catalogue(os.environ["DS_SAMPLE"], float(os.environ.get("DS_PITCH", 8.64)))[:2]; model, _ = AC.load_model(train=False); nets = {f: LIB.LSM.load(f) for f in ("foldA", "foldB")}; dev = "cuda"; os.makedirs(f"{SC}/patches", exist_ok=True)
G4, HALF, PX, HB = 4, 152, 9.6 / float(os.environ.get("DS_PITCH", L.PITCH)), 880   # grid step (voxels), half-size in grid cells (608 voxels), voxels per 9.6 um px, half-size of the prediction box kept in memory
def tensor_normal(p0):
    g = torch.arange(-32, 33, device=dev).float(); pts = p0 + torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1)[..., [2, 1, 0]]   # index order z, y, x -> point (x, y, z)
    s = F.avg_pool3d(S.sample(pts)[None, None], 5, 1, 2)[0, 0]; gz, gy, gx = torch.gradient(s); gr = torch.stack([gx, gy, gz], -1).reshape(-1, 3); w_, v_ = torch.linalg.eigh(gr.T @ gr); return v_[:, -1]
def grow(p0, n):
    """Grid of 3D points grown ring by ring on the predicted sheet (version 2, 2026-11-20: local frames, so strongly curved sheets work).
    Each new point = the point before it plus the previous step along the same grid direction, kept in the local tangent plane with
    length G4 voxels, then snapped along the LOCAL normal to the predicted sheet (+-5 voxels). Normals are refreshed from the grown grid.
    -> X [N1, N1, 3] (rows = along the scroll axis, cols = around the scroll), found [N1, N1], on-sheet [N1, N1], frame (ta, tb)."""
    o0 = np.maximum(np.round(p0.cpu().numpy()[[2, 1, 0]]).astype(int) - HB, 0); box, org = S.box(o0, np.minimum(o0 + 2 * HB, S.shape)); Bx = torch.from_numpy(box).to(dev); og = torch.tensor(org[[2, 1, 0]].astype(np.float32), device=dev); dims = torch.tensor(np.array(box.shape)[[2, 1, 0]].copy(), device=dev)
    def look(pts):   # nearest-voxel value of the prediction, 0..1 (0 outside the box)
        q = (pts - og).round().long(); inb = ((q >= 0) & (q < dims)).all(-1); q = torch.minimum(q.clamp_min(0), dims - 1); return Bx[q[..., 2], q[..., 1], q[..., 0]].float() / 255 * inb
    z = torch.tensor([0., 0., 1.], device=dev); tb = z - (z @ n) * n; tb = tb / tb.norm(); ta = torch.linalg.cross(tb, n); N1 = 2 * HALF + 1
    X = torch.zeros(N1, N1, 3, device=dev); Nf = n.expand(N1, N1, 3).clone(); ok = torch.zeros(N1, N1, dtype=torch.bool, device=dev); ii, jj = torch.meshgrid(torch.arange(N1, device=dev), torch.arange(N1, device=dev), indexing="ij"); rad = torch.maximum((ii - HALF).abs(), (jj - HALF).abs())
    offs = torch.arange(-5, 6, device=dev).float(); gwt = torch.exp(-offs ** 2 / (2 * 2.5 ** 2)); w3 = torch.arange(-2, 3, device=dev)
    def snap(pp, nn):
        v = look(pp[:, None] + offs[None, :, None] * nn[:, None]) * gwt[None]; m, a_ = v.max(1); idx = (a_[:, None] + w3[None]).clamp(0, 10); vv = look(pp[:, None] + offs[idx][..., None] * nn[:, None]); cen = (vv * offs[idx]).sum(1) / vv.sum(1).clamp_min(1e-6); f = m > 0.2
        return torch.where(f[:, None], pp + cen[:, None] * nn, pp), f
    X[HALF, HALF] = p0; ok[HALF, HALF] = True
    for r in range(1, HALF + 1):
        sel = rad == r; i_, j_ = ii[sel], jj[sel]; di = torch.sign(i_ - HALF) * ((i_ - HALF).abs() == r); dj = torch.sign(j_ - HALF) * ((j_ - HALF).abs() == r); pi, pj = i_ - di, j_ - dj; p1 = X[pi, pj]; n1 = Nf[pi, pj]
        step = (dj[:, None].float() * ta + di[:, None].float() * tb) if r == 1 else (p1 - X[pi - di, pj - dj])
        step = step - (step * n1).sum(-1, keepdim=True) * n1; step = step / step.norm(dim=-1, keepdim=True).clamp_min(1e-6) * (G4 * torch.sqrt((di * di + dj * dj).float()))[:, None]
        xn, f = snap(p1 + step, n1); X[i_, j_] = xn; ok[i_, j_] = f; Nf[i_, j_] = n1
        if r >= 4:
            a0, a1 = HALF - r, HALF + r + 1; sub = X[a0:a1, a0:a1].permute(2, 0, 1)[None]
            if r % 4 == 0:   # mild smoothing of the outer band keeps the extrapolation stable
                sm3 = F.avg_pool2d(sub, 3, 1, 1, count_include_pad=False)[0].permute(1, 2, 0); band = (rad[a0:a1, a0:a1] >= r - 8)[..., None]; X[a0:a1, a0:a1] = torch.where(band, 0.7 * X[a0:a1, a0:a1] + 0.3 * sm3, X[a0:a1, a0:a1]); sub = X[a0:a1, a0:a1].permute(2, 0, 1)[None]
            sm = F.avg_pool2d(sub, 7, 1, 3, count_include_pad=False)[0].permute(1, 2, 0); gi, gj = torch.gradient(sm, dim=(0, 1)); nn = torch.linalg.cross(gj, gi); Nf[a0:a1, a0:a1] = nn / nn.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    on = torch.stack([look(X + o * Nf) for o in (-1.0, 0.0, 1.0)]).max(0).values > 0.5
    return X, ok.cpu().numpy(), on.cpu().numpy(), (ta, tb)
def flatten(X):
    """The grown grid is the parametrisation (steps of G4 voxels along the sheet): -> points [1024, 1024, 3] at 9.6 um, unit normals."""
    t = (HALF + (torch.arange(1024, device=dev).float() - 511.5) * PX / G4) / (2 * HALF) * 2 - 1; gy, gx = torch.meshgrid(t, t, indexing="ij"); P = F.grid_sample(X.permute(2, 0, 1)[None], torch.stack([gx, gy], -1)[None], mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    Ps = F.avg_pool2d(P.permute(2, 0, 1)[None], 17, 1, 8, count_include_pad=False)[0].permute(1, 2, 0); dv, du = torch.gradient(Ps, dim=(0, 1)); nrm = torch.linalg.cross(du, dv); return P, nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-9)
wv = np.hanning(TILE + 2)[1:-1]; HW = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).cuda()
@torch.no_grad()
def argus(c):   # [16, 1024, 1024] uint8 -> map
    v = F.pad(c[None].float(), (TILE, TILE, TILE, TILE), mode="reflect")[0].byte()[AC.FWD]; n0 = v.shape[1]; acc = torch.zeros(n0, n0, device=dev); ws = torch.zeros(n0, n0, device=dev); pos = [(y, x) for y in range(0, n0 - TILE + 1, 128) for x in range(0, n0 - TILE + 1, 128)]
    for s_ in range(0, len(pos), 24):
        x = torch.stack([v[:, y:y + TILE, x_:x_ + TILE] for y, x_ in pos[s_:s_ + 24]]).float()
        with torch.autocast("cuda", dtype=torch.bfloat16): pr = model(teacher_model.robust_mad(x[:, None]))[:, 0].float().sigmoid()
        for (y, x_), p in zip(pos[s_:s_ + 24], pr): acc[y:y + TILE, x_:x_ + TILE] += p * HW; ws[y:y + TILE, x_:x_ + TILE] += HW
    return (acc / ws.clamp_min(1e-6))[TILE:TILE + 1024, TILE:TILE + 1024]
# ---- evaluation data (published meshes, labels): not used by the construction above
meshes = {}
for wn in ("w058", "w060", "w062"):
    Pm, Vm, sc = L.mesh(wn); q2 = cv2.resize(Pm, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR); v2 = cv2.resize(Vm.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) > 0.999; n2 = cv2.resize(L.normals(Pm, Vm), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    meshes[wn] = dict(tree=cKDTree(q2[v2].astype(np.float64)), pts=q2[v2], nrm=n2[v2], idx=np.argwhere(v2), sc=sc)
labs = {}
for wn in ("w058", "w060"):
    D = f"{R}/data/pherc1447_ymn_{wn}"; labs[wn] = (np.load(f"{D}/lab96.npy") > 0.5, np.load(f"{D}/mask96.npy") > 0)
# ---- seeds: label-rich places on w058 / w060 (to have truth), and other predicted sheets at random depths; each snapped to the prediction
rng = np.random.default_rng(0); seeds = []
for wn in ("w058", "w060"):
    Pm, Vm, sc = L.mesh(wn); Nm = L.normals(Pm, Vm); mk = labs[wn][1]; dens = cv2.blur(mk.astype(np.float32), (1024, 1024)); cand = []
    d2 = dens.copy()
    for _ in range(NG):
        y, x = np.unravel_index(np.argmax(d2), d2.shape); cand.append((y, x)); d2[max(0, y - 700):y + 700, max(0, x - 700):x + 700] = 0
    for y, x in cand:
        r_, c_ = int(round(((y + 0.5) / L.S96 - 0.5) * sc)), int(round(((x + 0.5) / L.S96 - 0.5) * sc))
        if 0 <= r_ < Vm.shape[0] and 0 <= c_ < Vm.shape[1] and Vm[r_, c_]: seeds.append((wn, Pm[r_, c_].astype(np.float32), 0.0, Nm[r_, c_]))
Pm, Vm, sc = L.mesh("w058"); Nm = L.normals(Pm, Vm); vi = np.argwhere(Vm[150:-150, 150:1000]) + [150, 150]
for i in rng.choice(len(vi), NG, replace=False):
    r_, c_ = vi[i]; k = float(rng.uniform(-60, 35)); seeds.append(("other depth", (Pm[r_, c_] + k * PX * Nm[r_, c_]).astype(np.float32), k, Nm[r_, c_]))
res = []; T = ["| Seed | patch on a predicted sheet (label-free check) | nearest published surface | distance to it, median (planes of 9.6 um) | share of the patch within 6 planes | letter score, order 1 / order 2 | passes (>= 0.15 in one order) | AUC vs labels (patch, both orders) | same label points on the published surface: letter score of that frame, AUC |", "|---|---|---|---|---|---|---|---|---|"]
for si, (grp, p0n, kseed, nref) in enumerate(seeds):
    p0 = torch.from_numpy(p0n).to(dev); nr = torch.from_numpy(np.asarray(nref, np.float32)).to(dev)
    rg = 8 if grp == 'other depth' else 4; line = p0 + torch.arange(-rg, rg + 1, device=dev).float()[:, None] * nr; sv = S.sample(line); 
    if float(sv.max()) < 128: print(si, grp, "no predicted sheet near the seed", flush=True); continue
    p0 = line[int(sv.argmax())]; n = tensor_normal(p0); X, okn, onn, _fr = grow(p0, n); P, nrm = flatten(X); stp = torch.cat([(X[:, 1:] - X[:, :-1]).norm(dim=-1).flatten(), (X[1:] - X[:-1]).norm(dim=-1).flatten()]); pl = (torch.arange(16, device=dev).float() - 7.5) * PX
    ct = torch.zeros(16, 1024, 1024, device=dev, dtype=torch.uint8)
    for y in range(0, 1024, 256): ct[:, y:y + 256] = V.sample(P[None, y:y + 256] + pl[:, None, None, None] * nrm[None, y:y + 256]).clamp(0, 200).round().byte()
    maps = [argus(ct), argus(ct.flip(0))]; ls = [[LIB.lscore(nets[f], m) for f in ("foldA", "foldB")] for m in maps]
    # evaluation against published surfaces
    Pn = P[::8, ::8].reshape(-1, 3).cpu().numpy().astype(np.float64); Nn = nrm[::8, ::8].reshape(-1, 3).cpu().numpy(); best = None
    for wn, m in meshes.items():
        d, i = m["tree"].query(Pn, workers=16); okm = d <= 6 * PX   # 3D distance of EVERY patch point to the published surface, in planes of 9.6 um
        if best is None or np.median(d) < best[1] * PX: best = (wn, float(np.median(d) / PX), float(okm.mean()), i, okm, float(np.sign(np.median((m["nrm"][i] * Nn).sum(1)))))
    r = dict(seed=si, group=grp, k_seed=kseed, found=float(okn.mean()), on_sheet=float(onn.mean()), step_mean=float(stp.mean()), step_sd=float(stp.std()), ls=ls); auc = ref = None
    if best is not None:
        wn, med, w6, i, okm, sgn = best; r.update(nearest=wn, dist_median=med, within6=w6, same_side_order=int(0 if sgn > 0 else 1))
        if wn in labs:
            m = meshes[wn]; gr = m["idx"][i] / 2.0 / m["sc"]; rr = np.round((gr[:, 0] + 0.5) * L.S96 - 0.5).astype(int); cc = np.round((gr[:, 1] + 0.5) * L.S96 - 0.5).astype(int); lb, mk = labs[wn]; inb = okm & (rr >= 0) & (cc >= 0) & (rr < lb.shape[0]) & (cc < lb.shape[1]); inb[inb] &= mk[rr[inb], cc[inb]]
            if inb.sum() > 500 and 0 < lb[rr[inb], cc[inb]].mean() < 1:
                yv = lb[rr[inb], cc[inb]]; auc = [float(roc_auc_score(yv, mp[::8, ::8].reshape(-1).cpu().numpy()[inb])) for mp in maps]; r["auc"] = auc; r["label_points"] = int(inb.sum())
                if wn == "w058":   # the same place read on the published surface (depth scan map at k = -0.5, order up)
                    Mref = np.load(f"{SC}/maps_up.npy", mmap_mode="r")[25]; yy = int(np.median(rr[inb])); xx = int(np.median(cc[inb])); y0_, x0_ = np.clip(yy - 512, 0, Mref.shape[0] - 1024), np.clip(xx - 512, 0, Mref.shape[1] - 1024)
                    ref = (LIB.lscore(nets["foldA"], torch.from_numpy(np.asarray(Mref[y0_:y0_ + 1024, x0_:x0_ + 1024])).cuda().float() / 255), float(roc_auc_score(yv, np.asarray(Mref)[np.clip(rr[inb], 0, Mref.shape[0] - 1), np.clip(cc[inb], 0, Mref.shape[1] - 1)]))); r["ref"] = ref
    np.save(f"{SC}/patches/p{si:02d}.npy", torch.stack(maps).cpu().numpy().astype(np.float16)); np.save(f"{SC}/patches/p{si:02d}_xyz.npy", P[::4, ::4].cpu().numpy().astype(np.float32)); res.append(r); pas = (max(ls[0][0], ls[1][0]) >= 0.15) and (min(ls[0][0], ls[1][0]) < 0.15)
    T.append(f"| {si} ({grp}) | {onn.mean():.0%} | {r.get('nearest', 'none')} | {'' if best is None else format(best[1], '.1f')} | {'' if best is None else format(best[2], '.0%')} | {ls[0][0]:+.3f} / {ls[1][0]:+.3f} | {'yes' if pas else 'no'} | {'' if auc is None else ' / '.join(format(a, '.3f') for a in auc)} | {'' if ref is None else f'{ref[0]:+.3f}, {ref[1]:.3f}'} |"); print(T[-1], "| fetched chunks: scan", V.fetched, "prediction", S.fetched, flush=True)
json.dump(res, open(f"{O}/patch.json", "w"), indent=1); open(f"{O}/patch.md", "w").write("\n".join(T) + "\n")
