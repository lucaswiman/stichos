"""Where does the surface PREDICTION lie relative to a published surface? (2026-11-20) Samples the prediction along the published normals
(k = -30..+30 voxels) at every 16th map pixel. Prints occupancy per offset, the offset of the nearest predicted sheet per point, and the
spacing between predicted sheets. usage: ds_pred_offset.py  (PHerc0841 w00, 9.366 um scan) -> outputs/depthscan/pred_offset_0841.json"""
import sys, json, numpy as np, torch, cv2, tifffile
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/depthscan"); import ds_lib as L, ds_vol
V, S, shape, zt = ds_vol.from_catalogue("PHerc0841", 9.366); MD = f"{R}/data/pherc0841_mesh/w00_tr"; Pm = np.stack([tifffile.imread(f"{MD}/{c}.tif").astype(np.float32) for c in "xyz"], -1); Vm = (Pm > 0).all(-1); Nm = L.normals(Pm, Vm, sigma=1.0)
UPS = 4; P2 = cv2.resize(Pm, None, fx=UPS, fy=UPS, interpolation=cv2.INTER_LINEAR); N2 = cv2.resize(Nm, None, fx=UPS, fy=UPS, interpolation=cv2.INTER_LINEAR); N2 /= np.linalg.norm(N2, axis=-1, keepdims=True) + 1e-9; V2 = cv2.resize(Vm.astype(np.float32), None, fx=UPS, fy=UPS, interpolation=cv2.INTER_LINEAR) > 0.999
ks = torch.arange(-30, 31, device="cuda").float(); prof = []
for ty in range(0, P2.shape[0], 64):
    for tx in range(0, P2.shape[1], 64):
        ok = V2[ty:ty + 64, tx:tx + 64]
        if ok.sum() < 10: continue
        p = torch.from_numpy(P2[ty:ty + 64, tx:tx + 64][ok]).cuda(); n = torch.from_numpy(N2[ty:ty + 64, tx:tx + 64][ok]).cuda(); prof.append((S.sample(p[None] + ks[:, None, None] * n[None]) > 127).T.cpu().numpy())
prof = np.concatenate(prof); occ = prof.mean(0); kn = ks.cpu().numpy(); print("points", len(prof), "| prediction on, by offset (voxels): " + " ".join(f"{int(k)}:{o:.2f}" for k, o in zip(kn[::3], occ[::3])))
near = np.where(prof, np.abs(kn)[None], 99).min(1); sgn = np.array([kn[np.where(prof[i], np.abs(kn), 99).argmin()] if near[i] < 99 else np.nan for i in range(len(prof))])
print("nearest predicted voxel to the published surface: within 2 voxels %.2f, within 4 %.2f, within 6 %.2f, within 10 %.2f | signed offset percentiles 10/25/50/75/90: %s" % ((near <= 2).mean(), (near <= 4).mean(), (near <= 6).mean(), (near <= 10).mean(), np.round(np.nanpercentile(sgn, [10, 25, 50, 75, 90]), 1)))
runs = []; 
for i in range(0, len(prof), 7):
    d = np.diff(prof[i].astype(int)); st = np.where(d == 1)[0]; runs += list(np.diff(st))
print("spacing between successive predicted sheets along the normal (voxels): percentiles 10/25/50/75/90:", np.round(np.percentile(runs, [10, 25, 50, 75, 90]), 1), "| predicted sheets per 61 voxels: %.1f" % (np.mean([(np.diff(prof[i].astype(int)) == 1).sum() for i in range(0, len(prof), 7)])))
json.dump(dict(occ=occ.tolist(), within=[float((near <= t).mean()) for t in (2, 4, 6, 10)]), open(f"{R}/outputs/depthscan/pred_offset_0841.json", "w"))
