"""Calibration of the blind patch pipeline where the answer is known (2026-11-20): PHerc0841, segment w00 (letters of ordinary size, argus
AUC 0.92 against the team labels). At N random places of the published w00 surface: a 1 cm patch grown on the surface PREDICTION from a
seed snapped to it (as ds_patch.py: no mesh in the construction), argus in both depth orders, letter score (fold A and B). Compared with
the published surface at the same place: letter score of the 1 cm frame of our argus map of the published render centred there, AUC of
both against the team labels at the same points, and the 3D distance of every patch point to the published surface.
usage: ds_calib.py [N=100] [SEED=0] -> outputs/depthscan/calib_0841.md / .json"""
import sys, os
R = "/home/lucaswiman/personal/scrollprize"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 100; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0; PITCH = 9.366; os.environ["DS_SAMPLE"] = "PHerc0841"; os.environ["DS_PITCH"] = str(PITCH); sys.argv = sys.argv[:1] + ["8"]
exec(open(f"{R}/code/depthscan/ds_patch.py").read().split("# ---- evaluation data")[0])
import time, tifffile
S96 = PITCH / 9.6; MD = f"{R}/data/pherc0841_mesh/w00_tr"; D = f"{R}/data/pherc0841_w00"; O = f"{R}/outputs/depthscan"; msc = json.load(open(f"{MD}/meta.json"))["scale"][0]
Pm = np.stack([tifffile.imread(f"{MD}/{c}.tif").astype(np.float32) for c in "xyz"], -1); Vm = (Pm > 0).all(-1); Nm = L.normals(Pm, Vm, sigma=1.0); UPS = 5
q2 = cv2.resize(Pm, None, fx=UPS, fy=UPS, interpolation=cv2.INTER_LINEAR); v2 = cv2.resize(Vm.astype(np.float32), None, fx=UPS, fy=UPS, interpolation=cv2.INTER_LINEAR) > 0.999; tree = cKDTree(q2[v2].astype(np.float64)); qidx = np.argwhere(v2)
lab = np.load(f"{D}/lab96.npy") > 0.5; msk = np.load(f"{D}/mask96.npy") > 0; val = np.load(f"{D}/valid96.npy"); (oy, ox) = json.load(open(f"{D}/maps/crop.json"))["origin"]; ref = np.load(f"{D}/maps/argus256.npy").astype(np.float32); H, W = lab.shape
def to96(idx):   # upsampled-mesh index (row, col) -> 9.6 um map pixel (cv2.resize convention of both steps ignored below the px level)
    nat = (idx + 0.5) / UPS / msc - 0.5; return np.round((nat + 0.5) * S96 - 0.5).astype(int)
rng = np.random.default_rng(SEED); res = []; t0 = time.time(); tries = 0
while len(res) < N and tries < 20 * N:
    tries += 1; y, x = int(rng.integers(oy + 512, oy + ref.shape[0] - 512)), int(rng.integers(ox + 512, ox + ref.shape[1] - 512))
    if val[y - 512:y + 512, x - 512:x + 512].mean() < 0.9: continue
    mr, mc = ((y + 0.5) / S96 - 0.5) * msc, ((x + 0.5) / S96 - 0.5) * msc; one = lambda a_: cv2.remap(a_, np.float32([[mc]]), np.float32([[mr]]), cv2.INTER_LINEAR)[0, 0]
    if one(Vm.astype(np.float32)) < 0.999: continue
    p0 = torch.from_numpy(one(Pm)).to(dev); nr = torch.from_numpy(one(Nm)).to(dev); nr = nr / nr.norm(); line = p0 + torch.arange(-6, 7, device=dev).float()[:, None] * nr; sv = S.sample(line)
    if float(sv.max()) < 128: res.append(dict(y=y, x=x, no_prediction=True)); print(len(res), "no predicted sheet within 6 voxels of the published surface", flush=True); continue
    p0 = line[int(sv.argmax())]; n = tensor_normal(p0); X, okn, onn, _fr = grow(p0, n); P, nrm = flatten(X); pl = (torch.arange(16, device=dev).float() - 7.5) * PX; ct = torch.zeros(16, 1024, 1024, device=dev, dtype=torch.uint8)
    for yy in range(0, 1024, 256): ct[:, yy:yy + 256] = V.sample(P[None, yy:yy + 256] + pl[:, None, None, None] * nrm[None, yy:yy + 256]).clamp(0, 200).round().byte()
    maps = [argus(ct), argus(ct.flip(0))]; ls = [[LIB.lscore(nets[f], m) for f in ("foldA", "foldB")] for m in maps]
    Pn = P[::8, ::8].reshape(-1, 3).cpu().numpy().astype(np.float64); d, i = tree.query(Pn, workers=16); near = d <= 6 * PX; rc = to96(qidx[i]); rr, cc = rc[:, 0], rc[:, 1]; inb = near & (rr >= oy) & (cc >= ox) & (rr < oy + ref.shape[0]) & (cc < ox + ref.shape[1]); inb[inb] &= msk[rr[inb], cc[inb]]
    refT = torch.from_numpy(ref[y - oy - 512:y - oy + 512, x - ox - 512:x - ox + 512]).cuda(); r = dict(y=y, x=x, on_sheet=float(onn.mean()), dist_median=float(np.median(d) / PX), within6=float(near.mean()), ls=ls, ref_ls=[LIB.lscore(nets[f], refT) for f in ("foldA", "foldB")], label_points=int(inb.sum()))
    if inb.sum() > 500 and 0 < lab[rr[inb], cc[inb]].mean() < 1:
        yv = lab[rr[inb], cc[inb]]; r["auc"] = [float(roc_auc_score(yv, mp[::8, ::8].reshape(-1).cpu().numpy()[inb])) for mp in maps]; r["ref_auc"] = float(roc_auc_score(yv, ref[rr[inb] - oy, cc[inb] - ox]))
    res.append(r); np.save(f"{SC}/patches/c0841_{len(res):03d}.npy", torch.stack(maps).cpu().numpy().astype(np.float16))
    print(f"{len(res)}/{N} | on predicted sheet {r['on_sheet']:.0%} | within 6 planes of the published surface {r['within6']:.0%} | letter score blind {max(ls[0][0], ls[1][0]):+.3f} published {r['ref_ls'][0]:+.3f} | AUC blind {max(r['auc']) if 'auc' in r else float('nan'):.3f} published {r.get('ref_auc', float('nan')):.3f} | {time.time() - t0:.0f}s", flush=True); json.dump(res, open(f"{O}/calib_0841.json", "w"))
ok = [r for r in res if "ls" in r]; b = np.array([max(r["ls"][0][0], r["ls"][1][0]) for r in ok]); bB = np.array([max(r["ls"][0][1], r["ls"][1][1]) for r in ok]); pr_ = np.array([r["ref_ls"][0] for r in ok]); w6 = np.array([r["within6"] for r in ok]); au = [(max(r["auc"]), r["ref_auc"]) for r in ok if "auc" in r]
T = [f"PHerc0841 w00, {len(res)} random places ({len(res) - len(ok)} with no predicted sheet within 6 voxels of the published surface); blind = 1 cm patch grown on the prediction, published = the published surface at the same place.", "",
     "| | blind patch | published surface |", "|---|---|---|", f"| letter score (fold A), mean | {b.mean():+.3f} | {pr_.mean():+.3f} |"] + [f"| frames >= {t:.2f} | {(b >= t).mean():.0%} | {(pr_ >= t).mean():.0%} |" for t in (0.10, 0.15)] + [
     f"| AUC against the team labels, mean over {len(au)} places with labels | {np.mean([a[0] for a in au]):.3f} | {np.mean([a[1] for a in au]):.3f} |", f"| patches with >= 85% of their area within 6 planes of the published surface | {(w6 >= 0.85).mean():.0%} (median share {np.median(w6):.0%}) | |",
     f"| letter score of the well-placed patches (>= 85%), mean; frames >= 0.15 | {b[w6 >= 0.85].mean():+.3f}; {(b[w6 >= 0.85] >= 0.15).mean():.0%} | {pr_[w6 >= 0.85].mean():+.3f}; {(pr_[w6 >= 0.85] >= 0.15).mean():.0%} |", f"| correlation of blind and published letter scores across places | {np.corrcoef(b, pr_)[0, 1]:+.2f} | |"]
open(f"{O}/calib_0841.md", "w").write("\n".join(T) + "\n"); print("\n".join(T))
