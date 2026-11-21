"""End-to-end trial with NO published surface and no labels (2026-11-20): random seeds on the published surface prediction of a scan,
1 cm patches grown as in ds_patch.py, argus in both depth orders, letter score (fold A; frame as is and rotated 180 degrees, since the
up direction of an unsegmented scan is not always known; also the central 0.7 cm, recorded only). The score of a patch is the maximum
over the two depth orders of the 1 cm frame, in the orientation the catalogue gives (both rotations if it gives none).
Control per patch: the same patch tilted 15 degrees about an in-surface axis through the seed, so that it cuts across the sheets
instead of following one (a 12-plane shift, tried first, can land on the next sheet), scored by the same rule.
Seeds: random height in the middle half of the scan, random angle, radius 8-30% of the scan width from the volume centre, moved to the
nearest predicted-sheet voxel (within 48 voxels).
usage: ds_scout.py SAMPLE N [SEED=0] -> outputs/depthscan/scout_<SAMPLE>.jsonl, patches in data/scout/<SAMPLE>_patches/"""
import sys, os
R = "/home/lucaswiman/personal/scrollprize"; SAMPLE, N = sys.argv[1], int(sys.argv[2]); SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0; os.environ["DS_SAMPLE"] = SAMPLE; sys.argv = sys.argv[:1] + ["8"]
exec(open(f"{R}/code/depthscan/ds_patch.py").read().split("# ---- evaluation data")[0])
import time
ZT = ds_vol.from_catalogue(SAMPLE, fetch=False)[3]; shape = V.shape; PD = f"{R}/data/scout/{SAMPLE}_patches"; os.makedirs(PD, exist_ok=True); out = open(f"{R}/outputs/depthscan/scout_{SAMPLE}.jsonl", "a"); rng = np.random.default_rng(SEED); done = 0; tries = 0; t0 = time.time()
def best_score(m):   # max over the frame as is / rotated 180 deg, at 1 cm and the central 0.7 cm (pooled to 1024)
    c = F.interpolate(m[128:896, 128:896][None, None], size=1024, mode="bilinear", align_corners=False)[0, 0]; v = {"1cm": LIB.lscore(nets["foldA"], m), "1cm_rot": LIB.lscore(nets["foldA"], m.flip(0, 1)), "0.7cm": LIB.lscore(nets["foldA"], c), "0.7cm_rot": LIB.lscore(nets["foldA"], c.flip(0, 1))}; return v
while done < N and tries < 6 * N:
    tries += 1; zz = rng.uniform(0.25, 0.75) * shape[0]; ang = rng.uniform(0, 2 * np.pi); rr = rng.uniform(0.08, 0.30) * shape[2]; c0 = np.array([shape[2] / 2 + rr * np.cos(ang), shape[1] / 2 + rr * np.sin(ang), zz], np.float32)
    g = torch.arange(-48, 49, device=dev).float(); pts = torch.from_numpy(c0).to(dev) + torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1)[..., [2, 1, 0]]; sv = S.sample(pts) > 127
    if not bool(sv.any()): continue
    cand = pts[sv]; p0 = cand[(cand - torch.from_numpy(c0).to(dev)).norm(dim=-1).argmin()]; n = tensor_normal(p0); X, okn, onn, _fr = grow(p0, n); P, nrm = flatten(X); pl = (torch.arange(16, device=dev).float() - 7.5) * PX; rec = dict(sample=SAMPLE, idx=done, seed_xyz=[float(v) for v in p0], on_sheet=float(onn.mean()), found=float(okn.mean()))
    ax_ = P[512, 513] - P[512, 512]; ax_ = ax_ / ax_.norm(); th = np.deg2rad(15.0); rot = lambda v: v * np.cos(th) + torch.linalg.cross(ax_.expand_as(v), v) * np.sin(th) + ax_ * (v @ ax_)[..., None] * (1 - np.cos(th))   # Rodrigues
    for name, (Pq, nq) in (("patch", (P, nrm)), ("control", (p0 + rot(P - p0), rot(nrm)))):
        ct = torch.zeros(16, 1024, 1024, device=dev, dtype=torch.uint8)
        for y in range(0, 1024, 256): ct[:, y:y + 256] = V.sample(Pq[None, y:y + 256] + pl[:, None, None, None] * nq[None, y:y + 256]).clamp(0, 200).round().byte()
        maps = [argus(ct), argus(ct.flip(0))]; sc = [best_score(m) for m in maps]; keys = ["1cm", "1cm_rot"] if ZT is None else (["1cm"] if ZT else ["1cm_rot"]); rec[name] = dict(scores=sc, best=float(max(s_[k] for s_ in sc for k in keys)), best_any=float(max(max(s_.values()) for s_ in sc)), ink=[float((m > 0.5).float().mean()) for m in maps], nonempty=float((ct[8] > 0).float().mean()))
        if name == "patch": np.save(f"{PD}/p{SEED}_{done:03d}.npy", torch.stack(maps).cpu().numpy().astype(np.float16)); np.save(f"{PD}/p{SEED}_{done:03d}_ct.npy", ct[7:9].float().mean(0).round().byte().cpu().numpy()); np.save(f"{PD}/p{SEED}_{done:03d}_xyz.npy", P[::4, ::4].cpu().numpy().astype(np.float32))
    out.write(json.dumps(rec) + "\n"); out.flush(); done += 1; print(f"{SAMPLE} {done}/{N} | on a predicted sheet {rec['on_sheet']:.0%} | non-empty {rec['patch']['nonempty']:.0%} | letter score patch {rec['patch']['best']:+.3f} control {rec['control']['best']:+.3f} | {time.time() - t0:.0f}s | fetched scan {V.fetched} prediction {S.fetched}", flush=True)
