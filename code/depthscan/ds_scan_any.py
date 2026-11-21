"""Depth scan around an automatically grown surface with no labels (2026-11-20): surfaces of github.com/EconLearn/pherc1451-surfaces v3
(tifxyz, level-0 voxels of the 2.399 um scan 20260319101107 of PHerc. 1451, one grid step = 80 level-0 voxels; CC BY-NC 4.0; geometry
only, no ink claim). We read level 2 of that scan (9.596 um), where coordinates are (level-0 - 1.5) / 4, on a 9.6 um grid of 20 px per
grid step, at  p + k * 9.6 um * n  for k = KMIN..KMAX (k = 0 is the released surface, which sits at the CT density centre of its layer),
then run argus-v3 on 16-plane windows every STEP planes in both depth orders ('up' = +n), and score 1 cm frames with the letter model.
Stages are skipped when their output exists.
usage: ds_scan_any.py UNIT [KMIN=-40] [KMAX=40] [STEP=3] -> data/pherc1451_scan/<UNIT>_*.npy, outputs/depthscan/any_<UNIT>.json / .md / .png"""
import sys, os, json, glob, time, numpy as np, torch, torch.nn.functional as F, cv2, tifffile
R = "/home/lucaswiman/personal/scrollprize"; UNIT = sys.argv[1]; KMIN = int(sys.argv[2]) if len(sys.argv) > 2 else -40; KMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 40; STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
for p in ("code/scorer_loss", "code/unread", "code/depthscan"): sys.path.insert(0, f"{R}/{p}")
import ds_lib as L, ds_vol
SC = f"{R}/data/pherc1451_scan"; O = f"{R}/outputs/depthscan"; os.makedirs(SC, exist_ok=True); TILE = 256; T = 512; K = KMAX - KMIN + 1; dev = "cuda"
V = ds_vol.Vol(ds_vol.BKT + "PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr/2/", (14986, 5203, 5203), 128, f"{R}/data/pherc1451_vol/2")
md = glob.glob(f"{R}/data/pherc1451_surfaces_v3/pherc1451_surfaces_v3/surfaces/*/{UNIT}-on-*.tifxyz")[0]; xyz = [tifffile.imread(f"{md}/{c}.tif").astype(np.float32) for c in "xyz"]; Vm = xyz[0] != -1
Pm = (np.stack(xyz, -1) - 1.5) / 4; Pm[~Vm] = 0; Nm = L.normals(Pm, Vm, sigma=1.0); gh, gw = Vm.shape; h, w = (gh - 1) * 20, (gw - 1) * 20; f_slab = f"{SC}/{UNIT}_slab.npy"; f_val = f"{SC}/{UNIT}_valid.npy"
if not os.path.exists(f_val):
    slab = np.lib.format.open_memmap(f_slab, mode="w+", dtype=np.uint8, shape=(K, h, w)); valid = np.zeros((h, w), bool); ks = torch.arange(KMIN, KMAX + 1, device=dev).float() * (9.6 / 9.596); t0 = time.time()
    for ty in range(0, h, T):
        for tx in range(0, w, T):
            th, tw = min(T, h - ty), min(T, w - tx); mr = np.repeat(((ty + np.arange(th)) / 20.0)[:, None], tw, 1).astype(np.float32); mc = np.repeat(((tx + np.arange(tw)) / 20.0)[None], th, 0).astype(np.float32)
            ok = cv2.remap(Vm.astype(np.float32), mc, mr, cv2.INTER_LINEAR) > 0.999
            if not ok.any(): continue
            p = torch.from_numpy(cv2.remap(Pm, mc, mr, cv2.INTER_LINEAR)).to(dev); n = cv2.remap(Nm, mc, mr, cv2.INTER_LINEAR); n = torch.from_numpy(n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)).to(dev); okc = torch.from_numpy(ok).to(dev)
            vals = V.sample(p[okc][None] + ks[:, None, None] * n[okc][None]); out = torch.zeros(K, th, tw, device=dev); out[:, okc] = vals; slab[:, ty:ty + th, tx:tx + tw] = out.clamp(0, 200).round().byte().cpu().numpy(); valid[ty:ty + th, tx:tx + tw] = ok
        print(f"slab rows {ty}/{h} | {time.time() - t0:.0f}s | chunks fetched {V.fetched}", flush=True)
    slab.flush(); np.save(f_val, valid)
slab = np.load(f_slab, mmap_mode="r"); valid = np.load(f_val); i0s = list(range(0, K - 15, STEP)); kc = [KMIN + i + 7.5 for i in i0s]; print("slab", slab.shape, "valid %.3f = %.1f cm2" % (valid.mean(), valid.sum() * 9.6e-4 ** 2), "| depths", len(i0s), flush=True)
if not os.path.exists(f"{SC}/{UNIT}_offsets.json"):
    os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
    import a2_common as AC, teacher_model
    model, _ = AC.load_model(train=False); wv = np.hanning(TILE + 2)[1:-1]; HW = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).cuda(); vp = np.pad(valid, TILE, mode="reflect"); n0, n1 = vp.shape; pos = [(y, x) for y in range(0, n0 - TILE + 1, 128) for x in range(0, n1 - TILE + 1, 128) if vp[y:y + TILE, x:x + TILE].any()]
    @torch.no_grad()
    def run(v):
        acc = torch.zeros(n0, n1, device=dev); ws = torch.zeros(n0, n1, device=dev)
        for s in range(0, len(pos), 24):
            x = torch.stack([v[:, y:y + TILE, x_:x_ + TILE] for y, x_ in pos[s:s + 24]]).float()
            with torch.autocast("cuda", dtype=torch.bfloat16): pr = model(teacher_model.robust_mad(x[:, None]))[:, 0].float().sigmoid()
            for (y, x_), p_ in zip(pos[s:s + 24], pr): acc[y:y + TILE, x_:x_ + TILE] += p_ * HW; ws[y:y + TILE, x_:x_ + TILE] += HW
        return ((acc / ws.clamp_min(1e-6))[TILE:TILE + h, TILE:TILE + w] * 255).round().byte().cpu().numpy()
    out = {d: np.lib.format.open_memmap(f"{SC}/{UNIT}_maps_{d}.npy", mode="w+", dtype=np.uint8, shape=(len(i0s), h, w)) for d in ("up", "down")}; t0 = time.time()
    for j, i0 in enumerate(i0s):
        ct = torch.from_numpy(np.ascontiguousarray(slab[i0:i0 + 16])).cuda()
        for d in ("up", "down"): c = ct if d == "up" else ct.flip(0); out[d][j] = run(F.pad(c[None].float(), (TILE, TILE, TILE, TILE), mode="reflect")[0].byte()[AC.FWD]) * valid
        print(f"depth {j + 1}/{len(i0s)} k {kc[j]:+.1f} | {time.time() - t0:.0f}s | ink share up {float((out['up'][j] > 127).sum()) / valid.sum():.3f} down {float((out['down'][j] > 127).sum()) / valid.sum():.3f}", flush=True)
    for d in out: out[d].flush()
    json.dump(dict(i0=i0s, k_centre=kc), open(f"{SC}/{UNIT}_offsets.json", "w")); del model; torch.cuda.empty_cache()
import a1447_lib as LIB
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = {d: np.load(f"{SC}/{UNIT}_maps_{d}.npy", mmap_mode="r") for d in ("up", "down")}; nets = {f: LIB.LSM.load(f) for f in ("foldA", "foldB")}; frames = [(y, x) for y in range(0, h - 1023, 512) for x in range(0, w - 1023, 512) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]; res = dict(k_centre=kc, frames=len(frames), per={})
for d in M:
    res["per"][d] = []
    for j in range(len(kc)):
        m = np.asarray(M[d][j]); Tm = torch.from_numpy(m).cuda().float() / 255; a = np.array([LIB.lscore(nets["foldA"], Tm[y:y + 1024, x:x + 1024]) for y, x in frames]); b = np.array([LIB.lscore(nets["foldB"], Tm[y:y + 1024, x:x + 1024]) for y, x in frames])
        res["per"][d].append(dict(ink=float((m[valid] > 127).mean()), mean_resp=float(m[valid].mean() / 255), lsA=float(a.mean()), lsB=float(b.mean()), lsA15=float((a >= 0.15).mean()), lsA10=float((a >= 0.10).mean()), lsA_max=float(a.max()), lsA_frames=a.tolist())); print(d, f"k {kc[j]:+.1f}", {k_: round(v, 3) for k_, v in res["per"][d][-1].items() if k_ != "lsA_frames"}, flush=True)
json.dump(res, open(f"{O}/any_{UNIT}.json", "w")); um = np.array(kc) * 9.6
Tm_ = [f"Depth scan around released surface {UNIT} of PHerc. 1451 ({valid.sum() * 9.6e-4 ** 2:.1f} cm2, {len(frames)} frames of 1 cm). Offsets in um from the released surface along its normal.", "", "| Offset (um) | order | ink share | letter score A / B (mean) | frames >= 0.10 | >= 0.15 | max |", "|---|---|---|---|---|---|---|"]
for j in range(len(kc)):
    for d in M: r = res["per"][d][j]; Tm_.append(f"| {um[j]:+.0f} | {d} | {r['ink']:.3f} | {r['lsA']:+.3f} / {r['lsB']:+.3f} | {r['lsA10']:.0%} | {r['lsA15']:.0%} | {r['lsA_max']:+.3f} |")
open(f"{O}/any_{UNIT}.md", "w").write("\n".join(Tm_) + "\n")
fig, ax = plt.subplots(1, 3, figsize=(18, 5), facecolor="white"); col = dict(up="tab:blue", down="tab:orange")
for d in M:
    ax[0].plot(um, [r["ink"] for r in res["per"][d]], color=col[d], label=d); ax[1].plot(um, [r["lsA"] for r in res["per"][d]], color=col[d], label=f"{d}: mean"); ax[1].plot(um, [r["lsA15"] for r in res["per"][d]], color=col[d], ls="--", label=f"{d}: share of frames >= 0.15")
ax[0].set_title("share of the surface argus marks as ink"); ax[1].set_title("letter score over 1 cm frames"); row = h // 2; best = max(M, key=lambda d: max(r["lsA"] for r in res["per"][d])); xs = np.stack([np.asarray(M[best][j][row - 2:row + 3]).mean(0) for j in range(len(kc))]); ax[2].imshow(xs, aspect="auto", cmap="gray", extent=[0, w * 9.6e-4, um[-1], um[0]]); ax[2].set_title(f"argus response along row {row} (order {best}): depth vs position (cm)")
for a_ in ax[:2]: a_.set_xlabel("offset from the released surface (um)"); a_.legend(fontsize=8); a_.axvline(0, color="k", lw=0.5)
fig.suptitle(f"PHerc. 1451, released surface {UNIT}: depth scan with argus-v3 (no labels)"); fig.tight_layout(); fig.savefig(f"{O}/any_{UNIT}.png", dpi=75); print("done", UNIT)
