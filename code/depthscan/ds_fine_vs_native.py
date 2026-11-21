"""Is a fine scan reduced to 9.6 um a valid input for argus-v3? (2026-11-20) PHerc0841 w00 has the same published surface on its native
9.366 um scan (argus AUC 0.92 against the team labels) and on its 2.403 um scan (mesh '...-2.403um-t2', same grid). We sample level 2 of
the fine scan (9.612 um) on the label grid at 16 planes of 9.6 um along the normal, centred -6..+6 planes from the surface (to allow for
a depth offset between the two registrations), in both depth orders, run argus (256 px tiles, no augmentation) and compare AUC / AP
against the labels (evaluation only) with the native-scan map on the same pixels.
usage: ds_fine_vs_native.py -> outputs/depthscan/fine_vs_native_0841.md / .json"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F, cv2, tifffile
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/depthscan"; TILE = 256; dev = "cuda"
for p in ("code/scorer_loss", "code/unread", "code/depthscan"): sys.path.insert(0, f"{R}/{p}")
os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
import a2_common as AC, teacher_model, a1447_lib as LIB, ds_lib as L, ds_vol
V = ds_vol.Vol(ds_vol.BKT + "PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/2/", (3781, 7618, 7618), 128, f"{R}/data/pherc0841_fine_vol/2")
MD = f"{R}/data/pherc0841_mesh/w00_fine_t2"; xyz = np.stack([tifffile.imread(f"{MD}/{c}.tif").astype(np.float32) for c in "xyz"], -1); Vm = (xyz[..., 0] > 0) & (xyz[..., 2] > 8); Pm = (xyz - 1.5) / 4; Pm[~Vm] = 0; Nm = L.normals(Pm, Vm, sigma=1.0)
D = f"{R}/data/pherc0841_w00"; lab = np.load(f"{D}/lab96.npy") > 0.5; msk = np.load(f"{D}/mask96.npy") > 0; H, W = lab.shape; S96 = 9.366 / 9.6; (oy, ox) = json.load(open(f"{D}/maps/crop.json"))["origin"]; nat = np.zeros((H, W), np.float32); a = np.load(f"{D}/maps/argus256.npy").astype(np.float32); hh, ww = min(a.shape[0], H - oy), min(a.shape[1], W - ox); nat[oy:oy + hh, ox:ox + ww] = a[:hh, :ww]   # the map grid is the crop from (oy, ox), padded past the array edge
KS = np.arange(-14, 15); slab = np.zeros((len(KS), H, W), np.uint8); valid = np.zeros((H, W), bool); ks = torch.from_numpy(KS).to(dev).float() * (9.6 / 9.612)
for ty in range(0, H, 512):
    for tx in range(0, W, 512):
        th, tw = min(512, H - ty), min(512, W - tx); mr = np.repeat(((((ty + np.arange(th)) + 0.5) / S96 - 0.5) * 0.05)[:, None], tw, 1).astype(np.float32); mc = np.repeat(((((tx + np.arange(tw)) + 0.5) / S96 - 0.5) * 0.05)[None], th, 0).astype(np.float32)
        ok = cv2.remap(Vm.astype(np.float32), mc, mr, cv2.INTER_LINEAR) > 0.999
        if not ok.any(): continue
        p = torch.from_numpy(cv2.remap(Pm, mc, mr, cv2.INTER_LINEAR)).to(dev); n = cv2.remap(Nm, mc, mr, cv2.INTER_LINEAR); n = torch.from_numpy(n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)).to(dev); okc = torch.from_numpy(ok).to(dev)
        out = torch.zeros(len(KS), th, tw, device=dev); out[:, okc] = V.sample(p[okc][None] + ks[:, None, None] * n[okc][None]); slab[:, ty:ty + th, tx:tx + tw] = out.clamp(0, 200).round().byte().cpu().numpy(); valid[ty:ty + th, tx:tx + tw] = ok
valid &= slab[14] > 0; print("fine-scan slab", slab.shape, "valid share %.3f" % valid.mean(), "| chunks fetched", V.fetched, flush=True)
model, _ = AC.load_model(train=False); wv = np.hanning(TILE + 2)[1:-1]; HW = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).cuda(); vp = np.pad(valid, TILE, mode="reflect"); n0, n1 = vp.shape; pos = [(y, x) for y in range(0, n0 - TILE + 1, 128) for x in range(0, n1 - TILE + 1, 128) if vp[y:y + TILE, x:x + TILE].any()]
@torch.no_grad()
def run(c):
    v = F.pad(c[None].float(), (TILE, TILE, TILE, TILE), mode="reflect")[0].byte()[AC.FWD]; acc = torch.zeros(n0, n1, device=dev); ws = torch.zeros(n0, n1, device=dev)
    for s in range(0, len(pos), 24):
        x = torch.stack([v[:, y:y + TILE, x_:x_ + TILE] for y, x_ in pos[s:s + 24]]).float()
        with torch.autocast("cuda", dtype=torch.bfloat16): pr = model(teacher_model.robust_mad(x[:, None]))[:, 0].float().sigmoid()
        for (y, x_), p_ in zip(pos[s:s + 24], pr): acc[y:y + TILE, x_:x_ + TILE] += p_ * HW; ws[y:y + TILE, x_:x_ + TILE] += HW
    return (acc / ws.clamp_min(1e-6))[TILE:TILE + H, TILE:TILE + W].cpu().numpy() * valid
m2 = msk & valid; ms = np.zeros_like(m2); ms[::2, ::2] = m2[::2, ::2]; yl = lab[ms]; nets = LIB.LSM.load("foldA"); frames = [(y, x) for y in range(0, H - 1023, 512) for x in range(0, W - 1023, 512) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]
def score(M): Tm = torch.from_numpy(M.astype(np.float32)).cuda(); ls = np.array([LIB.lscore(nets, Tm[y:y + 1024, x:x + 1024]) for y, x in frames]); return dict(auc=float(roc_auc_score(yl, M[ms])), ap=float(average_precision_score(yl, M[ms])), ink=float((M[valid] > 0.5).mean()), ls=float(ls.mean()), ls15=float((ls >= 0.15).mean()))
res = {"native 9.366 um scan (same pixels)": score(nat * valid)}; T = [f"PHerc0841 w00, pixels covered by both scans: {valid.mean():.0%} of the map, labelled area {m2.sum() * 9.6e-4 ** 2:.2f} cm2, {len(frames)} frames of 1 cm.", "", "| Input to argus | AUC vs team labels | AP | ink share | letter score (mean) | frames >= 0.15 |", "|---|---|---|---|---|---|"]
for c in (-6, -3, 0, 3, 6):
    ct = torch.from_numpy(slab[c + 14 - 8:c + 14 + 8]).to(dev)
    for order in ("up", "down"):
        M = run(ct if order == "up" else ct.flip(0)); res[f"fine scan reduced to 9.6 um, centre {c:+d} planes, order {order}"] = score(M)
        if c == 0: np.save(f"{D}/maps/argus256_fine_{order}.npy", M.astype(np.float16))
for k, r in res.items(): T.append(f"| {k} | {r['auc']:.3f} | {r['ap']:.3f} | {r['ink']:.3f} | {r['ls']:+.3f} | {r['ls15']:.0%} |")
json.dump(res, open(f"{O}/fine_vs_native_0841.json", "w"), indent=1); open(f"{O}/fine_vs_native_0841.md", "w").write("\n".join(T) + "\n"); print("\n".join(T))
