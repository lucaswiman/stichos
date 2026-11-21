"""Depth scan analysis (2026-11-20). Inputs: slab + argus maps at every depth in both depth orders (ds_slab.py, ds_argus.py), human labels of
w058 and w060 (evaluation only), w060's own argus map. Offsets are in planes of 9.6 um from the published w058 surface along its normal +n.
 A  alignment: which slab plane matches each plane of the label author's own render (so k = 0 really is the labelled surface, and which order is physical)
 B  per offset and order: ink share, AUC / AP against the w058 labels, letter score over 1 cm frames (LetterSeg fold A and B)
 C  tuning curve: mean argus response at labelled ink / labelled no-ink pixels of w058 per offset
 D  w060 read through the scan: for each window pixel the point where its normal meets the published w060 surface; the scan value there
    (interpolated between scanned depths) against w060's human labels and against w060's own argus map
usage: ds_analyze.py [TAG=""] -> outputs/depthscan/scan<TAG>.json / .md / .png"""
import sys, os, json, numpy as np, torch, cv2
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.spatial import cKDTree
R = "/home/lucaswiman/personal/scrollprize"; SC = f"{R}/data/pherc1447_scan"; O = f"{R}/outputs/depthscan"; TAG = sys.argv[1] if len(sys.argv) > 1 else ""
for p in ("code/depthscan", "code/unread"): sys.path.insert(0, f"{R}/{p}")
import ds_lib as L, a1447_lib as LIB
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
wj = json.load(open(f"{O}/window.json")); y0, x0, h, w = wj["y0"], wj["x0"], wj["h"], wj["w"]; off = json.load(open(f"{SC}/offsets{TAG}.json")); kc = np.array(off["k_centre"]); i0s = off["i0"]
M = {d: np.load(f"{SC}/maps_{d}{TAG}.npy", mmap_mode="r") for d in ("up", "down")}; valid = np.load(f"{SC}/valid.npy"); slab = np.load(f"{SC}/w058_slab.npy", mmap_mode="r"); KMIN = -84
D58 = f"{R}/data/pherc1447_ymn_w058"; lab = np.load(f"{D58}/lab96.npy")[y0:y0 + h, x0:x0 + w] > 0.5; msk = np.load(f"{D58}/mask96.npy")[y0:y0 + h, x0:x0 + w] > 0; msk &= valid
res = dict(k_centre=kc.tolist()); T = []
# A alignment
ct = np.load(f"{D58}/ct96.npy", mmap_mode="r"); sub = (slice(512, h - 512, 8), slice(512, w - 512, 8)); vs = valid[sub]; S = np.stack([np.asarray(slab[i][sub])[vs].astype(np.float32) for i in range(slab.shape[0])]); A = []
for j in range(16):
    a = np.asarray(ct[y0:y0 + h, x0:x0 + w, j][sub])[vs].astype(np.float32); c = [float(np.corrcoef(a, s)[0, 1]) for s in S]; A.append((int(np.argmax(c)) + KMIN, float(np.max(c))))
res["alignment"] = A; up = A[-1][0] > A[0][0]
T += ["### A. Alignment with the label author's render", "", "Best-matching slab plane (offset k, correlation) for each of the 16 planes of the label author's render, in the order the ink models need: " + ", ".join(f"{k:+d} ({c:.2f})" for k, c in A) + f". So the labelled surface sits at k = {np.mean([k for k, _ in A]):+.1f} and the physical order is **{'up (+n)' if up else 'down (-n)'}**.", ""]
print(T[-2], flush=True)
# B per offset
nets = {f: LIB.LSM.load(f) for f in ("foldA", "foldB")}; frames = [(y, x) for y in range(0, h - 1023, 384) for x in range(0, w - 1023, 384) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]; ms = np.zeros_like(msk); ms[::2, ::2] = msk[::2, ::2]; yl = lab[ms]
B = {d: [] for d in M}
for d in M:
    for j in range(len(kc)):
        m = np.asarray(M[d][j]); p = m[ms]; Tm = torch.from_numpy(m).cuda().float() / 255; ls = {f: np.array([LIB.lscore(n, Tm[y:y + 1024, x:x + 1024]) for y, x in frames]) for f, n in nets.items()}
        B[d].append(dict(ink=float((m[valid] > 127).mean()), auc=float(roc_auc_score(yl, p)), ap=float(average_precision_score(yl, p)), ink_at_ink=float(m[ms][yl].mean() / 255), ink_at_bg=float(m[ms][~yl].mean() / 255),
                         lsA=float(ls["foldA"].mean()), lsB=float(ls["foldB"].mean()), lsA15=float((ls["foldA"] >= 0.15).mean()), lsB15=float((ls["foldB"] >= 0.15).mean()), lsA10=float((ls["foldA"] >= 0.10).mean()), lsA_frames=ls["foldA"].tolist()))
        print(d, f"k {kc[j]:+.1f}", {k: round(v, 3) for k, v in B[d][-1].items() if k != "lsA_frames"}, flush=True)
res["per_offset"] = B; res["frames"] = len(frames); res["label_base_rate"] = float(yl.mean())
T += [f"### B. Per depth ({len(frames)} frames of 1 cm; labelled area of w058: {msk.sum() * 9.6e-4 ** 2:.2f} cm2, ink share of it {yl.mean():.3f})", "", "| Offset (planes of 9.6 um) | Offset (um) | order | ink share | AUC vs w058 labels | AP | argus at labelled ink | at labelled no-ink | letter score A | B | frames >= 0.15 (A) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for j in range(len(kc)):
    for d in M: b = B[d][j]; T.append(f"| {kc[j]:+.1f} | {kc[j] * 9.6:+.0f} | {d} | {b['ink']:.3f} | {b['auc']:.3f} | {b['ap']:.3f} | {b['ink_at_ink']:.3f} | {b['ink_at_bg']:.3f} | {b['lsA']:+.3f} | {b['lsB']:+.3f} | {b['lsA15']:.2f} |")
T.append("")
# D w060 through the scan
P, V, sc = L.mesh("w058"); N = L.normals(P, V); Q, VQ, _ = L.mesh("w060"); q2 = cv2.resize(Q, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR); v2 = cv2.resize(VQ.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) > 0.999
qi = np.argwhere(v2); tree = cKDTree(q2[v2].astype(np.float64)); st = 4; mr, mc = L.grid96_to_mesh(y0, x0, h, w, sc); mr, mc = mr[::st, ::st], mc[::st, ::st]
p = cv2.remap(np.where(V[..., None], P, 0), mc, mr, cv2.INTER_LINEAR).astype(np.float64); n = cv2.remap(N, mc, mr, cv2.INTER_LINEAR).astype(np.float64); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; ok = valid[::st, ::st].copy()
pf, nf = p[ok], n[ok]; t = np.zeros(len(pf))
for _ in range(3):
    dd, ii = tree.query(pf + t[:, None] * nf, workers=16); dv = q2[v2][ii] - pf; t = (dv * nf).sum(1); side = np.linalg.norm(dv - t[:, None] * nf, axis=1)
hit = side < 2.5; kh = t * L.PITCH / 9.6   # offset of the w060 surface in planes of 9.6 um
gr = qi[ii] / 2.0 / sc; r60 = np.round((gr[:, 0] + 0.5) * L.S96 - 0.5).astype(int); c60 = np.round((gr[:, 1] + 0.5) * L.S96 - 0.5).astype(int)   # w060 9.6 um grid
D60 = f"{R}/data/pherc1447_ymn_w060"; lab60 = np.load(f"{D60}/lab96.npy") > 0.5; msk60 = np.load(f"{D60}/mask96.npy") > 0; (oy, ox) = json.load(open(f"{D60}/maps/crop.json"))["origin"]; own = np.load(f"{D60}/maps/argus256.npy").astype(np.float32)
inb = hit & (r60 >= 0) & (c60 >= 0) & (r60 < lab60.shape[0]) & (c60 < lab60.shape[1]) & (kh > kc.min()) & (kh < kc.max()); r60, c60 = np.clip(r60, 0, lab60.shape[0] - 1), np.clip(c60, 0, lab60.shape[1] - 1)
yy, xx = np.argwhere(ok).T * st; fj = np.interp(kh, kc, np.arange(len(kc))); j0 = np.clip(np.floor(fj).astype(int), 0, len(kc) - 2); fr = fj - j0
def scan_at(d, shift=0.0):
    f2 = np.interp(kh + shift, kc, np.arange(len(kc))); a0 = np.clip(np.floor(f2).astype(int), 0, len(kc) - 2); f = f2 - a0; out = np.zeros(len(kh), np.float32)
    for a in np.unique(a0[inb]):
        s = inb & (a0 == a); m0 = np.asarray(M[d][a])[yy[s], xx[s]].astype(np.float32); m1 = np.asarray(M[d][a + 1])[yy[s], xx[s]].astype(np.float32); out[s] = ((1 - f[s]) * m0 + f[s] * m1) / 255
    return out
ro, co = r60 - oy, c60 - ox; ino = inb & (ro >= 0) & (co >= 0) & (ro < own.shape[0]) & (co < own.shape[1]); ownv = np.zeros(len(kh), np.float32); ownv[ino] = own[ro[ino], co[ino]]
lm = ino & msk60[r60, c60]; y60 = lab60[r60, c60][lm]
Dres = dict(share_hit=float(hit.mean()), k_hit_pct=[float(v) for v in np.percentile(kh[hit], [5, 50, 95])], labelled_points=int(lm.sum()), label_base_rate=float(y60.mean()), own_auc=float(roc_auc_score(y60, ownv[lm])), own_ap=float(average_precision_score(y60, ownv[lm])))
T += ["### D. The neighbouring wrap w060 read through the scan", "", f"The w058 normals meet the published w060 surface for {hit.mean():.0%} of window pixels, at k = {Dres['k_hit_pct'][1]:+.1f} planes (5-95%: {Dres['k_hit_pct'][0]:+.1f} to {Dres['k_hit_pct'][2]:+.1f}). {lm.sum()} sampled points fall inside w060's labelled area (ink share {y60.mean():.3f}).", "",
      "| Map at the w060 points | AUC vs w060 labels | AP | correlation with w060's own argus map |", "|---|---|---|---|", f"| w060's own argus map (its own published surface, 256 px tiles) | {Dres['own_auc']:.3f} | {Dres['own_ap']:.3f} | 1 |"]
for d in M:
    for shift in (0.0, -12.0, 12.0):
        v = scan_at(d, shift); a = float(roc_auc_score(y60, v[lm])); ap = float(average_precision_score(y60, v[lm])); c = float(np.corrcoef(v[ino], ownv[ino])[0, 1]); Dres[f"{d}_{shift:+.0f}"] = dict(auc=a, ap=ap, corr_own=c)
        T.append(f"| scan from w058, order {d}, at the w060 depth{'' if shift == 0 else f' shifted {shift:+.0f} planes (control)'} | {a:.3f} | {ap:.3f} | {c:.3f} |")
T.append(""); res["w060"] = Dres; print("\n".join(T[-9:]), flush=True)
json.dump(res, open(f"{O}/scan{TAG}.json", "w"), indent=1); open(f"{O}/scan{TAG}.md", "w").write("\n".join(T) + "\n")
# picture: curves + a depth cross-section
fig, ax = plt.subplots(2, 2, figsize=(15, 10), facecolor="white"); um = kc * 9.6; col = dict(up="tab:blue", down="tab:orange")
for d in M:
    ax[0, 0].plot(um, [b["ink_at_ink"] for b in B[d]], color=col[d], label=f"{d}: at labelled ink (w058)"); ax[0, 0].plot(um, [b["ink_at_bg"] for b in B[d]], color=col[d], ls=":", label=f"{d}: at labelled no-ink")
    ax[0, 1].plot(um, [b["auc"] for b in B[d]], color=col[d], label=d); ax[1, 0].plot(um, [b["lsA"] for b in B[d]], color=col[d], label=f"{d}: mean letter score (fold A)"); ax[1, 0].plot(um, [b["lsA15"] for b in B[d]], color=col[d], ls="--", label=f"{d}: share of frames >= 0.15")
for a_, t_ in ((ax[0, 0], "argus response at w058's labelled pixels"), (ax[0, 1], "AUC against the w058 human labels"), (ax[1, 0], "letter score over 1 cm frames")):
    a_.set_title(t_); a_.set_xlabel("offset from the published w058 surface along its normal (um)"); a_.legend(fontsize=8); a_.axvline(0, color="k", lw=0.5); a_.axvline(Dres["k_hit_pct"][1] * 9.6, color="g", lw=0.5, ls="--")
row = h // 2; d = "up" if up else "down"; xs = np.stack([np.asarray(M[d][j][row - 2:row + 3]).mean(0) for j in range(len(kc))]); ax[1, 1].imshow(xs, aspect="auto", cmap="gray", extent=[0, w * 9.6e-4, um[-1], um[0]]); ax[1, 1].set_title(f"argus response along map row {row} (order {d}): depth vs position"); ax[1, 1].set_xlabel("position along the wrap (cm)"); ax[1, 1].set_ylabel("offset (um)")
fig.tight_layout(); fig.savefig(f"{O}/scan{TAG}.png", dpi=80); print("wrote", f"{O}/scan{TAG}.png")
