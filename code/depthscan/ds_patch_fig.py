"""Picture of one label-free patch at each step of ds_patch.py (2026-11-20). Reuses its definitions (everything before its main loop).
usage: ds_patch_fig.py [SEED_INDEX=0] -> outputs/viz/depthscan/patch_walkthrough_<i>.png"""
import sys
R = "/home/lucaswiman/personal/scrollprize"; SI = int(sys.argv[1]) if len(sys.argv) > 1 else 0; sys.argv = sys.argv[:1] + ["8"]
exec(open(f"{R}/code/depthscan/ds_patch.py").read().split("res = []; T = [")[0])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
grp, p0n, kseed, nref = seeds[SI]; p0 = torch.from_numpy(p0n).to(dev); nr = torch.from_numpy(np.asarray(nref, np.float32)).to(dev); rg = 8 if grp == 'other depth' else 4; line = p0 + torch.arange(-rg, rg + 1, device=dev).float()[:, None] * nr; p0 = line[int(S.sample(line).argmax())]
n = tensor_normal(p0); X, okn, onn, (ta, tb) = grow(p0, n); P, nrm = flatten(X); pl = (torch.arange(16, device=dev).float() - 7.5) * PX; ct = torch.zeros(16, 1024, 1024, device=dev, dtype=torch.uint8)
for y in range(0, 1024, 256): ct[:, y:y + 256] = V.sample(P[None, y:y + 256] + pl[:, None, None, None] * nrm[None, y:y + 256]).clamp(0, 200).round().byte()
maps = [argus(ct), argus(ct.flip(0))]; ls = [LIB.lscore(nets["foldA"], m) for m in maps]; o = int(np.argmax(ls))
# cross-section through the seed (plane spanned by the normal and the direction around the scroll)
a = torch.arange(-640, 641, device=dev).float(); c = torch.arange(-330, 331, device=dev).float(); pts = p0 + c[:, None, None] * n + a[None, :, None] * ta
xs_ct = V.sample(pts).cpu().numpy(); xs_s = S.sample(pts).cpu().numpy(); rel = X - p0; hs = (rel @ n).cpu().numpy(); A_, B_ = (rel @ ta).cpu().numpy(), (rel @ tb).cpu().numpy()
# where the tracked surface crosses the plane of the cut (b = 0). The middle grid row itself drifts out of that plane as it follows the sheet, so it must not be drawn as if it lay in the cut.
from scipy.interpolate import griddata
acoarse = np.arange(-640, 641, 4.0); hrow = griddata((A_.ravel(), B_.ravel()), hs.ravel(), (acoarse, np.zeros_like(acoarse)), method="linear"); print("middle grid row: distance out of the cut plane, voxels: median %.0f, max %.0f" % (np.median(np.abs(B_[HALF])), np.abs(B_[HALF]).max()))
Sv = S.sample(X); print("grid points on the prediction (value > 127 at the point itself): %.3f; within 1 voxel along the normal: %.3f" % (float((Sv > 127).float().mean()), onn.mean()))
mp = meshes["w058"]["pts"].astype(np.float32) - p0.cpu().numpy(); mb = mp @ tb.cpu().numpy(); selm = np.abs(mb) < 1.5; ma, mc = (mp[selm] @ ta.cpu().numpy()), (mp[selm] @ n.cpu().numpy()); keep = (np.abs(ma) < 640) & (np.abs(mc) < 330); ma, mc = ma[keep], mc[keep]
ci = np.interp(ma, acoarse, np.nan_to_num(hrow, nan=1e6)); dd = np.abs(ci - mc); print("in the cut: tracked surface vs published w058 surface, |difference| voxels: median %.1f, 90th pct %.1f (n=%d)" % (np.median(dd[dd < 1e5]), np.percentile(dd[dd < 1e5], 90), len(dd)))
# human labels brought onto the patch (evaluation only)
Pn = P[::2, ::2].reshape(-1, 3).cpu().numpy().astype(np.float64); lab_img = None; wn = grp if grp in labs else None
if wn:
    m = meshes[wn]; d, i = m["tree"].query(Pn, workers=16); gr = m["idx"][i] / 2.0 / m["sc"]; rr = np.round((gr[:, 0] + 0.5) * L.S96 - 0.5).astype(int); cc = np.round((gr[:, 1] + 0.5) * L.S96 - 0.5).astype(int); lb, mk = labs[wn]; ok = (d < 8) & (rr >= 0) & (cc >= 0) & (rr < lb.shape[0]) & (cc < lb.shape[1])
    lab_img = np.full(len(Pn), 0.5, np.float32); sel = ok.copy(); sel[ok] &= mk[rr[ok], cc[ok]]; lab_img[sel] = lb[rr[sel], cc[sel]]; lab_img = lab_img.reshape(512, 512)
fig, ax = plt.subplots(2, 3, figsize=(18, 11.5), facecolor="white"); um = L.PITCH / 1000
ax[0, 0].imshow(xs_ct, cmap="gray", extent=[-640 * um, 640 * um, 330 * um, -330 * um], aspect="auto"); ax[0, 0].set_ylim(330 * um, -330 * um); ax[0, 0].contour(a.cpu().numpy() * um, c.cpu().numpy() * um, xs_s, levels=[127], colors="deepskyblue", linewidths=0.5); ax[0, 0].plot(ma * um, mc * um, ".", color="lime", ms=2.5); ax[0, 0].plot(acoarse * um, hrow * um, color="red", lw=1.1); ax[0, 0].plot(0, 0, "y*", ms=14)
ax[0, 0].set_title("Steps 1-3. Cut through the scan at the seed (star). Blue: surface prediction.\nRed: the sheet we tracked. Green dots (check only): the published w058 surface.", fontsize=11); ax[0, 0].set_xlabel("mm around the scroll"); ax[0, 0].set_ylabel("mm along the seed's normal")
im = ax[0, 1].imshow(np.where(onn, hs, np.nan) * L.PITCH, cmap="viridis", extent=[-608 * um, 608 * um, 608 * um, -608 * um]); ax[0, 1].set_title(f"Step 3. Height of the tracked sheet above the seed's tangent plane (um).\nWhite = grid points not on a predicted sheet ({1 - onn.mean():.0%}).", fontsize=11); fig.colorbar(im, ax=ax[0, 1], fraction=0.045)
ax[0, 2].imshow(ct[7:9].float().mean(0).cpu().numpy(), cmap="gray"); ax[0, 2].set_title("Steps 4-5. The scan sampled on the flattened sheet\n(middle of the 16 depth planes; 1 x 1 cm)", fontsize=11)
ax[1, 0].imshow(maps[o].cpu().numpy(), cmap="gray", vmin=0, vmax=1); ax[1, 0].set_title(f"Step 6. argus ink map, depth order {o + 1}\nStep 7. letter score {ls[o]:+.3f}", fontsize=11)
ax[1, 1].imshow(maps[1 - o].cpu().numpy(), cmap="gray", vmin=0, vmax=1); ax[1, 1].set_title(f"Step 6. argus ink map, the other depth order\nStep 7. letter score {ls[1 - o]:+.3f}", fontsize=11)
if lab_img is not None: ax[1, 2].imshow(lab_img, cmap="gray", vmin=0, vmax=1); ax[1, 2].set_title(f"Check only: human ink labels of {wn} brought onto the patch\n(grey = not labelled)", fontsize=11)
else: ax[1, 2].axis("off")
for a_ in list(ax[1]) + [ax[0, 2]]: a_.set_xticks([]); a_.set_yticks([])
fig.suptitle(f"One patch grown without a published mesh, PHerc. 1447 (seed {SI}, placed on {grp})", fontsize=13); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{R}/outputs/viz/depthscan/patch_walkthrough_{SI}.png", dpi=75); print("wrote", SI, "letter scores", ls)
# zoom of the cut around the seed, so single sheets can be told apart
an, cn = a.cpu().numpy(), c.cpu().numpy(); sa = np.abs(an) <= 220; sc_ = np.abs(cn) <= 90; fig, ax = plt.subplots(1, 1, figsize=(15, 6.6), facecolor="white")
ax.imshow(xs_ct[np.ix_(sc_, sa)], cmap="gray", extent=[-220 * um, 220 * um, 90 * um, -90 * um], aspect="equal"); ax.contourf(an[sa] * um, cn[sc_] * um, xs_s[np.ix_(sc_, sa)], levels=[127, 256], colors=["deepskyblue"], alpha=0.35)
ax.plot(ma * um, mc * um, "o", color="lime", ms=5, mfc="none", mew=0.8, label="published w058 surface (check only)"); ax.plot(acoarse * um, hrow * um, color="red", lw=1.2, label="sheet we tracked"); ax.plot(0, 0, "y*", ms=16, label="seed")
ax.plot([], [], color="deepskyblue", lw=6, alpha=0.35, label="surface prediction (one band per predicted sheet)"); ax.set_xlim(-220 * um, 220 * um); ax.set_ylim(90 * um, -90 * um); ax.set_xlabel("mm around the scroll"); ax.set_ylabel("mm along the seed's normal"); ax.legend(loc="lower left", fontsize=10)
ax.set_title(f"Zoom of the cut at the seed (PHerc. 1447, seed {SI}): 3.8 mm wide, 1.6 mm deep", fontsize=12); fig.tight_layout(); fig.savefig(f"{R}/outputs/viz/depthscan/patch_cut_zoom_{SI}.png", dpi=80)
