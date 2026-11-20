"""Pictures for the user (2026-11-19): is the label-free update really seeing letters on Scroll 1? For Scroll 1 regions: the weak model
(trained only on PHerc 0814/0841/0009B), the selected label-free update (u2_r1: traced by LetterSeg on region 1, picked by arrangement contrast;
no Scroll 1 labels anywhere), the standard model (public prediction trained WITH Scroll 1 labels) and the region's hand labels.
Crops are chosen by where the hand labels are densest (not by model quality).
usage: model_vs_label.py r9 r8 r5 r3 ...  -> outputs/viz/model_vs_label/{overview.png, crops_<region>.png}"""
import sys, os, json, numpy as np, torch, importlib, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scorer_loss")
import dense_lib as DL
OUTD = f"{R}/outputs/viz/model_vs_label"; CACHE = "/tmp/claude-1000/-home-lucaswiman-personal-scrollprize/a6958616-0678-4e14-9e73-9c0207e21910/scratchpad/maps"; os.makedirs(CACHE, exist_ok=True)
SELS = [("u2_r1", f"{R}/outputs/scorer_loss/A2/ls_s0_rd2_foldA/step100.pt", "label-free, round 2 pick"),
        ("u4q_r2", f"{R}/outputs/scorer_loss/A2_r2/ls_s0_rd4q_foldA/step100.pt", "label-free, round 4 pick (density-gated)"),
        ("pl3_075", f"{R}/outputs/scorer_loss/pool/pl3/step075.pt", "label-free, final pick (pooled loop)")]
NEVER = {"r5", "r8", "r9"}
def maps(reg):
    fw = f"{CACHE}/{reg}_weak.npy"; fs = {k: f"{CACHE}/{reg}_{k}.npy" for k, _, _ in SELS}
    if os.path.exists(f"{CACHE}/{reg}_sel.npy") and not os.path.exists(fs["u2_r1"]): os.rename(f"{CACHE}/{reg}_sel.npy", fs["u2_r1"])
    if not (os.path.exists(fw) and all(os.path.exists(f) for f in fs.values())):
        os.environ["A2_REGION"] = "" if reg == "r1" else reg
        import a2_common; importlib.reload(a2_common); AC = a2_common
        ct, ink, sup, canon, pub = AC.load_data(); v = AC.to_vol(ct); model, tp = AC.load_model(train=False)
        if not os.path.exists(fw): np.save(fw, AC.full_map(model, v).astype(np.float16))
        for k, path, _ in SELS:
            if os.path.exists(fs[k]): continue
            sd = torch.load(path, map_location="cpu")
            for n, p in tp: p.data.copy_(sd[n].to(p.device))
            np.save(fs[k], AC.full_map(model, v).astype(np.float16))
        del v, model; torch.cuda.empty_cache()
    L = np.load(f"{DL.pilot(reg)}/s1_ds4_lab.npz"); ct = np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r")
    return np.load(fw).astype(np.float32), [np.load(fs[k]).astype(np.float32) for k, _, _ in SELS], DL.canon(reg), L["ink"], L["sup"], ct
def labimg(ink, sup):
    im = np.zeros(ink.shape + (3,), np.float32); im[sup & ~ink] = (0.25, 0.32, 0.55); im[sup & ink] = (1, 1, 1); return im
def best_crop(ink, size=1024):
    ii = np.pad(ink.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); n = ink.shape[0]
    pos = [(y, x) for y in range(0, n - size + 1, 64) for x in range(0, n - size + 1, 64)]
    sc = np.array([ii[y + size, x + size] - ii[y, x + size] - ii[y + size, x] + ii[y, x] for y, x in pos]); good = [p for p, s in zip(pos, sc) if s >= 0.97 * sc.max()]
    return good[len(good) // 2]
regs = sys.argv[1:] or ["r9", "r8", "r5"]
res = {r: json.load(open(f"{R}/outputs/scorer_loss/rounds/{r}.json")) for r in regs}
M = {r: maps(r) for r in regs}
from sklearn.metrics import average_precision_score
for r in regs:
    _, _, C, ink, sup, _ = M[r]; idx = np.flatnonzero(sup.ravel()); idx = idx[::max(1, len(idx) // 300000)]; res[r]["_std_ap"] = float(average_precision_score(ink.ravel()[idx], C.ravel()[idx]))
# overview: whole region (3 cm x 3 cm) downsampled
nc = 2 + len(SELS); fig, ax = plt.subplots(len(regs), nc, figsize=(4.5 * nc, 4.6 * len(regs)), facecolor="white")
ax = np.atleast_2d(ax)
for i, r in enumerate(regs):
    W, SS, C, ink, sup, ct = M[r]; d = res[r]
    cols = [(W, f"weak model (never saw Scroll 1)\nhand-label AP {d['start']['lab_ap']:.2f}, agreement {d['start']['all']:.2f}")]
    cols += [(S_, f"{lab}\nhand-label AP {d[k]['lab_ap']:.2f}, agreement {d[k]['all']:.2f}") for S_, (k, _, lab) in zip(SS, SELS)]
    cols += [(C, f"standard model (trained WITH Scroll 1 labels)\nreference, hand-label AP {d.get('_std_ap', float('nan')):.2f}")]
    for j, (im, t) in enumerate(cols):
        ax[i, j].imshow(cv2.resize(im, (768, 768), interpolation=cv2.INTER_AREA), cmap="gray", vmin=0, vmax=1); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[i, j].set_title(t, fontsize=10)
    ax[i, 0].set_ylabel(f"Scroll 1 region {r[1:]}" + ("\n(never traced)" if r in NEVER else "\n(traced)"), fontsize=12)
fig.suptitle("Whole regions, 3 x 3 cm, ink probability (white = ink)", fontsize=13); fig.tight_layout(); fig.savefig(f"{OUTD}/overview.png", dpi=110); plt.close(fig)
# zoomed crops: 1 cm where the hand labels are densest
for r in regs:
    W, SS, C, ink, sup, ct = M[r]; y, x = best_crop(ink); sl = (slice(y, y + 1024), slice(x, x + 1024)); d = res[r]
    ctm = np.asarray(ct[sl][:, :, 6:10]).astype(np.float32).mean(-1); lo, hi = np.percentile(ctm[ctm > 0], [1, 99]) if (ctm > 0).any() else (0, 1)
    panels = [((ctm - lo) / (hi - lo + 1e-6), "CT (mean of middle depth planes)"), (W[sl], "weak model")] + [(S_[sl], lab.replace(" (density-gated)", "")) for S_, (_, _, lab) in zip(SS, SELS)] + [(C[sl], "standard model (Scroll 1 labels)"), (labimg(ink[sl], sup[sl]), "hand labels\n(white ink, blue background, black unlabelled)")]
    fig, ax = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.9), facecolor="white")
    for a_, (im, t) in zip(ax, panels):
        a_.imshow(im, cmap="gray", vmin=0, vmax=1); a_.set_title(t, fontsize=11); a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f"Scroll 1 region {r[1:]}{' (never traced)' if r in NEVER else ''}, 1 x 1 cm crop at ({y}, {x}) chosen where hand labels are densest", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{OUTD}/crops_{r}.png", dpi=100); plt.close(fig)
print("wrote", OUTD)
