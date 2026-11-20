"""Whole-segment overviews of the three best unread segments + how accurately the letter model traces each map there (2026-11-20).
Overview rows: raw CT, published argus-v3 (384 px tiles), the mean of two models that never trained on the scroll (tequila + ink9um, 128 px
tiles), our weak model. Tracing: LetterSeg (foldA, foldB) traces a map on 1 cm frames (stride 256, >= 80% non-empty); share of traced ink
(>= 0.6) that lies on the published argus map > 0.5 (a reference, not truth), the traced share of the area and the reference ink share.
usage: top_unread_overview.py -> outputs/viz/top_unread/<segment>_overview.png, outputs/scorer_loss/top_unread_trace.json"""
import sys, os, json, numpy as np, cv2, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import letterseg as LSM, pages as PG
OUTD = f"{R}/outputs/viz/top_unread"; AG = json.load(open(f"{R}/outputs/scorer_loss/top_unread_agree.json")); nets = [LSM.load(t) for t in ("foldA", "foldB")]
SEGS = {"pherc0211_lines123": ("PHerc0211_20261028201525", "PHerc. 211, segment crop1711-lines123"), "pherc0343_w047": ("PHerc0343_20261007213123", "PHerc. 343, segment w047-w048"), "pherc1447_0702": ("PHerc1447_20250702235910", "PHerc. 1447, segment 20250702235910")}
@torch.no_grad()
def trace(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0]
res = {}
for seg, (pubkey, title) in SEGS.items():
    D = f"{R}/data/{seg}"; org = json.load(open(f"{D}/maps/crop.json"))["origin"]; maps = {n: np.load(f"{D}/maps/{n}.npy").astype(np.float32) for n in ("argus128", "tequila", "ink9um", "weak")}; h, w = maps["weak"].shape
    ct = np.load(f"{D}/ct96.npy", mmap_mode="r"); ctm = np.zeros((h, w), np.float32); sub = np.asarray(ct[org[0]:org[0] + h, org[1]:org[1] + w, 6:10]).astype(np.float32).mean(-1); ctm[:sub.shape[0], :sub.shape[1]] = sub; ne = ctm > 0
    pub = np.load(f"{R}/data/unread_preds/maps96/{pubkey}_argus.npy").astype(np.float32); y0, x0 = org[0] + AG[seg]["align_dy"], org[1] + AG[seg]["align_dx"]; P = np.zeros((h, w), np.float32); hh, ww = min(h, pub.shape[0] - y0), min(w, pub.shape[1] - x0); P[:hh, :ww] = pub[y0:y0 + hh, x0:x0 + ww]; np.save(f"{D}/maps/pub_argus.npy", P.astype(np.float16))
    ys, xs = np.nonzero(ne); sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)); lo, hi = np.percentile(ctm[ne], [1, 99]); ind = (maps["tequila"] + maps["ink9um"]) / 2; ind = np.where(ne, ind, 0)
    rows = [(np.clip((ctm - lo) / (hi - lo), 0, 1), "raw CT (middle depth planes)", 1.0), (P, "published argus-v3 (384 px tiles)", 1.0), (ind, "mean of tequila and ink9um: 128 px tiles, never trained on this scroll", float(np.percentile(ind[ne], 99.7))), (maps["weak"], "our weak model (hand-labelled fragments only)", float(np.percentile(maps["weak"][ne], 99.7)))]
    H, W = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start; fig, ax = plt.subplots(len(rows), 1, figsize=(20, 20 * H / W * len(rows) + 0.45 * len(rows) + 0.5), facecolor="white")
    for a, (im, lab, vmax) in zip(ax, rows):
        a.imshow(cv2.resize(im[sl], (W // 3, H // 3), interpolation=cv2.INTER_AREA), cmap="gray", vmin=0, vmax=vmax); a.set_title(lab, fontsize=11); a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{title} (unread): whole segment, {W * 9.6e-4:.1f} x {H * 9.6e-4:.1f} cm", fontsize=13); fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(f"{OUTD}/{seg}_overview.png", dpi=70); plt.close(fig)
    frames = [(y, x) for y in range(0, h - 1023, 256) for x in range(0, w - 1023, 256) if ne[y:y + 1024, x:x + 1024].mean() >= 0.8]; C = torch.from_numpy(P > 0.5).cuda(); NE = torch.from_numpy(ne).cuda(); res[seg] = {}
    for n, M in maps.items():
        T = torch.from_numpy(M).cuda(); a = b = c = d = 0
        for net in nets:
            for y, x in frames:
                s2 = (slice(y, y + 1024), slice(x, x + 1024)); ti = (trace(net, T[s2]) >= 0.6) & NE[s2]; a += int((ti & C[s2]).sum()); b += int(ti.sum()); c += int((C[s2] & NE[s2]).sum()); d += int(NE[s2].sum())
        res[seg][n] = dict(precision=a / max(b, 1), traced_share=b / d, ref_share=c / d, recall=a / max(c, 1))
    print(seg, f"{len(frames)} frames, reference ink share {c / d:.3f} | traced ink on the reference: " + ", ".join(f"{n} {v['precision']:.2f} (traces {v['traced_share']:.3f} of the area)" for n, v in res[seg].items()), flush=True)
json.dump(res, open(f"{R}/outputs/scorer_loss/top_unread_trace.json", "w"), indent=1)
