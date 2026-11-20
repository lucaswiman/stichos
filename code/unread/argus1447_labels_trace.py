"""Does the handwriting prior add information the human labels confirm? (PHerc. 1447 w058 / w060, refined labels, EVALUATION ONLY; 2026-11-20)
LetterSeg traces a map in 1 cm frames (its ink-tracing output, the training target of pool_trace.py); frames at stride 512 are averaged
into a whole traced map. Scored against the labels inside the certainty mask (AUC, average precision), whole mask and in the cells where
the baseline argus letter score is <= 0 / >= 0.10 (as argus1447_labels.py): the raw map, its tracing by each LetterSeg fold (neither saw
this scroll), the mean of map and tracing, the tracing of argus on depth-reversed input (control: must stay at chance), and the map merely smoothed (Gaussian blur) or thickened
(grey dilation) at several scales (control: the labels are thick drawn strokes, so plain smoothing may match them better without any letter knowledge).
Also: the letter score of the LABEL drawing itself on frames that are >= 90% labelled, next to the argus map's score on the same frames.
usage: [TRACE_STRIDE=512] [TRACE_HANN=1] [TRACE_SUF=_name] argus1447_labels_trace.py [MAP ...=argus tequila]  -> outputs/scorer_loss/argus1447_labels_trace.md / .json; traced maps in <wrap>/maps/<MAP>_trace<A|B>.npy"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG
nets = dict(A=LSM.load("foldA"), B=LSM.load("foldB")); WR = ("w058", "w060"); MAPS = sys.argv[1:] or ["argus", "tequila"]; GR = ("no letters (argus <= 0)", "letters (argus >= 0.10)", "whole mask"); SIG = (4, 8, 16, 32); DIL = (9, 17, 33)
sys.path.insert(0, f"{R}/code/unread"); import a1447_lib as LIB, cv2
lscore = LIB.lscore; WR = LIB.WR
import os
STRIDE = int(os.environ.get("TRACE_STRIDE", "512")); HANN = os.environ.get("TRACE_HANN", "") == "1"; SUF = os.environ.get("TRACE_SUF", "")   # TRACE_STRIDE=256 TRACE_HANN=1 TRACE_SUF=_h256: overlapping frames blended with a Hann window (no frame seams)
@torch.no_grad()
def trace_map(net, M):
    T = torch.from_numpy(M).cuda(); h, w = M.shape; acc = torch.zeros(h, w, device="cuda"); cnt = torch.zeros(h, w, device="cuda")
    wv = torch.from_numpy(np.hanning(1026)[1:-1].astype(np.float32)).cuda(); WIN = (wv[:, None] * wv[None, :] + 1e-3) if HANN else torch.ones(1024, 1024, device="cuda")
    ys = sorted(set(list(range(0, h - 1023, STRIDE)) + [h - 1024])); xs = sorted(set(list(range(0, w - 1023, STRIDE)) + [w - 1024]))
    for y in ys:
        for x in xs:
            zi = net(PG.soft_rank(F.adaptive_avg_pool2d(T[y:y + 1024, x:x + 1024][None, None], 192)).view(1, 1, 192, 192))[0]
            acc[y:y + 1024, x:x + 1024] += F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0] * WIN; cnt[y:y + 1024, x:x + 1024] += WIN
    return (acc / cnt).cpu().numpy()
DATA = {}; LS = []
for w in WR:
    d = LIB.load(w); D = d["D"]; base, lab, msk, ne = d["base"], d["lab"], d["msk"], d["ne"]; h, wd = base.shape; T = torch.from_numpy(base).cuda(); LT = torch.from_numpy((lab & msk).astype(np.float32)).cuda()
    for y in range(0, h - 1023, 256):
        for x in range(0, wd - 1023, 256):
            if ne[y:y + 1024, x:x + 1024].mean() >= 0.9 and msk[y:y + 1024, x:x + 1024].mean() >= 0.9: LS.append(dict(w=w, y=y, x=x, argus_A=lscore(nets["A"], T[y:y + 1024, x:x + 1024]), argus_B=lscore(nets["B"], T[y:y + 1024, x:x + 1024]), label_A=lscore(nets["A"], LT[y:y + 1024, x:x + 1024]), label_B=lscore(nets["B"], LT[y:y + 1024, x:x + 1024])))
    DATA[w] = dict(D=D, lab=lab, sel=[d["sel"][0], d["sel"][2], d["sel"][3]]); V = {}
    for n in MAPS + ["argus_rev"]:
        M = np.load(f"{D}/maps/{n}.npy").astype(np.float32); V[n] = M
        for f, net in nets.items():
            if n == "argus_rev" and f == "A": continue
            tr = trace_map(net, M); np.save(f"{D}/maps/{n}_trace{f}{SUF}.npy", tr.astype(np.float16)); V[f"{n}, traced fold {f}"] = tr
            if n != "argus_rev": V[f"{n}, mean of map and tracing {f}"] = (M + tr) / 2
        if n != "argus_rev":
            for sg in SIG: V[f"{n}, Gaussian blur sigma {sg} px (control)"] = cv2.GaussianBlur(M, (0, 0), sg)
            for k in DIL: V[f"{n}, grey dilation {k} px (control)"] = cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    DATA[w]["V"] = V; print(w, "done", flush=True)
res = {}
for n in DATA[WR[0]]["V"]:
    res[n] = {}
    for gi, gn in enumerate(GR):
        y = np.concatenate([DATA[w]["lab"][DATA[w]["sel"][gi]] for w in WR]); p = np.concatenate([DATA[w]["V"][n][DATA[w]["sel"][gi]] for w in WR]); res[n][gn] = dict(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)))
    for w in WR: y = DATA[w]["lab"][DATA[w]["sel"][2]]; res[n][w] = float(roc_auc_score(y, DATA[w]["V"][n][DATA[w]["sel"][2]]))
json.dump(dict(results=res, label_frames=LS), open(f"{R}/outputs/scorer_loss/argus1447_labels_trace{SUF}.json", "w"), indent=1)
L = [f"Against the human labels of {' + '.join(LIB.SEGS.values())} (inside the labelled mask): AUC / average precision.", "", "| Map | whole mask | cells with no letters (argus <= 0) | cells with letters (argus >= 0.10) | " + " | ".join(f"AUC {w}" for w in WR) + " |", "|---|---|---|---|" + "---|" * len(WR)]
for n, r in res.items(): L.append(f"| {n} | {r[GR[2]]['auc']:.3f} / {r[GR[2]]['ap']:.3f} | {r[GR[0]]['auc']:.3f} / {r[GR[0]]['ap']:.3f} | {r[GR[1]]['auc']:.3f} / {r[GR[1]]['ap']:.3f} | " + " | ".join(f"{r[w]:.3f}" for w in WR) + " |")
a = lambda k: np.array([d[k] for d in LS]); L += ["", f"Letter score on the {len(LS)} frames (1 cm, stride 256) that are >= 90% labelled: the label drawing itself fold A {a('label_A').mean():+.3f} / fold B {a('label_B').mean():+.3f} (share >= 0.10: {(a('label_A') >= 0.10).mean():.0%} / {(a('label_B') >= 0.10).mean():.0%}); the argus map on the same frames {a('argus_A').mean():+.3f} / {a('argus_B').mean():+.3f} (share >= 0.10: {(a('argus_A') >= 0.10).mean():.0%} / {(a('argus_B') >= 0.10).mean():.0%}); correlation label vs argus score over frames {np.corrcoef(a('label_A'), a('argus_A'))[0, 1]:+.2f} (fold A)."]
open(f"{R}/outputs/scorer_loss/argus1447_labels_trace{SUF}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
