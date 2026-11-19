"""Can a handwriting model confirm or reject the weak ink model's strokes? (2026-11-19)
For each region: strokes = pixels where the weak model's map P0 > 0.5 (on non-empty CT). Truth from the standard model's map C: real (C > 0.5) or
not (C < 0.2); pixels in between are left out. Each candidate "confirmer" gives every pixel a value computed from P0 only; we report the
AUROC of that value for real vs not among stroke pixels, and the share of real ink among the strokes it would confirm (top half by value).
usage: confirm_bench.py [regions...]   -> outputs/scorer_loss/confirm_bench.md / .json"""
import sys, json, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw"); sys.path.insert(0, f"{R}/code/scoring_eval/hw/idea4"); sys.path.insert(0, f"{R}/code/scoring_eval/hw/wholemap")
import dense_lib as DL, wtl_lib as WL, pages, holdout as Ho, wm
from cleaner import Cleaner
from sklearn.metrics import roc_auc_score
regs = sys.argv[1:] or ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9"]; dev = "cuda"
CL = Cleaner(load=False).to(dev).eval(); CL.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/idea4/cleaner_v2.pt"))
LM = wm.load_letters()
@torch.no_grad()
def clean_frame(Ps):
    Sx = pages.soft_rank(F.interpolate(Ps[None, None].float(), size=192, mode="area")); acc = 0
    for k in range(4):
        for fl in (False, True):
            v = torch.rot90(Sx, k, (2, 3)); v = v.flip(3) if fl else v
            c = torch.sigmoid(CL(v).float()); c = c.flip(3) if fl else c; acc = acc + torch.rot90(c, -k, (2, 3))
    return F.interpolate(acc / 8, size=1024, mode="bilinear", align_corners=False)[0, 0]
def tiled(P, f, stride=512):
    acc = torch.zeros_like(P); n = torch.zeros_like(P)
    for y in range(0, P.shape[0] - 1023, stride):
        for x in range(0, P.shape[1] - 1023, stride): acc[y:y + 1024, x:x + 1024] += f(P[y:y + 1024, x:x + 1024]); n[y:y + 1024, x:x + 1024] += 1
    return (acc / n.clamp(min=1)).cpu().numpy()
def frame_map(P, fn, stride=128):
    pos = [(y, x) for y in range(0, P.shape[0] - 1023, stride) for x in range(0, P.shape[1] - 1023, stride)]; v = WL.frame_values(P, pos, fn); k = int(np.sqrt(len(pos)))
    g = torch.from_numpy(np.asarray(v, np.float32).reshape(k, k))[None, None]   # value of the frame whose centre is at 512 + i * stride
    full = F.interpolate(F.pad(g, (4, 4, 4, 4), mode="replicate"), size=(k + 8) * stride, mode="bilinear", align_corners=False)[0, 0].numpy(); o = (full.shape[0] - P.shape[0]) // 2
    return full[o:o + P.shape[0], o:o + P.shape[1]]
@torch.no_grad()
def letter_maps(P):
    """letter classifier run over the whole region at its working scale (1024 px -> 192 px), 8 views; returns 'is a letter' and 'strongest letter class' maps."""
    Pt = torch.from_numpy(P).to(dev); n = P.shape[0] * 192 // 1024; Sx = pages.soft_rank(F.interpolate(Pt[None, None], size=n, mode="area")).view(1, 1, n, n); ev = []; cf = []
    for k in range(4):
        for fl in (False, True):
            v = torch.rot90(Sx, k, (2, 3)); v = v.flip(3) if fl else v; p = torch.stack([wm.dense_probs(m, v) for m in LM]).mean(0)
            e = (1 - p[:, 24:25]); c = p[:, :24].max(1, keepdim=True).values
            back = lambda t: torch.rot90(t.flip(3) if fl else t, -k, (2, 3)); ev.append(back(e)); cf.append(back(c))
    up = lambda t: F.interpolate(F.pad(t, (2, 2, 2, 2), mode="replicate"), size=P.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    ev = torch.stack(ev); cf = torch.stack(cf); return up(ev.max(0).values), up(cf.max(0).values), up(ev[0]), up(cf[0])
fn5 = Ho.idea5_fn("idea5_linear"); fnR = Ho.arm_fn("R192")
out = {}
for reg in regs:
    P0 = np.load(f"{S}/wtl/P0_{reg}.npy").astype(np.float32); C = DL.canon(reg); ne = np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0
    st = (P0 > 0.5) & ne; yes = st & (C > 0.5); no = st & (C < 0.2); sel = yes | no; y = yes[sel][::17]; Pt = torch.from_numpy(P0).to(dev)
    V = dict(weak_map_value=P0, weak_map_blurred_1mm=cv2.GaussianBlur(P0, (0, 0), 100), weak_map_blurred_0p3mm=cv2.GaussianBlur(P0, (0, 0), 30))
    V["cleaner_v2"] = tiled(Pt, clean_frame); V["idea5_frame_score"] = frame_map(P0, fn5); V["current_scorer_frame_score"] = frame_map(P0, fnR)
    a, b, c, d = letter_maps(P0); V["letter_is_letter_best_view"] = a; V["letter_class_conf_best_view"] = b; V["letter_is_letter_upright"] = c; V["letter_class_conf_upright"] = d
    V["truth_blurred_check"] = cv2.GaussianBlur(C, (0, 0), 10)
    res = dict(stroke_share=float(st.sum() / ne.sum()), real_share=float(yes.sum() / max(1, sel.sum())), n=int(sel.sum()))
    for k, v in V.items():
        s = v[sel][::17]; au = float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else float("nan"); top = s >= np.median(s); res[k] = dict(auroc=au, real_in_top_half=float(y[top].mean()), real_in_bottom_half=float(y[~top].mean()))
    out[reg] = res; print(reg, f"strokes {res['stroke_share']:.3f} of surface, real {res['real_share']:.3f}", {k: round(v["auroc"], 3) for k, v in res.items() if isinstance(v, dict)}, flush=True)
json.dump(out, open(f"{S}/confirm_bench.json", "w"), indent=1)
keys = [k for k in out[regs[0]] if isinstance(out[regs[0]][k], dict)]
L = ["| Confirmer | " + " | ".join(regs) + " | mean |", "|---|" + "---|" * (len(regs) + 1)]
L.insert(0, "AUROC for real vs not-real ink among the weak model's strokes (0.5 = chance)\n")
for k in keys: v = [out[r][k]["auroc"] for r in regs]; L.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {np.nanmean(v):.2f} |")
L += ["", "Share of the weak model's strokes that are real ink: " + ", ".join(f"{r} {out[r]['real_share']:.2f}" for r in regs), "", "Real-ink share of the half of strokes each confirmer ranks highest\n", "| Confirmer | " + " | ".join(regs) + " | mean |", "|---|" + "---|" * (len(regs) + 1)]
for k in keys: v = [out[r][k]["real_in_top_half"] for r in regs]; L.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {np.nanmean(v):.2f} |")
open(f"{S}/confirm_bench.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
