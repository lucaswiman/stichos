"""S1.2 analysis on R0: per-level truth/score table + attention readout."""
import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/joint_unroll")
import s16_lib as L
C = L.C; E = C.E
from e3_score import full_sig
y0, x0, sz = L.R0; M = f"{C.S1}/maps"
shifts = [-23, -12, 0, 12, 24]
P = {s: np.load(f"{M}/R0_s{s}.npy") for s in shifts}; A = {s: np.load(f"{M}/R0_s{s}_attn.npz") for s in shifts}
truth = L.Truth(y0, x0, sz); d2m = C.d2_models(); n = int(round(sz * C.SC))
def windows(): return [(i, j, 64) for i in range(0, n - 64 + 1, 10) for j in range(0, n - 64 + 1, 10)]
W = windows()
rows = []
for s in shifts:
    Pn = P[s]; Pw = cv2.resize(Pn, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    tm = truth.metrics(Pn)
    d2f = C.d2_logit_np(d2m, E.rank_maps_eq(Pw, np.ones(Pw.shape, bool))[1])
    d2w = C.d2_frame_scores(d2m, Pw, W).mean(); b2 = np.mean([full_sig(np.ascontiguousarray(Pw[i:i + h, j:j + h]), np.ones((h, h), bool), False, 0.0)["B2"] for i, j, h in W])
    t10 = C.letter_t10(Pw, [(0, 0, n)])[0]
    rows.append(dict(shift=s, AP=tm["AP"], r_ink3d=tm["r_ink3d"], sameness=float(np.corrcoef(Pn[::2, ::2].ravel(), P[0][::2, ::2].ravel())[0, 1]), ink=float((Pn > 0.5).mean()), D2_frame=d2f, D2_win16=float(d2w), B2_win16=float(b2), T10=t10))
    print(rows[-1], flush=True)
base = [r for r in rows if r["shift"] == 0][0]
md = ["| shift | label AP | 3D-ink r | sameness (Pearson with shift 0) | ink frac | D2 (94 px frame) | D2 (16 win of 64 px) | B2 (16 win) | T10 (frame) |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows: md.append(f"| {r['shift']:+d} | {r['AP']:.4f} | {r['r_ink3d']:.4f} | {r['sameness']:.4f} | {r['ink']:.3f} | {r['D2_frame']:.2f} | {r['D2_win16']:.2f} | {r['B2_win16']:.3f} | {r['T10']:.3f} |")
# responsiveness: noise-20 unit = AP -0.0225, r -0.029 ; half unit
resp = [(r["shift"], base["AP"] - r["AP"], base["r_ink3d"] - r["r_ink3d"]) for r in rows if r["shift"] != 0]
responsive = any(dap >= 0.01125 or dr >= 0.0145 for _, dap, dr in resp)
md.append(""); md.append("Loss vs shift 0 (AP, r): " + "; ".join(f"{s:+d}: {dap:+.4f}, {dr:+.4f}" for s, dap, dr in resp) + f"  (half noise-20 unit: AP 0.01125, r 0.0145) -> responsive = {responsive}")
# attention slopes
q = 4; ink0 = cv2.resize(P[0], (sz // q, sz // q), interpolation=cv2.INTER_AREA)
sh = np.array(shifts, float); res = {}
for cell_px in (512, 256):
    c = cell_px // q; k = (sz // q) // c; slopes = []; inkc = []
    for i in range(k):
        for j in range(k):
            sl = (slice(i * c, (i + 1) * c), slice(j * c, (j + 1) * c))
            if (ink0[sl] > 0.5).mean() < 0.05: continue
            e = np.array([A[s]["expd"][sl].mean() for s in shifts]); slopes.append(np.polyfit(sh, e, 1)[0])
    slopes = np.array(slopes); res[cell_px] = dict(n=len(slopes), median=float(np.median(slopes)) if len(slopes) else None, frac_le_m07=float((slopes <= -0.7).mean()) if len(slopes) else None)
md.append(""); md.append("Attention readout (slope of expected depth index vs shift, cells with >=5% baseline ink): " + json.dumps(res))
md.append("Mean expected depth index per level: " + ", ".join(f"{s:+d}: {A[s]['expd'].mean():.2f} (peak w {A[s]['peak'].mean():.3f})" for s in shifts))
tracks = res[512]["n"] and res[512]["frac_le_m07"] >= 0.7
md.append(f"attention tracks physical depth (>=70% of 512 px cells slope <= -0.7): {bool(tracks)}")
open(f"{C.S1}/s12_table.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
json.dump(dict(rows=rows, attn=res, responsive=bool(responsive), tracks=bool(tracks)), open(f"{C.S1}/s12.json", "w"), indent=1, default=float)
