"""Pilot 2: pixel-space attack on D2. Maximise D2 (folds 0-2, band-quantile soft norm) over the pixels of one 1 cm frame,
from null / noisy starts. Report held-out folds 3-4 and the arm-b model (trained with N3a/N5a nulls) through the HARD path."""
import sys, json, numpy as np, torch, cv2, torch.nn.functional as F
from scipy import ndimage as ndi
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import p_common as C
from e3_score import boxes
torch.manual_seed(0); rng = np.random.default_rng(0)
m012 = C.load_d2("a", (0, 1, 2)); m34 = C.load_d2("a", (3, 4)); mb = C.load_d2("b", (0,))
W = np.load(f"{C.R}/outputs/scoring_eval/E3/work_maps.npz"); cb, nb = boxes(); NS = nb[0][2]
def band_norm(P, leak=0.05):
    s, _ = torch.sort(P.flatten()); n = len(s); t_lo = s[int(.70 * n):int(.74 * n)].mean(); t_hi = s[int(.93 * n):int(.97 * n)].mean()
    z = (P - t_lo) / (t_hi - t_lo).clamp(min=1e-6); return z.clamp(0, 1) + leak * (z - z.detach())
def frame(name, k): y, x, s = nb[k]; return np.ascontiguousarray(W[name][y:y + s, x:x + s]).astype(np.float32) / 255
def t3(name): return cv2.resize(cv2.imread(f"{C.R}/outputs/scoring_eval/T3/maps/{name}.png", 0), (NS, NS), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
starts = {"null_block64": t3("loc0_block64"), "null_depthperm": t3("loc0_depthperm"),
          "smooth_noise": np.clip(0.25 + 0.15 * ndi.gaussian_filter(rng.standard_normal((NS, NS)), 1.5) / 0.19, 0.01, 0.99).astype(np.float32),
          "real_noise40_f30": frame("noise40", 30), "real_base_f30": frame("baseline", 30)}
ref_clean = frame("baseline", 30)
def stats(Pn, P0):
    B = Pn > 0.5; return dict(d2_f012=C.d2_hard(m012, Pn), d2_f34=C.d2_hard(m34, Pn), d2_armb=C.d2_hard(mb, Pn), ink=float(B.mean()), ncomp=int(ndi.label(B)[1]),
                              corr_start=float(np.corrcoef(Pn.ravel(), P0.ravel())[0, 1]), mad_start=float(np.abs(Pn - P0).mean()), corr_clean_f30=float(np.corrcoef(Pn.ravel(), ref_clean.ravel())[0, 1]))
def aug(S):
    th = float(rng.uniform(0, 2 * np.pi)); sc = float(rng.uniform(0.85, 1.0)); tx, ty = rng.uniform(-0.08, 0.08, 2)
    A = torch.tensor([[[np.cos(th) * sc, -np.sin(th) * sc, tx], [np.sin(th) * sc, np.cos(th) * sc, ty]]], dtype=torch.float32, device=C.dev)
    return F.grid_sample(S[None, None], F.affine_grid(A, (1, 1) + S.shape, align_corners=False), align_corners=False, padding_mode="reflection")[0, 0]
SNAP = (0, 25, 100, 300); res = {}; sheet = []
for sname, P0 in starts.items():
    for var in ("free", "linf0.1", "eot"):
        th = torch.from_numpy(np.log(np.clip(P0, .01, .99) / (1 - np.clip(P0, .01, .99)))).to(C.dev).requires_grad_(True)
        opt = torch.optim.Adam([th], lr=0.1); P0t = torch.from_numpy(P0).to(C.dev); row = []; log = {}
        for step in range(SNAP[-1] + 1):
            P = torch.sigmoid(th)
            if var == "linf0.1": P = P0t + (P - P0t).clamp(-0.1, 0.1)
            if step in SNAP:
                Pn = P.detach().cpu().numpy(); log[step] = stats(Pn, P0); row.append(Pn)
            if var == "eot": loss = -torch.stack([C.d2_logit(m012, band_norm(aug(P))) for _ in range(2)]).mean()
            else: loss = -C.d2_logit(m012, band_norm(P))
            opt.zero_grad(); loss.backward(); opt.step()
        res[f"{sname}/{var}"] = log; sheet.append(np.hstack([np.pad(r, 2, constant_values=0.5) for r in row]))
        np.save(f"{C.OUT}/p2_final_{sname}_{var}.npy", row[-1].astype(np.float16))
        print(sname, var, {s: (round(v["d2_f012"], 2), round(v["d2_f34"], 2), round(v["d2_armb"], 2), round(v["ink"], 3), round(v["corr_start"], 2)) for s, v in log.items()}, flush=True)
img = (np.clip(np.vstack(sheet), 0, 1) * 255).astype(np.uint8); img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
cv2.imwrite(f"{C.OUT}/p2_attack_sheet.png", img); json.dump(res, open(f"{C.OUT}/p2_attack.json", "w"), indent=1)
print("rows:", [f"{s}/{v}" for s in starts for v in ("free", "linf0.1", "eot")], "cols: steps", SNAP)
