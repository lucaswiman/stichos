"""Follow-up to why_r1.py: per-tile AUROC (not prevalence-dependent) with label counts, the cross-region comparison of weight updates, and a
picture sheet of chosen tiles (CT, starting map, after each kind of adaptation, the standard model's map, labels)."""
import sys, os, json, numpy as np, torch, cv2
from sklearn.metrics import roc_auc_score
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; REG = {"region 1": ("A2", "pilot"), "region 2": ("A2_r2", "pilot_r2")}; OUTD = sys.argv[1] if len(sys.argv) > 1 else "/tmp"
def auc(P, ink, sup):
    idx = np.flatnonzero(sup.ravel())
    if len(idx) < 2000: return np.nan, 0, np.nan
    idx = np.random.default_rng(0).choice(idx, min(len(idx), 60000), replace=False); y = ink.ravel()[idx] > 0
    return (np.nan if y.mean() < 0.02 or y.mean() > 0.98 else roc_auc_score(y, P.ravel()[idx])), int((sup > 0).sum()), float(y.mean())
RUNS = {"real labels": ["oracle_s0"], "Idea 5, no anchor": ["i5_s0", "i5_s1", "i5_s2"], "Idea 5 + coarse agreement": ["i5_s0_cons", "i5_s1_cons", "i5_s2_cons", "i5_s3_cons"], "pseudo-labels": ["pl_s0", "pl_s1"]}
G = lambda f: np.array([[f(y, x) for x in range(0, 3072, 512)] for y in range(0, 3072, 512)])
for reg, (A, pd) in REG.items():
    L = np.load(f"{S}/{pd}/s1_ds4_lab.npz"); ink, sup = L["ink"], L["sup"]; P0 = np.load(f"{S}/{A}/none/map000.npy").astype(np.float32); T = lambda P: G(lambda y, x: auc(P[y:y + 512, x:x + 512], ink[y:y + 512, x:x + 512], sup[y:y + 512, x:x + 512])[0])
    print(f"\n===== {reg}: labelled pixels per tile (thousands), ink share of labelled"); print(np.round(G(lambda y, x: (sup[y:y + 512, x:x + 512] > 0).sum() / 1000)).astype(int)); print(np.round(G(lambda y, x: float((ink[y:y + 512, x:x + 512] > 0)[sup[y:y + 512, x:x + 512] > 0].mean()) if (sup[y:y + 512, x:x + 512] > 0).sum() > 2000 else np.nan), 2))
    T0 = T(P0); print("start: tile AUROC (0.5 = chance)"); print(np.round(T0, 2))
    if os.path.exists(f"{S}/{pd}/canon.npy") or reg == "region 1":
        canon = np.load(f"{S}/{pd}/canon.npy").astype(np.float32) if reg != "region 1" else cv2.resize(cv2.imread("/home/lucaswiman/personal/scrollprize/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        print("standard model's map: tile AUROC"); print(np.round(T(canon), 2))
    for name, rs in RUNS.items():
        d = [T(np.load(f"{S}/{A}/{r}/map100.npy").astype(np.float32)) - T0 for r in rs if os.path.exists(f"{S}/{A}/{r}/map100.npy")]
        if d: print(f"{name}: change of tile AUROC"); print(np.round(np.nanmean(d, 0), 2))
base = torch.load("/home/lucaswiman/personal/scrollprize/outputs/scoring_eval/L3/ckpt/main/step01200.pt", map_location="cpu", weights_only=True)["model"]
def dv(A, r):
    sd = torch.load(f"{S}/{A}/{r}/step100.pt", map_location="cpu"); return torch.cat([(sd[k].float() - base[k].float()).flatten() for k in sd])
cos = lambda a, b: float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
D = {(reg, r): dv(A, r) for reg, (A, _) in REG.items() for r in ("oracle_s0", "i5_s0", "i5_s1", "i5_s2", "i5_s0_cons", "i5_s1_cons", "pl_s0", "pl_s1") if os.path.exists(f"{S}/{A}/{r}/step100.pt")}
print("\n===== cosine between weight updates")
for a, b in ((("region 1", "i5_s0"), ("region 1", "i5_s1")), (("region 2", "i5_s0"), ("region 2", "i5_s1")), (("region 1", "i5_s0"), ("region 2", "i5_s0")), (("region 1", "i5_s1"), ("region 2", "i5_s1")), (("region 1", "oracle_s0"), ("region 2", "oracle_s0")), (("region 1", "pl_s0"), ("region 2", "pl_s0")), (("region 1", "pl_s0"), ("region 1", "pl_s1")), (("region 1", "i5_s0_cons"), ("region 2", "i5_s0_cons")), (("region 1", "i5_s0"), ("region 1", "pl_s0")), (("region 2", "i5_s0"), ("region 2", "pl_s0"))):
    print("  %s %s vs %s %s: %+.2f" % (*a, *b, cos(D[a], D[b])))
print("real-label update with the pseudo-label direction removed (what labels add beyond self-training), cosine with the Idea 5 update:")
for reg in REG:
    o, p = D[(reg, "oracle_s0")], (D[(reg, "pl_s0")] + D[(reg, "pl_s1")]) / 2; res = o - p * torch.dot(o, p) / torch.dot(p, p)
    print("  %s: Idea 5 no anchor %s | with coarse agreement %s | share of the real-label update that is not along pseudo-labels: %.2f" % (reg, " ".join("%+.2f" % cos(D[(reg, r)], res) for r in ("i5_s0", "i5_s1", "i5_s2")), " ".join("%+.2f" % cos(D[(reg, r)], res) for r in ("i5_s0_cons", "i5_s1_cons")), float(res.norm() / o.norm())))
# picture sheet
def sheet(reg, tiles, fn):
    A, pd = REG[reg]; L = np.load(f"{S}/{pd}/s1_ds4_lab.npz"); ink, sup = L["ink"], L["sup"]; ct = np.load(f"{S}/{pd}/s1_ds4_16pl.npy", mmap_mode="r")
    canon = np.load(f"{S}/{pd}/canon.npy").astype(np.float32) if reg != "region 1" else cv2.resize(cv2.imread("/home/lucaswiman/personal/scrollprize/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    cols = [("CT (mean of planes)", None), ("start", f"{S}/{A}/none/map000.npy"), ("Idea 5 no anchor", f"{S}/{A}/i5_s1/map100.npy"), ("Idea 5 + anchor", f"{S}/{A}/i5_s1_cons/map100.npy"), ("pseudo-labels", f"{S}/{A}/pl_s0/map100.npy"), ("real labels", f"{S}/{A}/oracle_s0/map100.npy"), ("standard model", "canon"), ("labels", "lab")]
    maps = {n: (np.load(f).astype(np.float32) if f not in (None, "canon", "lab") else None) for n, f in cols}; rows = []
    for (ty, tx) in tiles:
        y, x = ty * 512, tx * 512; im = []
        for n, f in cols:
            if f is None: c = np.asarray(ct[y:y + 512, x:x + 512]).mean(-1); c = np.clip((c - np.percentile(c, 1)) / max(np.percentile(c, 99) - np.percentile(c, 1), 1e-6), 0, 1)
            elif f == "canon": c = canon[y:y + 512, x:x + 512]
            elif f == "lab": c = np.where(sup[y:y + 512, x:x + 512] > 0, np.where(ink[y:y + 512, x:x + 512] > 0, 1.0, 0.0), 0.45)
            else: c = maps[n][y:y + 512, x:x + 512]
            c = cv2.resize((np.clip(c, 0, 1) * 255).astype(np.uint8), (300, 300), interpolation=cv2.INTER_AREA); c = cv2.copyMakeBorder(c, 22, 2, 2, 2, cv2.BORDER_CONSTANT, value=40); cv2.putText(c, n if ty == tiles[0][0] and tx == tiles[0][1] else f"row {ty} col {tx}" if f is None else "", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1); im.append(c)
        rows.append(np.hstack(im))
    cv2.imwrite(fn, np.vstack(rows)); print("wrote", fn)
sheet("region 1", [(0, 3), (1, 4), (2, 4), (1, 2), (1, 1)], f"{OUTD}/why_r1_tiles.png"); sheet("region 2", [(0, 3), (0, 4), (1, 3), (0, 2), (1, 1)], f"{OUTD}/why_r2_tiles.png")
