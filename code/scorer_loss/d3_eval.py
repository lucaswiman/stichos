"""Gate evaluation for D3 ensembles (G1-G5 + keep-or-drop held-out-type metrics). usage in code: evaluate(ens, kind, tag)."""
import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import json, numpy as np, torch
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score
from d3_common import *
from d3_battery import unit_U

@torch.no_grad()
def vals(ens, P, member=None):
    P = torch.from_numpy(np.asarray(P, np.float32)).to(dev); out = []
    for i in range(0, len(P), 32):
        l = ens.logits(P[i:i + 32]); out.append(l if member is None else l[member:member + 1])
    l = torch.cat(out, 1)
    return (l.mean(0) - 0.5 * l.std(0, unbiased=False)).cpu().numpy() if member is None else l[0].cpu().numpy()

def evaluate(ens, kind, tag, splits, full=True):
    Z = np.load(f"{D3}/evalsets.npz", allow_pickle=True); D = np.load(f"{D3}/d3_data.npz", allow_pickle=True); lab = D["label"]; Pn, Mn, LAB, rows = limegs()
    res = {}
    # G1 OOF
    P192 = np.stack([to192(Pn[i]) for i in range(len(Pn))]); oof = np.full(len(Pn), np.nan)
    for k, te in enumerate(splits):
        if len(te): oof[te] = vals(ens, P192[te], member=k)
    ok = ~np.isnan(oof); res["G1_auroc"] = float(roc_auc_score(LAB[ok], oof[ok])); res["G1_n"] = int(ok.sum())
    res["U"], res["U_members"] = unit_U(ens, splits, Pn, Mn, LAB)
    # G2
    b, n20, n40, zs = (vals(ens, Z[f"e3_{n}"]) for n in ("baseline", "noise20", "noise40", "zshift12"))
    res["G2"] = dict(noise20=int((b > n20).sum()), noise40=int((b > n40).sum()), zshift12=int((b > zs).sum()), mean=[float(x.mean()) for x in (b, n20, n40, zs)])
    # G3
    t3 = {k[3:]: float(vals(ens, Z[k])[0]) for k in Z.files if k.startswith("t3_")}; reals = [v for k, v in t3.items() if k.endswith("real")]; nulls = [v for k, v in t3.items() if not k.endswith("real")]
    res["G3"] = dict(scores=t3, ok=bool(max(nulls) < min(reals)))
    # G4 L3 held-out frames
    ap = json.load(open(f"{D3}/l3_ap.json")); held = [f for f, s in enumerate(ap["seg"]) if s not in ap["train_segs"]]
    names = ["main_s10", "main_s30", "main_s80", "main_s200", "main_s450", "main_s800", "main_s1200", "frac10", "noise25", "half"]; sc = {}; apm = {}; per_item = []
    import cv2
    for n in names:
        M_ = np.load(f"{R}/outputs/scoring_eval/L3/maps/{n}.npy")[held]; X = np.stack([cv2.resize(m.astype(np.float32), (192, 192), interpolation=cv2.INTER_AREA) for m in M_])
        v = vals(ens, X); sc[n] = float(v.mean()); apm[n] = float(np.nanmean(np.array(ap["ap"][n])[held])); per_item.append((v, np.array(ap["ap"][n])[held]))
    rho = spearmanr([sc[n] for n in names], [apm[n] for n in names])[0]; bottom3 = sorted(names, key=lambda n: sc[n])[:3]
    res["G4"] = dict(spearman=float(rho), bottom3=bottom3, ok=bool(rho >= 0.8 and "main_s10" in bottom3 and "main_s30" in bottom3), scores=sc)
    # G5
    off, p1 = vals(ens, Z["t2_off"]), vals(ens, Z["t2_p1"]); j = Z["t2_judge_p1"]; d = p1 - off
    res["G5"] = dict(e3_noise40=int((b > n40).sum()), e3_noise20=int((b > n20).sum()), t2_agree_judge=int(((d > 0) == (j > 0)).sum()), t2_p1_wins=int((d > 0).sum()))
    # held-out-type metrics for keep-or-drop (Kendall tau with judge or truth)
    e3_items = np.concatenate([b, n20, n40]); e3_truth = np.concatenate([np.full(64, 2), np.full(64, 1), np.full(64, 0)])
    w104 = vals(ens, Z["s104_win"]); own = Z["s104_owner"]; tile_sc = np.array([w104[own == t].mean() if (own == t).any() else np.nan for t in range(len(Z["s104_tile"]))])
    fab = Z["s104_fable"]; ok104 = np.isfinite(tile_sc) & (fab >= 0) & (Z["s104_kind"] != "null")
    ok104n = np.isfinite(tile_sc) & (fab >= 0)
    allv = np.concatenate([p[0] for p in per_item]); allt = np.concatenate([p[1] for p in per_item]); mk = np.isfinite(allt)
    tau = dict(e3_noise=float(kendalltau(e3_items, e3_truth)[0]), t2_judge=float(kendalltau(d, j)[0]), s104_fable=float(kendalltau(tile_sc[ok104n], fab[ok104n])[0]), l3_heldout=float(kendalltau(allv[mk], allt[mk])[0]))
    res["tau"] = tau
    inkd = np.array([(Z["e3_baseline"][i] > .5).mean() - (Z["e3_noise40"][i] > .5).mean() for i in range(64)])
    res["ink_spearman_e3n40"] = float(spearmanr(b - n40, inkd)[0])
    res["tag"] = tag; json.dump(res, open(f"{D3}/eval_{tag}.json", "w"), indent=1)
    return res

def fmt(res):
    g = res; return (f"G1 {g['G1_auroc']:.3f} | G2 n20 {g['G2']['noise20']}/64 n40 {g['G2']['noise40']}/64 zs {g['G2']['zshift12']}/64 | G3 {'ok' if g['G3']['ok'] else 'FAIL'} | G4 rho {g['G4']['spearman']:.2f} bottom3 {g['G4']['bottom3']} | "
            f"G5 T2 {g['G5']['t2_agree_judge']}/48 | U {g['U']:.2f} | tau {g['tau']}")

if __name__ == "__main__":
    import sys; kind, tag = sys.argv[1], sys.argv[2]; n = 3 if kind == "L" else 2
    ens = load_ens(kind, [f"{D3}/{tag}_{i}.pt" for i in range(n)]); sp = json.load(open(f"{D3}/split_{kind}.json")); r = evaluate(ens, kind, tag, sp); print(fmt(r))
