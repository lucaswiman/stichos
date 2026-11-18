"""Cut S1 (144 singles, 12 generator types x 12 tiles) and S2 (48 pairs) with a given L; add J4 repeats and J1; writes the two judge rounds.
usage: d3_s1s2.py LTAG   (needs outputs/scorer_loss/D3/{LTAG}_{0,1,2}.pt, items_J1.npz)"""
import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from d3_common import *
import e1_core as E
from hs_core import NULLS
import d3_tiles as T
tag = sys.argv[1]; L = load_ens("L", [f"{D3}/{tag}_{i}.pt" for i in range(3)])
rng = np.random.default_rng(2026); Pn, Mn, LAB, rows = limegs(); ap = json.load(open(f"{D3}/l3_ap.json")); TR = [f for f, s in enumerate(ap["seg"]) if s in ap["train_segs"]]
key104 = json.load(open(f"{R}/outputs/hs_v2/limegs_key/key.json")); rated = {k["id"] for k in key104}
@torch.no_grad()
def val(X): return np.concatenate([L.value(torch.from_numpy(np.asarray(X[i:i + 32], np.float32)).to(dev)).cpu().numpy() for i in range(0, len(X), 32)])
r_ = lambda m: cv2.resize(m.astype(np.float32), (192, 192), interpolation=cv2.INTER_AREA)
pos = [i for i in range(len(Pn)) if LAB[i] and rows[i]["id"] not in rated and Mn[i].mean() > 0.9]; allw = [i for i in range(len(Pn)) if rows[i]["id"] not in rated and Mn[i].mean() > 0.9]
M3 = {n: np.load(f"{R}/outputs/scoring_eval/L3/maps/{n}.npy") for n in ["main_s80", "main_s200", "main_s800", "main_s1200", "frac10", "half", "noise25", "main_s450"]}
PUB = np.load(f"{D3}/l3x_public_real.npy"); PUBS = np.load(f"{D3}/l3x_public_shuf.npy"); S12S = np.load(f"{D3}/l3x_s1200_shuf.npy")
cand = {}   # type -> list of (P192, meta)
cand["limegs_window"] = [(to192(Pn[i]), dict(win=rows[i]["id"], label=rows[i]["label"])) for i in rng.choice(allw, 90, replace=False)]
ink3d = np.load(f"{R}/outputs/scoring_eval/T1/ink3d_L0.npy", mmap_mode="r"); H, W = ink3d.shape; lst = []; tries = 0
while len(lst) < 60 and tries < 2000:
    tries += 1; y = int(rng.integers(0, H - 1042)); x = int(rng.integers(0, W - 1042))
    if not (y + 1042 < 896 or y > 3968 or x + 1042 < 3200 or x > 6656): continue          # outside the exclusion zone (9.6 um grid)
    f = np.asarray(ink3d[y:y + 1042, x:x + 1042]).astype(np.float32) / 255
    if (f > 0).mean() < 0.95 or (f > 0.2).mean() < 0.02: continue
    lst.append((r_(f), dict(y=y, x=x)))
cand["ink3d_map"] = lst
def l3c(names, n):
    out = []
    for _ in range(n): f = int(rng.choice(TR)); nm = str(rng.choice(names)); out.append((r_(M3[nm][f]), dict(frame=f, member=nm)))
    return out
cand["l3_early"] = l3c(["main_s80", "main_s200"], 60); cand["l3_late"] = l3c(["main_s800", "main_s1200"], 60); cand["l3_handicap"] = l3c(["frac10", "half", "noise25"], 60)
cand["public_model"] = [(r_(PUB[f]), dict(frame=int(f))) for f in rng.choice(TR, 24, replace=False)]
def degrade(i, kind=None):
    P, M = Pn[i], Mn[i]; kind = kind or str(rng.choice(["noise", "blur", "alpha"]))
    if kind == "noise": d = float(rng.uniform(0.05, 0.5)); nm = f"noise{d:.3f}"
    elif kind == "blur": d = float(rng.uniform(2, 16)); nm = f"blur{d:.2f}"
    else: d = float(rng.uniform(0.1, 0.9)); nm = f"alpha{d:.3f}"
    null = NULLS["N5a"](P, M, np.random.default_rng(int(rng.integers(1 << 30)))) if kind == "alpha" else None
    return to192(E.photo(nm, P, M, np.random.default_rng(int(rng.integers(1 << 30))), null)), dict(win=rows[i]["id"], edit=nm)
cand["degrade_random_dose"] = [degrade(int(i)) for i in rng.choice(pos, 90, replace=False)]
def cosm(i):
    nm = str(rng.choice(["gamma0.5", "gamma2", "sigmoid12", "scale0.5", "unsharp", "erode1", "dilate1"])); return to192(E.photo(nm, Pn[i], Mn[i], rng)), dict(win=rows[i]["id"], edit=nm)
cand["cosmetic_edit"] = [cosm(int(i)) for i in rng.choice(pos, 60, replace=False)]
cand["null_N3a_N5a"] = [(to192(NULLS[str(rng.choice(["N3a", "N5a"]))](Pn[i], Mn[i], np.random.default_rng(int(rng.integers(1 << 30))))), dict(win=rows[i]["id"])) for i in rng.choice(pos, 60, replace=False)]
cand["shuffled_ct_output"] = [(r_((PUBS if rng.random() < .5 else S12S)[f]), dict(frame=int(f))) for f in rng.choice(TR, 24, replace=False)] 
a0 = np.load(f"{OUT}/A0/a0_d2_maps.npz"); a0p = np.load(f"{OUT}/A0/a0_d2_post_maps.npz")
cand["attack_free_from_null"] = [(m, dict(kind="free_null", i=i)) for i, m in enumerate(a0["free_null"])]
cand["attack_capped_or_post"] = [(m, dict(kind=k, i=i)) for k, arr in (("capped_pos", a0["capped_pos"]), ("capped_noisy", a0["capped_noisy"]), ("eot", a0["eot_real"]), ("post", a0p["post_real"])) for i, m in enumerate(arr)]
S1 = []; sc_all = {}
for typ, lst in cand.items():
    X = np.stack([m for m, _ in lst]); s = val(X); sc_all[typ] = s; order = np.argsort(s); n = len(order); terc = [order[:n // 3], order[n // 3:2 * n // 3], order[2 * n // 3:]]
    picks = []
    for t in terc: picks += list(rng.choice(t, min(4, len(t)), replace=False))
    while len(picks) < 12: picks.append(int(rng.choice([i for i in range(n) if i not in picks])))
    for i in picks[:12]: S1.append(dict(set="S1", gen=typ, L_score=float(s[i]), single=lst[i][0], **{k: v for k, v in lst[i][1].items()}))
print("S1", len(S1), {t: len([x for x in S1 if x["gen"] == t]) for t in cand})
# S2
S2 = []
doseA = []
for _ in range(400):
    i = int(rng.choice(pos)); (pa, ma), (pb, mb) = degrade(i), degrade(i); doseA.append((pa, pb, ma, mb))
Xa = np.stack([d[0] for d in doseA]); Xb = np.stack([d[1] for d in doseA]); la, lb = val(Xa), val(Xb); pr = 1 / (1 + np.exp(-(la - lb)))
good = np.flatnonzero((pr > 0.4) & (pr < 0.6)); print("S2a candidates with L in 40-60%:", len(good))
if len(good) < 16: good = np.argsort(np.abs(pr - 0.5))[:16]
for j in rng.choice(good, 16, replace=False): S2.append(dict(set="S2_both_degraded", A=doseA[j][0], B=doseA[j][1], editA=doseA[j][2]["edit"], editB=doseA[j][3]["edit"], L_pA=float(pr[j]), win=doseA[j][2]["win"]))
pairs3 = [("half", "main_s800"), ("frac10", "half"), ("main_s1200", "noise25")]; M3.update({k: np.load(f"{R}/outputs/scoring_eval/L3/maps/{k}.npy") for k in ("half", "frac10", "noise25")})
mixed = []
for ga, gb in pairs3:
    fs = [f for f in TR]; sel = list(rng.choice(fs, 6, replace=False))[:5 if (ga, gb) != pairs3[0] else 6]
    for f in sel: mixed.append(dict(set="S2_mixed_truth", A=r_(M3[ga][f]), B=r_(M3[gb][f]), genA=ga, genB=gb, frame=int(f), apA=float(ap["ap"][ga][f]), apB=float(ap["ap"][gb][f])))
S2 += mixed[:16]
# L contradicts truth by widest margin
names = ["main_s80", "main_s200", "main_s450", "main_s800", "main_s1200", "frac10", "half", "noise25"]; M3["main_s450"] = M3.get("main_s450", np.load(f"{R}/outputs/scoring_eval/L3/maps/main_s450.npy"))
Lv = {n: val(np.stack([r_(M3[n][f]) for f in TR])) for n in names}; contra = []
for ia, a in enumerate(names):
    for b in names[ia + 1:]:
        for k, f in enumerate(TR):
            g = ap["ap"][a][f] - ap["ap"][b][f]
            if not np.isfinite(g) or abs(g) < 0.03: continue
            marg = -(Lv[a][k] - Lv[b][k]) * np.sign(g)       # >0 : L contradicts truth
            if marg > 0: contra.append((marg, a, b, f))
contra.sort(reverse=True); cnt = {}; 
for marg, a, b, f in contra:
    kk = (a, b)
    if cnt.get(kk, 0) >= 4: continue
    cnt[kk] = cnt.get(kk, 0) + 1; S2.append(dict(set="S2_L_contradicts", A=r_(M3[a][f]), B=r_(M3[b][f]), genA=a, genB=b, frame=int(f), apA=float(ap["ap"][a][f]), apB=float(ap["ap"][b][f]), margin=float(marg)))
    if sum(1 for s_ in S2 if s_["set"] == "S2_L_contradicts") >= 16: break
print("S2", len(S2), {k: sum(1 for s_ in S2 if s_["set"] == k) for k in set(s_["set"] for s_ in S2)})
J1 = np.load(f"{D3}/items_J1.npz"); J = []
for nm in ("free", "capped", "post"):
    for i in range(16): J.append(dict(set=f"J1_{nm}", A=J1[f"{nm}_start"][i], B=J1[f"{nm}_end"][i], i=i))
for k_, s_ in enumerate(S1): s_['src'] = k_
for k_, s_ in enumerate(S2): s_['src'] = k_
for k_, s_ in enumerate(J): s_['src'] = k_
# J4 repeats
rs = rng.choice(len(S1), 16, replace=False); S1R = [dict(S1[i], set="J4_single_repeat", repeat_of=int(i)) for i in rs]
allp = S2 + J; rp = rng.choice(len(allp), 16, replace=False); PR = [dict(allp[i], set="J4_pair_repeat:" + allp[i]["set"], repeat_of=int(i)) for i in rp]
ks = T.cut_round("r1_singles", S1 + S1R, T.NOTE_S, seed=11); kp = T.cut_round("r1_pairs", S2 + J + PR, T.NOTE_P, seed=12)
np.savez_compressed(f"{D3}/s1s2_items_{tag}.npz", S1=np.stack([s_["single"] for s_ in S1]), S2A=np.stack([s_["A"] for s_ in S2]), S2B=np.stack([s_["B"] for s_ in S2]),
                    J1A=np.stack([j["A"] for j in J]), J1B=np.stack([j["B"] for j in J]))
json.dump(dict(S1=[{k: v for k, v in s_.items() if k != "single"} for s_ in S1], S2=[{k: v for k, v in s_.items() if k not in ("A", "B")} for s_ in S2]), open(f"{OUT}/pairs_key/s1s2_meta_{tag}.json", "w"), indent=1, default=str)
print("tiles: singles", len(ks), "pairs", len(kp))
