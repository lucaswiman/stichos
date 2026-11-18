"""Shared evaluator for scorer ideas. A scorer supplies per-map, per-frame scores for group s1 (Scroll 1) and/or o3 (three other scrolls).
Truth = per-frame label AP. Reported per set:
  map  = concordance over pairs of maps whose frame-mean AP differs by >= 0.01 (the E4/E6 gate statistic)
  frm  = concordance over (frame, map pair) with per-frame |dAP| >= 0.02, pooled over frames (more pairs, more sensitive)
  knobs = number of sweep knobs (of 5) whose score-picked setting is within 0.01 AP of the best
usage as a library: import bench; bench.report("name", {"s1": arr[n,64], "o3": arr[n,48]})"""
import os, json, itertools, numpy as np
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/HW"
_B = {}
def B(g):
    if g not in _B: _B[g] = np.load(f"{O}/bench_{g}.npz")
    return _B[g]
def names(g): return [str(n) for n in B(g)["names"]]
def conc(sv, ap, thr=0.01):
    c = t = 0
    for i, j in itertools.combinations(range(len(ap)), 2):
        d = ap[i] - ap[j]
        if abs(d) < thr or not np.isfinite(d): continue
        t += 1; c += 1.0 if np.sign(sv[i] - sv[j]) == np.sign(d) else (0.5 if sv[i] == sv[j] else 0.0)
    return (c / t if t else np.nan), t
def frame_conc(S, AP, thr=0.02):
    """S, AP: [maps, frames]. pooled concordance over frames of map pairs with |dAP| >= thr."""
    dA = AP[:, None, :] - AP[None, :, :]; dS = S[:, None, :] - S[None, :, :]; iu = np.triu_indices(len(AP), 1)
    dA, dS = dA[iu], dS[iu]; m = np.abs(dA) >= thr
    return float(((np.sign(dS) == np.sign(dA)) & m).sum() / m.sum()), int(m.sum())
def regret(members, sv, ap): return max(ap[i] for i in members) - ap[members[int(np.argmax([sv[i] for i in members]))]]
KN = {"E4": ("base256", {"K1": "k1_", "K2": "k2_", "K4": "k4_", "K5": "k5__", "K6": "base128"}), "E6": ("base", {"K1": "k1_", "K2": "k2_", "K4": "k4_", "K5": "k5_", "K6": "k6_"})}
def metrics(sc):
    out = {}
    for g in sc:
        b = B(g); nm = names(g); src = b["src"]; AP = b["AP"]; S = np.asarray(sc[g], float); ok = np.isfinite(AP).all(0); AP, S = AP[:, ok], S[:, ok]; ix = {n: i for i, n in enumerate(nm)}
        sets = {"S1": np.ones(len(nm), bool), "E4": src == "E4"} if g == "s1" else {"O3": np.ones(len(nm), bool), "E6": src == "E6", "L3": src == "L3"}
        for k, m in sets.items():
            c, t = conc(S[m].mean(1), AP[m].mean(1)); fc, ft = frame_conc(S[m], AP[m]); out[k] = dict(map=c, n=t, frm=fc, nf=ft)
        e = "E4" if g == "s1" else "E6"; base, kn = KN[e]; sv, ap = S.mean(1), AP.mean(1); rg = {}
        for k, p in kn.items():
            mem = [ix[base]] + [ix[n] for n in nm if n.startswith(p) and src[ix[n]] == e]; rg[k] = float(regret(mem, sv, ap))
        out[e]["regret"] = rg; out[e]["knobs"] = int(sum(v <= 0.01 for v in rg.values()))
        if g == "s1":
            out["bias"] = dict(s084_minus_base=float(sv[ix["k1_s0.84"]] - sv[ix["base256"]]), e5_unscaled_frames=int((S[ix["custom:gain=0.5,stride=128"]] > S[ix["custom:gain=0.5,stride=128,scale=0.84"]]).sum()), e5_n=int(ok.sum()))
        else:
            out["bias_o3"] = dict(half_scale_frames=int((S[ix["k1_s0.5"]] > S[ix["base"]]).sum()), n=int(ok.sum()), base_mean=float(sv[ix["base"]]))
            for s_ in ("0814", "0841", "0009B"):
                f = b["scroll"][ok] == s_; m = src == "E6"; out.setdefault("E6_scroll", {})[s_] = float(conc(S[m][:, f].mean(1), AP[m][:, f].mean(1))[0])
    return out
HDR = "| scorer | Scroll 1 all maps: map / frame | E4 sweep: map, knobs | E5: frames preferring unscaled (labels 43/48) | other scrolls sweep (E6): map / frame, knobs | checkpoint ladder (L3): map / frame | half-scale preferred, of 48 (labels 17) |\n|---|---|---|---|---|---|---|"
def row(name, m):
    f = lambda k: f"{m[k]['map']:.3f} / {m[k]['frm']:.3f}" if k in m else "-"
    return (f"| {name} | {f('S1')} | " + (f"{m['E4']['map']:.3f}, {m['E4']['knobs']}/5" if "E4" in m else "-") + " | " + (f"{m['bias']['e5_unscaled_frames']}" if "bias" in m else "-") + " | "
            + (f"{f('E6')}, {m['E6']['knobs']}/5" if "E6" in m else "-") + f" | {f('L3')} | " + (f"{m['bias_o3']['half_scale_frames']}" if "bias_o3" in m else "-") + " |")
def report(name, sc, note=""):
    """sc: {"s1": array [35 maps, 64 frames], "o3": array [33 maps, 48 frames]} (either or both). Higher score = better map. Saves and prints one table row."""
    import fcntl
    m = metrics(sc); p = f"{O}/bench_results.json"
    with open(f"{O}/bench_results.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX); d = json.load(open(p)) if os.path.exists(p) else {}
        d[name] = dict(metrics=m, note=note); json.dump(d, open(p, "w"), indent=1)
    print(HDR); print(row(name, m)); return m
def windows():
    """The 678 human-labelled 1 cm windows (text / no text) from 16 Scroll 1 panels: S [678,192,192] float32 soft rank maps, y bool."""
    S = np.load(f"{R}/outputs/scoring_eval/E2/S192.npz")["S"]; rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json"))
    return S, np.array([r["label"] == "positive" for r in rows])
def window_auroc(scores):
    from sklearn.metrics import roc_auc_score
    _, y = windows(); return float(roc_auc_score(y, np.asarray(scores, float)))
def table(which=None):
    d = json.load(open(f"{O}/bench_results.json")); print(HDR)
    for k, v in d.items():
        if which is None or k in which: print(row(k, v["metrics"]))
def truth_ceiling():
    """sanity rows: the truth itself, and trivial statistics"""
    return {g: B(g)["AP"] for g in ("s1", "o3")}
