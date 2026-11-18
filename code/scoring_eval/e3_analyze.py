"""E3 analysis from e3_scores.pkl. usage: e3_analyze.py out.md LEVEL..."""
import sys, pickle, numpy as np
from scipy.stats import binomtest
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E3"
d = pickle.load(open(f"{O}/e3_scores.pkl", "rb")); res, refs = d["res"], d["refs"]; BL = 5.12
levels = sys.argv[2:]
def pct(x, ref): return np.searchsorted(ref, x, side="left") / len(ref)
def arr(name, kind, key, blur): return np.array([f[blur][key] for f in res[name][kind]], float)
def s_of(name, kind, blur):   # per-signal pct; context frames: B1 only? spec: ctx -> B1, native -> B2
    r1, r2 = refs[blur]
    return pct(arr(name, "c", "B1", blur), r1) if kind == "c" else pct(arr(name, "n", "B2", blur), r2)
out = []
for lv in levels:
    out += [f"### baseline vs {lv}  (global Pearson r with official: baseline {res['baseline']['r_global']:.4f}, {lv} {res[lv]['r_global']:.4f})", "",
            "| frame set | blur | signal | mean base | mean lvl | mean d (base-lvl) | base wins | lvl wins | ties | sign p |", "|---|---|---|---|---|---|---|---|---|---|"]
    for kind, nm, key in (("c", "context 2cm (9)", "B1"), ("n", "native 1cm (64)", "B2")):
        for blur in (0.0, BL):
            for sk, (a, b) in {f"raw {key}": (arr("baseline", kind, key, blur), arr(lv, kind, key, blur)), f"s=pct({key})": (s_of("baseline", kind, blur), s_of(lv, kind, blur))}.items():
                dd = a - b; w, l, t = int((dd > 0).sum()), int((dd < 0).sum()), int((dd == 0).sum())
                p = binomtest(w, w + l, .5, alternative="greater").pvalue if w + l else 1.0
                out.append(f"| {nm} | {blur} | {sk} | {a.mean():.4f} | {b.mean():.4f} | {dd.mean():+.4f} | {w} ({w/len(dd):.0%}) | {l} | {t} | {p:.3g} |")
    out += ["", "Covariates (mean over frames, blur 0): ", "| frames | map | ink frac | wH (B2, native) | n comps q=.18 | per-frame Pearson r with official |", "|---|---|---|---|---|---|"]
    for kind in ("c", "n"):
        for nm in ("official", "baseline", lv):
            ink = arr(nm, kind, "ink", 0.0).mean(); nc = arr(nm, kind, "ncomp", 0.0).mean()
            wh = arr(nm, kind, "wH", 0.0).mean() if kind == "n" else float("nan")
            out.append(f"| {kind} | {nm} | {ink:.3f} | {wh:.3f} | {nc:.1f} | {np.mean(res[nm]['r_'+kind]):.3f} |")
    # per-frame agreement of score delta with truth delta (r with official: base minus lvl)
    for kind in ("n", "c"):
        dr = np.array(res["baseline"]["r_" + kind]) - np.array(res[lv]["r_" + kind]); ds = s_of("baseline", kind, 0.0) - s_of(lv, kind, 0.0)
        out.append(f"\n- {kind}: frames where truth proxy (r with official) falls under the handicap: {(dr>0).mean():.0%}; sign agreement of s-delta with r-delta: {(np.sign(dr)==np.sign(ds)).mean():.0%}")
    out.append("")
open(sys.argv[1], "w").write("\n".join(out)); print("\n".join(out))
