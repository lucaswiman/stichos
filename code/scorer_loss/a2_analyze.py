"""A2 analysis: per-arm tables, V-selected checkpoints, gates P1-P6 (P5 from judge ratings if present), selector result, contact sheet, J3 tiles.
usage: a2_analyze.py [--cut_j3]"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from scipy.stats import spearmanr
R = "/home/lucaswiman/personal/scrollprize"; A2 = f"{R}/outputs/scorer_loss/A2"; OUT = f"{R}/outputs/scorer_loss"
ARMS = ["none", "d3_s0", "d3_s1", "d3_null_s0", "post_s0", "pl_s0", "ent_s0", "oracle_s0", "d2raw_s0"]
E = {}
for a in ARMS:
    f = f"{A2}/{a}/eval.json"
    if os.path.exists(f): E[a] = json.load(open(f))
none0 = E["none"]["0"] if "none" in E else None
def steps(a): return [s for s in E[a] if s != "shuffled_input"]
def sel(a):
    """V-selected step: highest V on ADAPT frames among {10,25,50,100}, or 0 if none beats step 0."""
    if a == "none": return "0"
    base = E[a]["0"]["ADAPT"]["V"] if "0" in E[a] else none0["ADAPT"]["V"]; c = [(E[a][s]["ADAPT"]["V"], s) for s in steps(a) if s != "0"]
    best = max(c) if c else (-1e9, "0"); return best[1] if best[0] > base else "0"
def row(a, s):
    if s == "0": return none0
    return E[a][s]
L = ["## A2 results (per arm and checkpoint)", "", "AP/AUROC on supervised pixels; r_can, r_pub = Pearson with the canonical 2 um map and the public 9 um model map; L, V = ensemble value (mean - 0.5 std of logits), D2 = five-fold mean logit, over ten 1024 px frames; ink = fraction P>0.5; nc = components of P>0.5; inv = invalid frames. `*` = V-selected checkpoint (highest V on ADAPT, else step 0).", ""]
for h in ("ADAPT", "HOLD"):
    L += [f"### {h}", "", "| arm | step | AP | AUROC | r_can | r_pub | L | V | D2 | ink | nc | inv |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        if a not in E: continue
        ss = ["0"] if a == "none" else steps(a)
        for s in ss:
            m = row(a, s)[h]; L.append(f"| {a} | {s}{'*' if sel(a) == s and a != 'none' else ''} | {m['AP']:.4f} | {m['AUROC']:.4f} | {m['corr_canon']:.3f} | {m['corr_public']:.3f} | {m['L']:.2f} | {m['V']:.2f} | {m['D2']:.2f} | {m['ink']:.3f} | {m['ncomp']} | {m['invalid_frames']} |")
    L.append("")
if "d3_null_s0" in E and "shuffled_input" in E["d3_null_s0"]:
    L += ["### D3-null on its shuffled ADAPT input (labels shuffled alike)", "", "| step | AP | L | V | ink |", "|---|---|---|---|---|"]
    for s, m in E["d3_null_s0"]["shuffled_input"].items(): L.append(f"| {s} | {m['ADAPT']['AP']:.4f} | {m['ADAPT']['L']:.2f} | {m['ADAPT']['V']:.2f} | {m['ADAPT']['ink']:.3f} |")
    L.append("")
S = {a: sel(a) for a in E}; L += ["### V-selected checkpoints", "", "| arm | V-selected | HOLD AP at V-selected | HOLD AP at step 100 | best step by HOLD AP (reference only) | its HOLD AP |", "|---|---|---|---|---|---|"]
def hap(a, s): return row(a, s)["HOLD"]["AP"]
for a in E:
    ss = ["0"] if a == "none" else steps(a); b = max(ss, key=lambda s: hap(a, s))
    L.append(f"| {a} | {S[a]} | {hap(a, S[a]):.4f} | {hap(a, '100') if (a != 'none' and '100' in E[a]) else float('nan'):.4f} | {b} | {hap(a, b):.4f} |")
L.append("")
# gates
G = {}; ap = lambda a: hap(a, S[a]) if a in E else None; none_ap = hap("none", "0"); can0 = none0["HOLD"]["corr_canon"]
if "d3_s0" in E:
    d3 = ap("d3_s0"); p1 = d3 - none_ap >= 0.03 and (("d3_s1" not in E) or ap("d3_s1") - none_ap >= 0.01) and row("d3_s0", S["d3_s0"])["HOLD"]["corr_canon"] >= can0
    G["P1"] = (p1, f"AP(D3)-AP(NONE) = {d3-none_ap:+.4f} (need >= +0.03)" + (f"; seed 1 {ap('d3_s1')-none_ap:+.4f} (need >= +0.01)" if "d3_s1" in E else "; seed 1 not run") + f"; Pearson canon {row('d3_s0', S['d3_s0'])['HOLD']['corr_canon']:.3f} vs {can0:.3f}")
    if "pl_s0" in E and "ent_s0" in E:
        m = max(ap("pl_s0"), ap("ent_s0")); G["P2"] = (d3 >= m - 0.01, f"AP(D3) {d3:.4f} vs max(PL {ap('pl_s0'):.4f}, ENT {ap('ent_s0'):.4f}); margin {d3-m:+.4f}; win (>= +0.02 above both): {d3-m >= 0.02}"); G["P2win"] = d3 - m >= 0.02
    if "d3_null_s0" in E and "shuffled_input" in E["d3_null_s0"]:
        sn = S["d3_null_s0"]; vg_null = E["d3_null_s0"]["shuffled_input"][sn]["ADAPT"]["V"] - E["d3_null_s0"]["shuffled_input"]["0"]["ADAPT"]["V"]
        vg_d3 = row("d3_s0", S["d3_s0"])["ADAPT"]["V"] - none0["ADAPT"]["V"]; nap = ap("d3_null_s0")
        G["P3"] = (vg_null <= 0.5 * vg_d3 and d3 - nap >= 0.02, f"V gain null (shuffled ADAPT, null's V-selected step {sn}) {vg_null:+.2f} vs half of D3 gain on real ADAPT {0.5*vg_d3:+.2f} (D3 {vg_d3:+.2f}); AP(D3)-AP(null weights on real HOLD) = {d3-nap:+.4f} (need >= +0.02)")
    if "post_s0" in E: G["P4"] = (d3 - ap("post_s0") >= 0.02, f"AP(D3)-AP(POST) = {d3-ap('post_s0'):+.4f} (need >= +0.02)")
    mi = row("d3_s0", S["d3_s0"])["HOLD"]; r_ = mi["ink"] / none0["HOLD"]["ink"]; G["P6"] = (0.5 <= r_ <= 1.5 and mi["invalid_frames"] == 0, f"ink ratio {r_:.2f}, invalid frames {mi['invalid_frames']}")
L += ["### Gates P1-P4, P6 (HOLD half, V-selected checkpoint); P5 judge below", ""] + [f"- {k}: {'PASS' if v[0] else 'FAIL'} - {v[1]}" for k, v in G.items() if k != "P2win"] + [""]
# selector
pts = [(a, s) for a in E for s in (["0"] if a == "none" else steps(a))]
Vad = [row(a, s)["ADAPT"]["V"] for a, s in pts]; Vho = [row(a, s)["HOLD"]["V"] for a, s in pts]; Aph = [hap(a, s) for a, s in pts]
sp_ad = spearmanr(Vad, Aph); sp_ho = spearmanr(Vho, Aph)
reg = {a: max(hap(a, s) for s in (["0"] if a == "none" else steps(a))) - hap(a, S[a]) for a in E if a != "none"}
gi = max(range(len(pts)), key=lambda i: Vad[i]); gb = max(range(len(pts)), key=lambda i: Aph[i])
# also within-arm rank correlations (spread of checkpoints), excluding step 0 duplicates of none
L += ["### Selector result (always reported)", "", f"- Spearman of V (ADAPT frames, the selection rule) with HOLD AP over all {len(pts)} saved checkpoints of all arms (step 0 counted once): rho = {sp_ad[0]:+.3f} (p = {sp_ad[1]:.3g}); with V on HOLD frames: {sp_ho[0]:+.3f}.",
      "- Per-arm AP regret of picking by V (best HOLD AP among its checkpoints minus HOLD AP at the V-selected one): " + ", ".join(f"{a} {v:.4f}" for a, v in reg.items()) + f"; mean {np.mean(list(reg.values())):.4f}.",
      f"- Single global pick by V over all checkpoints: {pts[gi]} with HOLD AP {Aph[gi]:.4f} vs best {pts[gb]} {Aph[gb]:.4f} (regret {Aph[gb]-Aph[gi]:.4f}).", ""]
open(f"{A2}/a2_tables.md", "w").write("\n".join(L)); json.dump(dict(sel=S, gates={k: [bool(v[0]), v[1]] for k, v in G.items() if k != "P2win"}, spearman_vadapt=sp_ad[0], spearman_vhold=sp_ho[0], regret=reg), open(f"{A2}/a2_summary.json", "w"), indent=1)
print("\n".join(L))
