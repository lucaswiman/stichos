"""Summary of the regulariser variants on the three testbeds: label-AP change at step 100 (and at the best step) on the data the adaptation never saw."""
import json, os, glob, numpy as np
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; out = []; P_ = lambda s="": (out.append(s), print(s))
VAR = [("real labels on the adapted half (ceiling)", "oracle_s{}", "oracle_s{}"), ("pseudo-labels", "pl_s{}", "pl_s{}"), ("Idea 5 + coarse agreement", "i5_s{}_cons", "i5cons_s{}"), ("pseudo-labels + spectral", "pl_s{}_spec", "pl_spec_s{}"), ("Idea 5 + coarse agreement + spectral", "i5_s{}_consspec", "i5cons_consspec_s{}"),
       ("pseudo-labels + 0.3 x Idea 5", "pl_s{}_i5w", "pl_i5w_s{}"), ("pseudo-labels + 0.3 x Idea 5 + coarse agreement", "pl_s{}_i5wcons", "pl_i5wcons_s{}"), ("spectral + coarse agreement only", "spec_s{}_only", "spec_only_s{}"), ("pseudo-labels + TV", "pl_s{}_tv", "pl_tv_s{}"), ("Idea 5 + coarse agreement + TV", "i5_s{}_constv", "i5cons_constv_s{}"),
       ("Idea 5 + coarse agreement + fibre-scale penalty", "i5_s{}_consfib", "i5cons_consfib_s{}"),
       ("Idea 5 + cons, rerun (batch 3)", "i5_s{}_cons_e", "i5cons_e_s{}"), ("  same run, moving average of weights", "i5_s{}_cons_e_ema", "i5cons_e_ema_s{}"), ("Idea 5 + cons, 4 frames per step", "i5_s{}_cons_n4", "-"),
       ("Idea 5 + cons, learning rate 3e-4", "i5_s{}_cons_lr3", "-"), ("  same run, moving average of weights", "i5_s{}_cons_lr3_ema", "-"), ("Idea 5 + gestalt agreement + cons (1.5 cm frames)", "i5_s{}_cons_gest", "-"),
       ("Idea 5 + cons + turned-copy agreement", "i5_s{}_cons_eqv", "-"), ("Idea 5 + cons, anchor through the same tiling", "i5_s{}_cons_same", "-"), ("pseudo-labels filtered by the cleaner", "pplf_s{}", "-"),
       ("Idea 5 + cons + online heads", "i5_s{}_cons_adv", "-"), ("  same run, moving average of weights", "i5_s{}_cons_adv_ema", "-"), ("Idea 5 + online heads, no anchor", "i5_s{}_adv", "-"), ("  same run, moving average of weights", "i5_s{}_adv_ema", "-"),
       ("pseudo-labels, moving average of weights", "-", "pl_e_ema_s{}"), ("pseudo-labels, rerun (batch 3)", "-", "pl_e_s{}")]
def a2(A, pat):
    r = []
    for seed in range(4):
        f = f"{A}/{pat.format(seed)}/eval.json"
        if os.path.exists(f) and "100" in json.load(open(f)):
            e = json.load(open(f)); e0 = json.load(open(f"{A}/none/eval.json"))["0"]; h = [e[k]["HOLD"]["AP"] - e0["HOLD"]["AP"] for k in ("10", "25", "50", "100")]; r.append((h[-1], max(h), e["100"]["ADAPT"]["AP"] - e0["ADAPT"]["AP"]))
    return r
def a3(pat):
    r = []
    for seed in range(4):
        f = f"{S}/A3/{pat.format(seed)}/metrics.json"
        if os.path.exists(f):
            ev = json.load(open(f))["eval"]; h0 = ev[0]["hold"]; h = [e["hold"] - h0 for e in ev[1:]]
            if len(h) == 4: r.append((h[-1], max(h), ev[-1]["adapt"] - ev[0]["adapt"]))
    return r
fmt = lambda r: "-" if not r else f"{np.mean([x[0] for x in r]):+.3f} ({', '.join(f'{x[0]:+.2f}' for x in r)})"
fmt2 = lambda r: "-" if not r else f"{np.mean([x[2] for x in r]):+.3f}"
P_("Label-AP change at step 100 on the untouched half (Scroll 1) or the 24 held-out frames (other scrolls): mean (per seed)."); P_("| variant | Scroll 1 region 1 | Scroll 1 region 2 | three other scrolls | mean over testbeds |"); P_("|---|---|---|---|---|")
for name, p2, p3 in VAR:
    r1, r2, r3 = a2(f"{S}/A2", p2), a2(f"{S}/A2_r2", p2), a3(p3)
    if not (r1 or r2 or r3): continue
    ms = [np.mean([x[0] for x in r]) for r in (r1, r2, r3) if r]; P_(f"| {name} | {fmt(r1)} | {fmt(r2)} | {fmt(r3)} | {np.mean(ms):+.3f} ({len(ms)} of 3) |")
open(f"{S}/reg_summary.md", "w").write("\n".join(out) + "\n")
P_(); P_("Same runs, label-AP change at step 100 on the data the adaptation trained on (no labels were used there either, so this is the use case: adapt on the scroll, read the same scroll)."); P_("| variant | Scroll 1 region 1 | Scroll 1 region 2 | three other scrolls |"); P_("|---|---|---|---|")
for name, p2, p3 in VAR:
    r1, r2, r3 = a2(f"{S}/A2", p2), a2(f"{S}/A2_r2", p2), a3(p3)
    if r1 or r2 or r3: P_(f"| {name} | {fmt2(r1)} | {fmt2(r2)} | {fmt2(r3)} |")
open(f"{S}/reg_summary.md", "w").write("\n".join(out) + "\n")
