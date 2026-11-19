"""HOLD label AP by step for the Idea 5 gradient arm (i5), next to the earlier arms."""
import json, os, glob
import os
A2 = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss/A2" + ("_" + os.environ["A2_REGION"] if os.environ.get("A2_REGION") else ""); out = []; P = lambda s: (out.append(s), print(s))
P("| arm | HOLD label AP at step 0 / 10 / 25 / 50 / 100 | HOLD ink fraction at 0 / 100 | ADAPT label AP at 0 / 100 | correlation with the standard model map, HOLD 0 / 100 | ADAPT 0 / 100 |"); P("|---|---|---|---|---|---|")
for a in ["i5_s0", "i5_s1", "i5_s2", "i5_s3", "i5_null_s0", "i5_s0_cons", "i5_s1_cons", "i5_s2_cons", "i5_s3_cons", "i5_s0_rnd", "i5_s1_rnd", "i5_s0_img", "i5_s1_img", "d3_s0", "d3_s1", "d3_null_s0", "d2raw_s0", "pl_s0", "pl_s1", "ent_s0", "oracle_s0"]:
    f = f"{A2}/{a}/eval.json"
    if not os.path.exists(f): continue
    e = json.load(open(f)); st = sorted((k for k in e if k.isdigit()), key=int)
    P(f"| {a} | " + " / ".join(f"{e[k]['HOLD']['AP']:.3f}" for k in st) + f" | {e[st[0]]['HOLD']['ink']:.2f} / {e[st[-1]]['HOLD']['ink']:.2f} | {e[st[0]]['ADAPT']['AP']:.3f} / {e[st[-1]]['ADAPT']['AP']:.3f} | {e[st[0]]['HOLD']['corr_canon']:.3f} / {e[st[-1]]['HOLD']['corr_canon']:.3f} | {e[st[0]]['ADAPT']['corr_canon']:.3f} / {e[st[-1]]['ADAPT']['corr_canon']:.3f} |")
open(f"{A2}/i5_summary.md", "w").write("\n".join(out) + "\n")
