import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle; from wlib import *
r12=pickle.load(open(f"{OUT}/q4_r12.pkl","rb")); o3=pickle.load(open(f"{OUT}/q4_o3.pkl","rb")); b=pickle.load(open(f"{OUT}/q4b.pkl","rb")); L=[]
L.append("#### 4a. Matched-energy notch (gain pulls the wedge down to the off-axis level, r >= 6 cyc/mm). dAP vs original; E = removed share of variance\n")
L.append("| map | E notch | AP orig L/R | dAP notch L/R | dAP matched blur L/R | dAP notch rot20 L/R | dAP notch rot45 L/R | W before -> after notch |\n|---|---|---|---|---|---|---|---|")
for k,v in r12.items():
    o=v["orig"]; f=lambda n: f"{v[n]['AP_L']-o['AP_L']:+.4f} / {v[n]['AP_R']-o['AP_R']:+.4f}"
    L.append(f"| {k} | {v['notch']['E']:.4f} | {o['AP_L']:.3f} / {o['AP_R']:.3f} | {f('notch')} | {f('blur(match E)')} | {f('notch rot20')} | {f('notch rot45')} | {o['W']:.3f} -> {v['notch']['W']:.3f} |")
L.append("\n| other-scroll map (mean AP over 48 frames) | AP orig | notch | matched blur | rot20 | rot45 | E notch | blur sigma px |\n|---|---|---|---|---|---|---|---|")
for k,a in o3.items():
    m=lambda n: f"{np.mean(a[n]['ap'])-np.mean(a['orig']['ap']):+.4f}"
    L.append(f"| {k} | {np.mean(a['orig']['ap']):.4f} | {m('notch')} | {m('blur(match E)')} | {m('notch rot20')} | {m('notch rot45')} | {np.mean(a['notch']['E']):.4f} | {np.mean(a['sigma']):.2f} |")
L.append("\n#### 4b. Full removal of the wedges (gain 0 for r >= 6 cyc/mm) vs matched blur vs a fixed 16 px blur (= the 3 px at 192 px scale of the earlier finding)\n")
L.append("| map | AP orig (L/R or mean) | dAP notch0 | dAP matched blur | dAP notch0 rot20 | dAP notch0 rot45 | dAP blur 16 px |\n|---|---|---|---|---|---|---|")
for k,v in b.items():
    if "orig" in v and isinstance(v["orig"],dict):
        o=v["orig"]; f=lambda n: f"{v[n]['AP_L']-o['AP_L']:+.4f} / {v[n]['AP_R']-o['AP_R']:+.4f}"
        L.append(f"| {k} (E={v['notch0']['E']:.4f}) | {o['AP_L']:.3f} / {o['AP_R']:.3f} | {f('notch0')} | {f('blur(match notch0)')} | {f('notch0 rot20')} | {f('notch0 rot45')} | {f('blur16px(ref)')} |")
    else:
        d=lambda n: f"{v[n]-v['orig']:+.4f}"; L.append(f"| {k} | {v['orig']:.4f} | {d('notch0')} | {d('blur(match notch0)')} | {d('notch0 rot20')} | {d('notch0 rot45')} | {d('blur16px(ref)')} |")
open(f"{OUT}/q4_tables.md","w").write("\n".join(L)); print("\n".join(L))
