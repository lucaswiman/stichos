"""Tables for the nine-region study (nine_run.sh): reads outputs/scorer_loss/apply/r*.json, writes outputs/scorer_loss/nine_table.md.
Numbers are changes in agreement with the standard model's map (mean per-tile correlation at 0.1 mm blur) against the unadapted weak model.
Own-region rows are adapted on the left half only, so the right half is the untouched test; weights carried from region 1 are scored on the whole region."""
import json, os, numpy as np
R = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; regs = [f"r{k}" for k in range(1, 10)]; D = {r: json.load(open(f"{R}/apply/{r}.json")) for r in regs if os.path.exists(f"{R}/apply/{r}.json")}
def cell(r, name, side):
    d = D.get(r, {});
    if name not in d: return None
    return d[name][side] - d["start"][side]
def table(title, rows, side):
    have = [r for r in regs if r in D]; out = [title, "", "| | " + " | ".join("region %s" % r[1:] for r in have) + " | mean | regions better / worse by more than 0.02 |", "|---|" + "---|" * (len(have) + 2)]
    out.append("| unadapted weak model (agreement) | " + " | ".join("%.2f" % D[r]["start"][side] for r in have) + " | %.2f | |" % np.mean([D[r]["start"][side] for r in have]))
    for name, label in rows:
        v = [cell(r, name, side) for r in have]; vv = [x for x in v if x is not None]
        if not vv: continue
        out.append(f"| {label} | " + " | ".join("" if x is None else "%+.2f" % x for x in v) + " | %+.3f | %d / %d of %d |" % (np.mean(vv), sum(x > 0.02 for x in vv), sum(x < -0.02 for x in vv), len(vv)))
    return out
T = []
T += table("**A. Region 1's weights applied unchanged to every region (whole region; region 1 itself is where they were fitted)**", [("labels3_from_r1", "fitted to 3 hand-labelled letters"), ("i5_from_r1", "handwriting gradient, no anchor (3 runs)"), ("i5cons_from_r1", "handwriting gradient + anchor (4 runs)"), ("pl_from_r1", "pseudo-labels (2 runs)")], "all") + [""]
T += table("**B. Labels in the region itself: letter-sized boxes of the standard map on the left half; change on the untouched right half**", [("own_1_letter", "1 letter (2 draws)"), ("own_3_letters", "3 letters (2 draws)"), ("own_10_letters", "10 letters"), ("own_whole_half", "the whole left half")], "right") + [""]
T += table("**C. No labels, adapted in the region itself (left half); change on the untouched right half**", [("own_i5", "handwriting gradient, no anchor"), ("own_i5cons", "handwriting gradient + anchor"), ("own_pl", "pseudo-labels")], "right") + [""]
T += table("**C2. The same, whole region**", [("own_i5", "handwriting gradient, no anchor"), ("own_i5cons", "handwriting gradient + anchor"), ("own_pl", "pseudo-labels")], "all")
open(f"{R}/nine_table.md", "w").write("\n".join(T) + "\n"); print("\n".join(T))
