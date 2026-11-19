"""Tables for the nine-region study (nine_run.sh): reads outputs/scorer_loss/apply/r*.json, writes outputs/scorer_loss/nine_table.md.
Numbers are changes in agreement with the standard model's map (mean per-tile correlation at 0.1 mm blur) against the unadapted weak model.
Own-region rows are adapted on the left half only, so the right half is the untouched test; weights carried from region 1 are scored on the whole region."""
import json, os, sys, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); import dense_lib as DL
R = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; regs = [f"r{k}" for k in range(1, 10)]; D = {r: json.load(open(f"{R}/apply/{r}.json")) for r in regs if os.path.exists(f"{R}/apply/{r}.json")}
# valid test tiles per side (CT non-empty, standard map has ink). Regions 8 and 9 have text only in the left half: one valid tile on the right, so
# they have no untouched half and are used for table A only. MINT = fewest tiles for a half to count as a test.
NT = {}; MINT = 5
for r in D:
    v = np.asarray(DL.valid_tiles(DL.canon(r), np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"))).reshape(6, 6); NT[r] = dict(all=int(v.sum()), left=int(v[:, :3].sum()), right=int(v[:, 3:].sum()))
def cell(r, name, side):
    d = D.get(r, {});
    if name not in d or NT[r][side] < MINT: return None
    return d[name][side] - d["start"][side]
def table(title, rows, side):
    have = [r for r in regs if r in D]; out = [title, "", "| | " + " | ".join("region %s" % r[1:] for r in have) + " | mean | regions better / worse by more than 0.02 |", "|---|" + "---|" * (len(have) + 2)]
    out.append("| test tiles (4.9 mm each) | " + " | ".join(str(NT[r][side]) for r in have) + " | | |")
    ok = [r for r in have if NT[r][side] >= MINT]; out.append("| unadapted weak model (agreement) | " + " | ".join("%.2f" % D[r]["start"][side] if r in ok else "" for r in have) + " | %.2f | |" % np.mean([D[r]["start"][side] for r in ok]))
    for name, label in rows:
        v = [cell(r, name, side) for r in have]; vv = [x for x in v if x is not None]
        if not vv: continue
        out.append(f"| {label} | " + " | ".join("" if x is None else "%+.2f" % x for x in v) + " | %+.3f | %d / %d of %d |" % (np.mean(vv), sum(x > 0.02 for x in vv), sum(x < -0.02 for x in vv), len(vv)))
    return out
T = []
T += table("**A. Region 1's weights applied unchanged to every region (whole region; region 1 itself is where they were fitted)**", [("labels3_from_r1", "fitted to 3 hand-labelled letters"), ("i5_from_r1", "handwriting gradient, no anchor (the 3 of 4 runs that did not collapse on region 1)"), ("i5cons_from_r1", "handwriting gradient + anchor (all 4 runs)"), ("pl_from_r1", "pseudo-labels (2 runs)")], "all") + [""]
T += table("**B. Labels in the region itself: letter-sized boxes of the standard map on the left half; change on the untouched right half**", [("own_1_letter", "1 letter (2 draws)"), ("own_3_letters", "3 letters (2 draws)"), ("own_10_letters", "10 letters"), ("own_whole_half", "the whole left half")], "right") + [""]
T += table("**C. No labels, adapted in the region itself (left half); change on the untouched right half**", [("own_i5", "handwriting gradient, no anchor"), ("own_i5cons", "handwriting gradient + anchor"), ("own_pl", "pseudo-labels")], "right") + [""]
T += table("**C2. The same, whole region**", [("own_i5", "handwriting gradient, no anchor"), ("own_i5cons", "handwriting gradient + anchor"), ("own_pl", "pseudo-labels")], "all")
D_ROWS = [("own_10_letters", "10 boxes placed on known text, traced (from B)"), ("wtl_score_trace_10", "10 boxes chosen by the handwriting scorer, traced"), ("wtl_rand_trace_10", "10 boxes at random, traced"),
          ("wtl_score_confirm_10", "10 boxes chosen by the scorer, yes/no on the map's strokes"), ("wtl_rand_confirm_10", "10 boxes at random, yes/no on the map's strokes"),
          ("own_3_letters", "3 boxes placed on known text, traced (from B)"), ("wtl_score_trace_3", "3 boxes chosen by the scorer, traced"), ("wtl_score_confirm_3", "3 boxes chosen by the scorer, yes/no"),
          ("own_whole_half", "whole left half, traced (from B)"), ("wtl_all_confirm", "whole left half, yes/no on the map's strokes")]
if any("wtl_score_trace_10" in D[r] for r in D): T += [""] + table("**D. Where to look, and what kind of label: change on the untouched right half (one seed)**", D_ROWS, "right")
open(f"{R}/nine_table.md", "w").write("\n".join(T) + "\n"); print("\n".join(T))
