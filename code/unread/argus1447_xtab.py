"""Is there anything to find where argus-v3 finds no letters on PHerc. 1447 (2026-11-20)? Per wrap (w058, w060, w062), from the per-frame
letter scores in outputs/scorer_loss/unread_scan.jsonl (1 cm frames, stride 128, >= 90% non-empty; latest run per map wins): among frames
where argus finds none (score <= 0) and where it finds letters (>= 0.10), the share where each independent model (tequila, ink9um) finds
letters (>= 0.10), next to the same share for argus on depth-reversed input (no ink signal: the false-alarm rate).
Frames overlap 8x per axis, so small differences between shares mean nothing.
usage: argus1447_xtab.py   -> outputs/scorer_loss/argus1447_xtab.md"""
import json, numpy as np
R = "/home/lucaswiman/personal/scrollprize"; rows = {}; WR = ("w058", "w060", "w062"); MS = ("tequila", "ink9um", "argus_rev")
for l in open(f"{R}/outputs/scorer_loss/unread_scan.jsonl"):
    d = json.loads(l)
    if d["seg"].startswith("pherc1447_w0") and d["frames"] > 500: rows[(d["seg"][10:], d["model"])] = d
P = {}
for w in WR:
    pos = rows[(w, "argus")]["frame_pos"]; P[w] = {m: np.array(rows[(w, m)]["per_frame"]) for m in ("argus",) + MS}
    assert all(rows[(w, m)]["frame_pos"] == pos for m in MS)
L = ["| Frames | n | tequila >= 0.10 | ink9um >= 0.10 | argus on depth-reversed input >= 0.10 |", "|---|---|---|---|---|"]
def row(lab, sel):   # sel: {wrap: bool mask}
    n = sum(int(m.sum()) for m in sel.values()); L.append(f"| {lab} | {n} | " + " | ".join(f"{sum(int((P[w][m][sel[w]] >= 0.10).sum()) for w in sel) / max(n, 1):.1%}" for m in MS) + " |")
row("argus finds none (<= 0), all three wraps", {w: P[w]["argus"] <= 0 for w in WR})
for w in WR: row(f"argus finds none, {w}", {w: P[w]["argus"] <= 0})
for w in WR: row(f"argus finds letters (>= 0.10), {w}", {w: P[w]["argus"] >= 0.10})
for w in WR: row(f"all frames, {w} (argus itself >= 0.10: {(P[w]['argus'] >= 0.10).mean():.1%})", {w: np.ones(len(P[w]["argus"]), bool)})
open(f"{R}/outputs/scorer_loss/argus1447_xtab.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
