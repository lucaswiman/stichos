"""Match the annotators' line readings to the published edition (DCLP) and write verified letter truth.
For each region: every annotated line is aligned (edit distance, free ends on the edition side) to every edition line; the block of
consecutive edition lines in one column with the best total score is chosen. Each annotated box then takes the edition's letter where the
alignment pairs them. Output outputs/letters_truth/truth.json: list of dict(reg, x0, y0, x1, y1, ann, ann_conf, ed, ed_status, col, line).
ed = None when the edition has no letter there (annotator box unmatched) -> excluded from scoring."""
import sys, json, glob, os, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/letters_truth"); import dclp
R = "/home/lucaswiman/personal/scrollprize/outputs/letters_truth"
OFF = dict(r1=(896, 3584), r2=(4608, 3072), r3=(352, 0), r4=(3424, 0), r5=(6496, 0), r6=(9568, 0), r7=(9568, 3072), r8=(9568, 6016), r9=(6496, 6016))   # (y, x) of each region in the segment, 9.6 um px
def y_line(n): return 1200 + 697 * (n - 2)          # centre height of column-2 line n in the segment (from regions 1 and 6)
def x_start(n): return 1050 - 53 * (n - 8)          # where line n begins (the column leans left going down); letters are about 390 px apart
def align(a, b, jexp=None):
    """semi-global alignment of annotator string a (may hold '?') inside edition string b. jexp[i] = letter index expected from the box position;
    pairings more than 2.5 letters away from it are penalised. returns score, pairs [(i in a, j in b or None)]."""
    n, m = len(a), len(b); D = np.zeros((n + 1, m + 1)); T = np.zeros((n + 1, m + 1), int); D[1:, 0] = -np.arange(1, n + 1); T[1:, 0] = 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = 1.0 if a[i - 1] == b[j - 1] else (0.0 if a[i - 1] == "?" or b[j - 1] == "_" else -0.3)
            if jexp is not None: s -= 0.5 * max(0.0, abs(j - 1 - jexp[i - 1]) - 2.5)
            c = (D[i - 1, j - 1] + s, D[i - 1, j] - 1.0, D[i, j - 1] - 1.0); k = int(np.argmax(c)); D[i, j] = c[k]; T[i, j] = k
    j = int(np.argmax(D[n])); sc = float(D[n, j]); i = n; pairs = []
    while i > 0:
        k = T[i, j] if j > 0 else 1
        if k == 0: pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif k == 1: pairs.append((i - 1, None)); i -= 1
        else: j -= 1
    return sc, pairs[::-1]
COLS = ("2",)   # every region lies in column 2 of the edition (region offsets in the segment + line pitch; region 1 = column 2, lines 2-6)
def main():
    ED = [e for e in dclp.lines() if e["col"] in COLS]; out = []; rep = []; m = len(ED)
    for f in sorted(glob.glob(f"{R}/blind_r[0-9].json")):
        reg = os.path.basename(f)[6:-5]; A = json.load(open(f)); lines = sorted(set(l["line"] for l in A), key=lambda k: np.mean([(l["y0"] + l["y1"]) / 2 for l in A if l["line"] == k]))
        L = {k: sorted([l for l in A if l["line"] == k], key=lambda l: l["x0"]) for k in lines}; strs = [("".join(l["ch"] for l in L[k])) for k in lines]; n = len(lines)
        oy, ox = OFF[reg]; ym = [np.mean([(l["y0"] + l["y1"]) / 2 for l in L[k]]) + oy for k in lines]
        AL = [[align(strs[t], ED[e]["text"], [((l["x0"] + l["x1"]) / 2 + ox - x_start(int(ED[e]["line"]))) / 390 - 0.5 for l in L[lines[t]]]) for e in range(m)] for t in range(n)]
        for t in range(n):
            for e in range(m): AL[t][e] = (AL[t][e][0] - max(0.0, abs(ym[t] - y_line(int(ED[e]["line"]))) - 450) / 100, AL[t][e][1])   # line height prior
        # annotated lines keep their order; each takes one edition line (or none, cost 2); skipping an edition line in between costs 1.5
        best = {}; 
        def go(t, last):
            if t == n: return 0.0, []
            if (t, last) in best: return best[(t, last)]
            r = go(t + 1, last); cand = (r[0] - 2.0, [None] + r[1])
            for e in range(0 if last is None else last + 1, m):
                r = go(t + 1, e); sc = AL[t][e][0] - (0 if last is None else 1.5 * (e - last - 1)) + r[0]
                if sc > cand[0]: cand = (sc, [e] + r[1])
            best[(t, last)] = cand; return cand
        sc, asg = go(0, None); nlet = sum(len(s_) for s_ in strs); agree = cmp_n = 0
        for t, k in enumerate(lines):
            e = ED[asg[t]] if asg[t] is not None else None; pairs = AL[t][asg[t]][1] if e else [(i, None) for i in range(len(L[k]))]
            for i, j in pairs:
                l = L[k][i]; ed = e["text"][j] if e and j is not None and e["text"][j] != "_" else None; st = e["status"][j] if e and j is not None else None
                out.append(dict(reg=reg, x0=l["x0"], y0=l["y0"], x1=l["x1"], y1=l["y1"], ann=l["ch"], ann_conf=l.get("conf"), ed=ed, ed_status=st, col=e["col"] if e else None, line=e["line"] if e else None, edge=bool(l.get("edge"))))
                if ed is not None and l["ch"] != "?": cmp_n += 1; agree += l["ch"] == ed
        rep.append(f"{reg}: {n} lines, {nlet} boxes; alignment score {sc:.1f}; annotator agrees with the edition on {agree} of {cmp_n} letters it named")
        for t, k in enumerate(lines):
            e = ED[asg[t]] if asg[t] is not None else None; pr = AL[t][asg[t]][1] if e else []; js = [j for _, j in pr if j is not None]
            rep.append(f"    y~{int(np.mean([(l['y0'] + l['y1']) / 2 for l in L[k]])):>4}  annotator {strs[t]:<20} edition {e['col'] + '.' + e['line'] if e else '-':<5} {e['text'] if e else '':<20} matched part: {e['text'][min(js):max(js) + 1] if js else ''}")
    json.dump(out, open(f"{R}/blind_vs_edition.json", "w"), ensure_ascii=False, indent=0); open(f"{R}/align_report.txt", "w").write("\n".join(rep) + "\n"); print("\n".join(rep))
    ok = [o for o in out if o["ed"]]; print(len(out), "boxes;", len(ok), "with an edition letter;", sum(o["ed_status"] == "r" for o in ok), "read /", sum(o["ed_status"] == "u" for o in ok), "unclear /", sum(o["ed_status"] == "s" for o in ok), "supplied in the edition")
if __name__ == "__main__": main()
