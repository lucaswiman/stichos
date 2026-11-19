"""Build one HTML page showing the ink map of each adaptation condition next to the hand labels, for both Scroll 1 regions.
usage: inkmap_page.py OUT.html   (re-run when more runs finish; conditions whose maps are missing are skipped)"""
import sys, os, json, base64, html, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"
def b64(img, ext=".webp", q=80):
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_WEBP_QUALITY, q] if ext == ".webp" else []); return "data:image/%s;base64,%s" % (ext[1:], base64.b64encode(buf.tobytes()).decode())
def u8(a): return (np.clip(a, 0, 1) * 255).astype(np.uint8)
REG = [
 dict(key="r1", name="Region 1", where="y0 = 3584, x0 = 14336", A=f"{S}/A2", lab=f"{S}/pilot/s1_ds4_lab.npz", canon="png",
      blurb="The region every earlier result came from. Adapting on the left half improved the right half; the swapped run showed the gain belongs to the right half, wherever the adaptation trains.",
      cond=[("i5_s1", "Idea 5 gradient", "Seed 1, one of three seeds that improved."), ("i5_s3", "Idea 5 gradient, collapsed seed", "Seed 3: the same procedure destroyed the map."),
            ("i5_s1_cons", "Idea 5 gradient + coarse agreement", "Seed 1. The blurred map must stay close to the blurred starting map."), ("pl_s1", "Pseudo-labels", "The model is trained on its own confident pixels."),
            ("d3_s1", "Earlier scorer's gradient", "The pre-handwriting scorer used as a loss: streaks."), ("i5_null_s0", "Idea 5 gradient on scrambled input", "Control: trained on block-shuffled CT, shown on real CT."),
            ("oracle_s0", "Real labels", "Ceiling: trained on the hand labels of the left half.")]),
 dict(key="r2", name="Region 2", where="y0 = 18432, x0 = 12288", A=f"{S}/A2_r2", lab=f"{S}/pilot_r2/s1_ds4_lab.npz", canon="npy",
      blurb="A second, non-overlapping region fetched to test the result. Here the unregularised gradient collapsed in all four seeds and the regularised one changed nothing.",
      cond=[("i5_s1", "Idea 5 gradient", "Seed 1. All four seeds collapsed here."), ("i5_s2_cons", "Idea 5 gradient + coarse agreement", "Seed 2, the best of four; no real change."),
            ("pl_s0", "Pseudo-labels", "The model is trained on its own confident pixels."), ("i5_null_s0", "Idea 5 gradient on scrambled input", "Control: trained on block-shuffled CT, shown on real CT."),
            ("oracle_s0", "Real labels", "Ceiling: trained on the hand labels of the left half.")])]
def best_win(m, x0, x1, w=1280, st=64):
    ii = np.pad(np.cumsum(np.cumsum(m.astype(np.int64), 0), 1), ((1, 0), (1, 0))); best = (-1, 0, 0)
    for y in range(0, m.shape[0] - w + 1, st):
        for x in range(x0, x1 - w + 1, st):
            v = ii[y + w, x + w] - ii[y, x + w] - ii[y + w, x] + ii[y, x]
            if v > best[0]: best = (v, y, x)
    return best[1], best[2], w
def overlay(ink, size):
    o = np.zeros((size, size, 4), np.uint8); m = cv2.resize(ink.astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_AREA) > 127
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cs, -1, (31, 138, 255, 255), 2, cv2.LINE_AA); return b64(o, ".png")
out = []
for rg in REG:
    L = np.load(rg["lab"]); ink, sup = L["ink"], L["sup"]; labimg = np.where(sup, np.where(ink, 255, 96), 0).astype(np.uint8)
    canon = (cv2.resize(cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA) if rg["canon"] == "png" else u8(np.load(f"{rg['A'].replace('A2', 'pilot')}/canon.npy").astype(np.float32)))
    e0 = json.load(open(f"{rg['A']}/none/eval.json"))["0"]; ap0 = (e0["ADAPT"]["AP"], e0["HOLD"]["AP"])
    panels = [dict(t="Hand labels", n="White: ink. Grey: labelled as no ink. Black: not labelled, so not scored.", img=labimg, ap=None),
              dict(t="Standard Scroll 1 model", n="Trained with labels from this scroll. Shown for reference; it is not part of the experiment.", img=canon, ap=None),
              dict(t="Weak model, before adaptation", n="Trained on three other scrolls only. Every run below starts here.", img=u8(np.load(f"{rg['A']}/none/map000.npy").astype(np.float32)), ap=ap0, d=None)]
    for run, t, n in rg["cond"]:
        f = f"{rg['A']}/{run}/map100.npy"
        if not (os.path.exists(f) and os.path.exists(f"{rg['A']}/{run}/eval.json")): continue
        e = json.load(open(f"{rg['A']}/{run}/eval.json"))["100"]; ap = (e["ADAPT"]["AP"], e["HOLD"]["AP"]); panels.append(dict(t=t, n=n + " After 100 steps.", img=u8(np.load(f).astype(np.float32)), ap=ap, d=(ap[0] - ap0[0], ap[1] - ap0[1])))
    m = ink & sup; wins = [("whole", "Whole region", "2.95 cm across. The red line splits the half the adaptation trained on (left) from the half it never saw (right).", (0, 0, 3072), 640)]
    y, x, w = best_win(m, 1536, 3072); wins.append(("right", "Close-up, untouched half", "1.2 cm across, the most heavily labelled part of the right half.", (y, x, w), 512))
    y, x, w = best_win(m, 0, 1536); wins.append(("left", "Close-up, adapted half", "1.2 cm across, the most heavily labelled part of the left half.", (y, x, w), 512))
    groups = []
    for key, title, note, (y, x, w), size in wins:
        ims = [dict(t=p["t"], n=p["n"], ap=p["ap"], d=p.get("d"), src=b64(cv2.resize(p["img"][y:y + w, x:x + w], (size, size), interpolation=cv2.INTER_AREA), q=80 if key == "whole" else 78)) for p in panels]
        groups.append(dict(key=key, title=title, note=note, ov=overlay(ink[y:y + w, x:x + w] & sup[y:y + w, x:x + w], size), ims=ims))
    out.append(dict(rg=rg, ap0=ap0, groups=groups, supfrac=(float(sup[:, :1536].mean()), float(sup[:, 1536:].mean()))))
def ap_html(p):
    if p["ap"] is None: return ""
    def one(side, v, d):
        dd = "" if d is None else f' <span class="{"up" if d > 0.01 else "down" if d < -0.01 else "flat"}">{d:+.2f}</span>'
        return f'<span class="ap"><span class="side">{side}</span> {v:.2f}{dd}</span>'
    d = p["d"] or (None, None); return f'<p class="aps">{one("left", p["ap"][0], d[0])}{one("right", p["ap"][1], d[1])}</p>'
H = []
for o in out:
    rg = o["rg"]; H.append(f'<section class="region" id="{rg["key"]}" data-region="{rg["key"]}"><div class="rhead"><h2>{rg["name"]}</h2><p class="where">Scroll 1 segment 20230702185753, {rg["where"]}, 12,288 px at 2.4 µm</p></div><p class="blurb">{html.escape(rg["blurb"])} Labelled share of the area: {o["supfrac"][0]*100:.0f}% of the left half, {o["supfrac"][1]*100:.0f}% of the right.</p>')
    for g in o["groups"]:
        H.append(f'<h3>{g["title"]}</h3><p class="gnote">{html.escape(g["note"])}</p><div class="grid {g["key"]}">')
        for p in g["ims"]:
            H.append(f'<figure><button class="wrap" type="button" aria-label="Enlarge: {html.escape(p["t"])}"><img src="{p["src"]}" alt="{html.escape(p["t"])}" loading="lazy"><img class="ov" src="{g["ov"]}" alt="" aria-hidden="true"></button><figcaption><p class="t">{html.escape(p["t"])}</p>{ap_html(p)}<p class="n">{html.escape(p["n"])}</p></figcaption></figure>')
        H.append("</div>")
    H.append("</section>")
PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "inkmap_page.tmpl.html")).read().replace("{{SECTIONS}}", "\n".join(H))
open(sys.argv[1], "w").write(PAGE); print("wrote", sys.argv[1], round(len(PAGE) / 1e6, 2), "MB;", [(o["rg"]["key"], len(o["groups"][0]["ims"])) for o in out])
