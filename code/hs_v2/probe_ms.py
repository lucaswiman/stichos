"""Multi-scale detector on the wide-T (PHerc0814, 2um) and wide-C display frames used by llm_labels_hr/cls_sliding.py.
Nominal letter height = 300 LR px (the probe's 200-400 LR px prior); search 0.6-2.5x with cross-scale NMS.
Saves annotated images: OLD vs NEW ensemble, mirror=0, + mirror=1 for NEW."""
import sys, os, json, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import msdet
R = "/home/lucaswiman/personal/scrollprize"; OUT = f"{R}/outputs/hs_v2/probe_ms"; os.makedirs(OUT, exist_ok=True)
ENS = sys.argv[1].split(",") if len(sys.argv) > 1 else None
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18)
NEWM = ENS or msdet.OLD + msdet.NEW
E = msdet.Ens(sorted(set(msdet.OLD + NEWM), key=(msdet.OLD + NEWM).index))
SUB = {"OLD": E.index(msdet.OLD), "NEW": E.index(NEWM)}
summary = {}
for run in ("probe_wideT_rot-35_nogrid", "probe_wideC_nogrid"):
    z = np.load(f"{R}/outputs/hs_v2/probe_inputs/{run}.npz"); img, vd, ppl = z["img"], z["vd"], float(z["px_per_lr"])
    Hn = 300 * ppl
    panels = []; summary[run] = {"H_nom_px": Hn}
    for mirror in (0, 1):
        res = msdet.detect(E, img, vd, Hn, SUB, mirror=mirror, stride_frac=0.2)
        base = img[:, ::-1] if mirror else img
        for name in ("OLD", "NEW"):
            if mirror and name == "OLD": pass
            r = res[name]
            summary[run][f"{name}_m{mirror}"] = dict(T10=r["T10"], n50=r["n50"], asym_n50=r["asym_n50"], top=[(d["letter"], round(d["p"], 2), round(d["side"] / 1.5 / Hn, 2)) for d in r["dets"][:8]])
            im = Image.fromarray((np.stack([base] * 3, -1) * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
            for k, d in enumerate(r["dets"]):
                if d["p"] < 0.5 and k >= 5: continue
                h = d["side"] / 1.5; col = (255, 200, 0) if d["p"] >= 0.5 else (120, 120, 255)
                b = [d["cx"] - h / 2, d["cy"] - h / 2, d["cx"] + h / 2, d["cy"] + h / 2]
                dr.rectangle(b, outline=col, width=3); dr.text((b[0], max(0, b[1] - 20)), f"{d['letter']}{d['p']:.2f} x{h / Hn:.1f}", fill=col, font=FONT)
            dr.rectangle([0, 0, im.size[0], 24], fill=(255, 255, 255)); dr.text((4, 2), f"{name} mirror={mirror} T10={r['T10']:.2f} n50={r['n50']}", fill=(0, 0, 0), font=FONT)
            panels.append(im)
    W, Hh = panels[0].size
    sheet = Image.new("RGB", (2 * W + 10, 2 * Hh + 10), "white")
    for k, p in enumerate(panels): sheet.paste(p, ((k % 2) * (W + 10), (k // 2) * (Hh + 10)))
    sheet.save(f"{OUT}/{run}_ms.png")
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1, ensure_ascii=False))
