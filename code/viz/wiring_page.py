"""Builds the architecture / wiring page (outputs/wiring/wiring.html) for publishing as an artifact.
Shapes and parameter counts were printed from the real modules on 2026-11-19 (teacher_model.HybridInk, letterseg.LetterSeg, torchvision resnet18).
Images come from wiring_frames.py (outputs/wiring/frames.json). Results rows are read from RESULTS below; edit and re-run to update.
usage: wiring_page.py"""
import json, html
R = "/home/lucaswiman/personal/scrollprize"; IM = json.load(open(f"{R}/outputs/wiring/frames.json"))
esc = html.escape

# ---------- small SVG helpers (all coordinates are computed here, nothing is eyeballed in the markup) ----------
def defs(p):
    mk = lambda k: f'<marker id="{p}-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="mk-{k}"/></marker>'
    return "<defs>" + mk("ink") + mk("lab") + mk("grad") + "</defs>"
def box(x, y, w, h, lines, cls=""):
    """lines: list of (text, kind) with kind 't' title, 's' shape (mono), 'n' note"""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="bx {cls}"/>']; n = len(lines); step = 16; y0 = y + h / 2 - (n - 1) * step / 2 + 4
    for i, (t, k) in enumerate(lines): out.append(f'<text x="{x + w / 2}" y="{y0 + i * step:.1f}" text-anchor="middle" class="tx-{k}">{esc(t)}</text>')
    return "".join(out)
def arrow(pts, p, kind="ink", label=None, lx=None, ly=None, anchor="middle"):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts); out = f'<path d="{d}" class="ar ar-{kind}" marker-end="url(#{p}-{kind})"/>'
    if label: out += f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" class="tx-a tx-a-{kind}">{esc(label)}</text>'
    return out
def svg(p, W, H, body, label): return f'<svg class="dg" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}" style="min-width:{int(W * 0.78)}px;max-width:{int(W * 1.02)}px">{defs(p)}{body}</svg>'

# ---------- diagram 1: the loop ----------
def loop_diagram():
    p = "d1"; b = []; top, h = 44, 96
    b.append(box(16, top, 160, h, [("CT of the surface", "t"), ("[3072, 3072, 16]", "s"), ("one region, 9.6 µm px", "n")]))
    b.append(box(226, top, 190, h, [("Ink model", "t"), ("in [1, 17, 128, 128]", "s"), ("out [1, 128, 128]", "s"), ("35,073 weights train", "n-tr")], "tr"))
    b.append(box(466, top, 160, h, [("Ink map", "t"), ("[3072, 3072]", "s"), ("ink probability 0–1", "n")]))
    b.append(box(676, top, 170, h, [("1 cm frame, ranked", "t"), ("[1024, 1024]", "s"), ("→ [1, 192, 192]", "s")]))
    b.append(box(896, top, 170, h, [("Letter model", "t"), ("LetterSeg", "n"), ("12.5 M weights, frozen", "n")]))
    for i, (t, s) in enumerate([("Ink pixels", "[1, 192, 192]"), ("Letter per place", "[25, 48, 48]"), ("Letter centres", "[1, 48, 48]")]): b.append(box(1106, 20 + i * 50, 150, 42, [(t, "t"), (s, "s")]))
    b.append(arrow([(176, 92), (224, 92)], p, label="128 px tiles", lx=200, ly=34)); b.append(arrow([(416, 92), (464, 92)], p, label="blend tiles", lx=441, ly=34))
    b.append(arrow([(626, 92), (674, 92)], p, label="cut, shrink, rank", lx=651, ly=34)); b.append(arrow([(846, 92), (894, 92)], p))
    for i in range(3): b.append(arrow([(1066, 92), (1086, 92), (1086, 41 + i * 50), (1104, 41 + i * 50)], p))
    # route 1: labels
    b.append(box(676, 232, 170, 64, [("Label map", "t"), ("[3072, 3072]", "s"), ("ink ≥ 0.6 · background ≤ 0.1", "n")], "lab"))
    b.append(box(436, 232, 190, 64, [("Ink loss on labelled pixels", "t"), ("½ (cross-entropy + Dice)", "n")], "lab"))
    b.append(arrow([(1146, 162), (1146, 264), (848, 264)], p, "lab", "route 1: traced ink pixels become labels", 1000, 256)); b.append(arrow([(676, 264), (628, 264)], p, "lab"))
    b.append(arrow([(436, 264), (296, 264), (296, 142)], p, "lab", "updates the trainable weights", 286, 318, "end"))
    # route 2: gradient
    b.append(box(896, 350, 360, 84, [("Letter loss", "t"), ("− strength of letter centres + 0.3 × naming entropy", "n"), ("+ λ × KL(mix of letters read ‖ Greek letter frequencies)", "n")], "grad"))
    b.append(arrow([(1216, 162), (1216, 348)], p, "grad", "letters, centres", 1208, 322, "end"))
    b.append(arrow([(896, 392), (346, 392), (346, 142)], p, "grad", "route 2: gradient, back through the frozen letter model, the ranking and the map", 620, 384))
    return svg(p, 1272, 452, "".join(b), "The loop: CT tiles go through the ink model to an ink map; a 1 cm frame of the map is shrunk and ranked and read by the letter model, whose outputs return to the ink model either as traced labels or as a gradient.")

# ---------- diagram 2 / 3: U-shaped networks ----------
def unet(p, W, enc, dec, bottom, top_in, top_out, heads, label, enc_x=250, dec_x=640, bw=220, lev0=150, dy=74, bh=52, skip_labels=None):
    b = []; n = len(enc)
    b.append(box(*top_in[0], top_in[1], top_in[2])); b.append(box(*top_out[0], top_out[1], top_out[2])) if top_out else None
    for i, (lines, cls) in enumerate(enc): b.append(box(enc_x, lev0 + i * dy, bw, bh, lines, cls))
    for i, (lines, cls) in enumerate(dec): b.append(box(dec_x, lev0 + i * dy, bw, bh, lines, cls))
    by = lev0 + n * dy; bx = (enc_x + dec_x) / 2; b.append(box(bx, by, bw, bh, bottom[0], bottom[1]))
    cx_e, cx_d = enc_x + bw / 2, dec_x + bw / 2
    b.append(arrow([(cx_e, top_in[0][1] + top_in[0][3]), (cx_e, lev0 - 2)], p)) if top_in[3] else None
    for i in range(n - 1): b.append(arrow([(cx_e, lev0 + i * dy + bh), (cx_e, lev0 + (i + 1) * dy - 2)], p, label="½ size" if i == 0 else None, lx=cx_e + 8, ly=lev0 + i * dy + bh + 15, anchor="start"))
    b.append(arrow([(cx_e, lev0 + (n - 1) * dy + bh), (cx_e, by + bh / 2), (bx - 2, by + bh / 2)], p))
    b.append(arrow([(bx + bw, by + bh / 2), (cx_d, by + bh / 2), (cx_d, lev0 + (n - 1) * dy + bh + 2)], p))
    for i in range(n - 1, 0, -1): b.append(arrow([(cx_d, lev0 + i * dy), (cx_d, lev0 + (i - 1) * dy + bh + 2)], p, label="×2 size" if i == 1 else None, lx=cx_d + 8, ly=lev0 + i * dy - 7, anchor="start"))
    b.append(arrow([(cx_d, lev0), (cx_d, top_out[0][1] + top_out[0][3] + 2)], p)) if top_out else None
    for i in range(n): b.append(arrow([(enc_x + bw, lev0 + i * dy + bh / 2), (dec_x - 2, lev0 + i * dy + bh / 2)], p, label=(skip_labels or {}).get(i), lx=(enc_x + bw + dec_x) / 2, ly=lev0 + i * dy + bh / 2 - 7))
    for (x, y, w, h, lines, cls, src_level) in heads:
        b.append(box(x, y, w, h, lines, cls)); b.append(arrow([(dec_x + bw, lev0 + src_level * dy + bh / 2), (x - 20, lev0 + src_level * dy + bh / 2), (x - 20, y + h / 2), (x - 2, y + h / 2)], p))
    return svg(p, W, by + bh + 24, "".join(b), label)
def ink_diagram():
    enc = [([("Stem conv + stage 0 · 1 block", "t"), ("[32, 128, 128]", "s")], ""), ([("Stage 1 · 3 blocks", "t"), ("[64, 64, 64]", "s")], ""), ([("Stage 2 · 4 blocks", "t"), ("[128, 32, 32]", "s")], ""), ([("Stage 3 · 6 blocks", "t"), ("[256, 16, 16]", "s")], ""), ([("Stage 4 · 6 blocks", "t"), ("[320, 8, 8]", "s")], "")]
    dec = [([("Up, join, conv", "t"), ("[64, …] → [32, 128, 128]", "s")], ""), ([("Up, join, conv", "t"), ("[128, …] → [64, 64, 64]", "s")], ""), ([("Up, join, conv", "t"), ("[256, …] → [128, 32, 32]", "s")], ""), ([("Up, join, conv", "t"), ("[512, …] → [256, 16, 16]", "s")], ""), ([("Up, join, conv", "t"), ("[640, …] → [320, 8, 8]", "s")], "")]
    b_in = ((250, 30, 220, 84), [("Depth fusion", "t"), ("→ [32, 128, 128]", "s"), ("7,425 weights, all train", "n-tr")], "tr", True)
    b_out = ((640, 44, 220, 56), [("1×1 conv: ink logits", "t"), ("[1, 128, 128]", "s")], "")
    s = unet("d2", 900, enc, dec, ([("Stage 5 · 6 blocks", "t"), ("[320, 4, 4]", "s")], ""), b_in, b_out, [], "The ink model: a depth-fusion step collapses 17 CT planes into 32 feature maps, then a six-level residual encoder and a five-step decoder with skip connections produce one ink logit per pixel.", skip_labels={0: "skip: same-size features"})
    extra = box(16, 44, 180, 56, [("CT tile", "t"), ("[1, 17, 128, 128]", "s")]) + arrow([(196, 72), (248, 72)], "d2")
    return s.replace("</defs>", "</defs>" + extra, 1)
def letter_diagram():
    enc = [([("Ranked frame (input)", "t"), ("[1, 192, 192]", "s")], ""), ([("Conv 7×7, stride 2", "t"), ("[64, 96, 96]", "s")], ""), ([("Pool + layer 1 · 2 blocks", "t"), ("[64, 48, 48]", "s")], ""), ([("Layer 2 · 2 blocks", "t"), ("[128, 24, 24]", "s")], ""), ([("Layer 3 · 2 blocks", "t"), ("[256, 12, 12]", "s")], "")]
    dec = [([("Up, join, conv", "t"), ("[33, …] → [16, 192, 192]", "s")], ""), ([("Up, join, conv", "t"), ("[128, …] → [32, 96, 96]", "s")], ""), ([("Up, join, conv", "t"), ("[160, …] → [64, 48, 48]", "s")], ""), ([("Up, join, conv", "t"), ("[256, …] → [96, 24, 24]", "s")], ""), ([("Up, join, conv", "t"), ("[768, …] → [128, 12, 12]", "s")], "")]
    heads = [(930, 150, 190, 52, [("Ink pixels", "t"), ("[1, 192, 192]", "s")], "out", 0), (930, 266, 190, 52, [("Letter per place", "t"), ("[25, 48, 48]", "s")], "out", 2), (930, 330, 190, 52, [("Letter centres", "t"), ("[1, 48, 48]", "s")], "out", 2)]
    b_in = ((250, 44, 220, 56), [("1 cm of ink map", "t"), ("[1024, 1024] → shrink → rank", "s")], "", True)
    s = unet("d3", 1140, enc, dec, ([("Layer 4 · 2 blocks", "t"), ("[512, 6, 6]", "s")], ""), b_in, None, heads, "The letter model: a ResNet-18 encoder over a whole ranked frame, a decoder with skip connections, and three outputs: ink pixels at full size, and letter class and letter centres at quarter size.")
    # the decoder top arrow to 'Three outputs' is conceptual; remove the arrow from the top decoder box to the top-right note by leaving it (it reads as 'outputs')
    return s

# ---------- tables ----------
def table(head, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head); tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
sh = lambda s: f'<span class="shape">{s}</span>'
SCALES = table(["Thing", "Size in pixels", "Size on the papyrus"], [
    ["One pixel of the ink map", "1", "9.6 µm"], ["Tile the ink model sees at once", "128 × 128, 17 planes deep", "1.2 mm"],
    ["One letter of this scroll", "about 300–450 tall", "about 3–4 mm"], ["Frame the letter model sees at once", "1024 × 1024, shrunk to 192 × 192", "9.8 mm (so 51 µm per working pixel)"],
    ["A letter at the letter model's working scale", "about 55–85 tall", ""], ["One cell of the letter and centre outputs", "4 × 4 working pixels", "0.2 mm"], ["One test region", "3072 × 3072", "2.95 cm"]])
INK_ROWS = table(["Step", "What it does", "Output tensor", "Weights"], [
    ["Input tile", "17 CT planes around the surface (16 planes, the last one repeated). Each tile is clipped to its 1st–99th percentile, centred on its median and divided by 1.4826 × the median absolute deviation.", sh("[B, 1, 17, 128, 128]"), "—"],
    ["Depth fusion: features", "Two 3 × 3 × 3 convolutions, each followed by instance normalisation and a leaky ReLU.", sh("[B, 16, 17, 128, 128]"), "7,408"],
    ["Depth fusion: attention", "A 1 × 1 × 1 convolution gives one score per plane and pixel; a softmax over the 17 planes turns the scores into weights.", sh("[B, 1, 17, 128, 128]"), "17"],
    ["Depth fusion: collapse", "The weighted sum over depth and the maximum over depth are stacked. Depth is gone from here on.", sh("[B, 32, 128, 128]"), "—"],
    ["Encoder", "A stem convolution, then six stages of residual blocks (1, 3, 4, 6, 6, 6 blocks). Each stage after the first halves the size. A block is two 3 × 3 convolutions with instance normalisation.", sh("[B, 32, 128, 128]") + " … " + sh("[B, 320, 4, 4]"), "30,216,608"],
    ["Decoder", "Five steps. Each doubles the size with a transposed convolution, joins the encoder features of the same size, and applies one 3 × 3 convolution.", sh("[B, 320, 8, 8]") + " … " + sh("[B, 32, 128, 128]"), "4,322,432"],
    ["Head", "A 1 × 1 convolution gives one logit per pixel; a sigmoid turns it into an ink probability.", sh("[B, 1, 128, 128]"), "33"],
    ["Whole map", "Tiles are taken every 64 pixels and blended with a Hann window.", sh("[3072, 3072]"), "—"]], "wide")
LS_ROWS = table(["Output", "Tensor", "Meaning", "Trained against"], [
    ["Ink pixels", sh("[B, 1, 192, 192]"), "Probability that each working pixel is a stroke of handwriting.", "The clean stroke mask of the planted page."],
    ["Letter per place", sh("[B, 25, 48, 48]"), "For each 4 × 4 cell: which of the 24 Greek letters it belongs to, or none (class 25).", "The letter whose box covers the cell, where there is a stroke; none elsewhere."],
    ["Letter centres", sh("[B, 1, 48, 48]"), "A bump at the middle of each letter. Peaks are the letters it found.", "A Gaussian bump (2 cells wide) at each letter's centre."]])
CLF_ROWS = table(["Step", "Output tensor"], [
    ["Window centred on one letter, the letter filling about two thirds of it", sh("[B, 1, 128, 128]")], ["Repeated to three channels and shifted to the range the network was trained on", sh("[B, 3, 128, 128]")],
    ["7 × 7 convolution, stride 2, then max-pool", sh("[B, 64, 32, 32]")], ["Four residual layers", sh("[B, 64, 32, 32]") + " → " + sh("[B, 128, 16, 16]") + " → " + sh("[B, 256, 8, 8]") + " → " + sh("[B, 512, 4, 4]")],
    ["Average over the window", sh("[B, 512]")], ["Linear layer: 24 letters plus “not a letter”", sh("[B, 25]")]])
LOSS_ROWS = table(["Term", "Computed from", "What it pushes the ink map toward"], [
    ["− centre strength", "The mean of the 40 strongest values in " + sh("[1, 48, 48]") + " letter centres.", "More letters, each with a clear middle."],
    ["+ 0.3 × naming entropy", "At each cell the model takes for a letter, the entropy over the 24 letters in " + sh("[25, 48, 48]") + ".", "Shapes that are one definite letter, not a smear between several."],
    ["+ λ × diversity", "The mix of letters read, summed over the frame and averaged over recent frames, compared (KL divergence) with how often each letter occurs in Greek text.", "A natural spread of letters. A weave pattern read as Η, Π, Τ again and again is penalised."],
    ["+ ink budget", "The frame's mean ink against the starting model's mean ink.", "No flooding the frame with ink or emptying it."],
    ["+ traced pixels (optional)", "Route 1's ink loss, with the labels re-traced on the current map every step.", "Agreement with what the letter model itself traces."]])
RESULTS = json.load(open(f"{R}/outputs/wiring/results.json"))
RES_ROWS = table(["Question", "Result"], [[esc(q), a] for q, a in RESULTS["rows"]])

def fig(name, cap, shape): return f'<figure class="pn"><div class="imgw"><img src="data:image/jpeg;base64,{IM[name]}" alt="{esc(cap)}" width="256" height="256"></div><figcaption><span class="pt">{cap}</span><span class="shape">{shape}</span></figcaption></figure>'
def strip(tag, title, note):
    return f'<div class="strip"><div class="st"><h3>{title}</h3><p class="note">{note}</p></div><div class="panels">' + fig("ct", "CT, one of 16 planes", "[1024, 1024]") + fig(f"{tag}_map", "Ink map frame", "[1024, 1024]") + fig(f"{tag}_rank", "Shrunk and ranked", "[1, 192, 192]") + fig(f"{tag}_ink", "Letter model: ink pixels", "[1, 192, 192]") + fig(f"{tag}_ctr", "Letter model: centres, named", "[1, 48, 48]") + "</div></div>"

def cfig(name, cap): return f'<figure class="pn"><div class="imgw"><img src="data:image/jpeg;base64,{IM[name]}" alt="{esc(cap)}" width="384" height="384"></div><figcaption><span class="pt">{cap}</span></figcaption></figure>'
COLLAPSE = '<div class="panels four">' + cfig("col_start", "Weak model's map (start)") + cfig("col_grad", "After route 2") + cfig("col_graddiv", "After route 2 with the letter-mix term") + cfig("col_std", "Standard model's map") + "</div>"
PAGE = open(f"{R}/code/viz/wiring_page.tmpl.html").read()
for k, v in dict(LOOP=loop_diagram(), INKDIAG=ink_diagram(), LSDIAG=letter_diagram(), SCALES=SCALES, INK_ROWS=INK_ROWS, LS_ROWS=LS_ROWS, CLF_ROWS=CLF_ROWS, LOSS_ROWS=LOSS_ROWS, RES_ROWS=RES_ROWS, RES_NOTE=RESULTS["note"], COLLAPSE=COLLAPSE,
                 STRIP_GOOD=strip("good", "On a good map", "The standard model's map of the same place. The published text here is ΧΟΝ, from ἐχόντων."), STRIP_WEAK=strip("weak", "On the weak model's map", "The ink model trained only on other scrolls. The letter model places a band where the line is, and names the letters wrongly.")).items():
    PAGE = PAGE.replace("{{" + k + "}}", v)
assert "{{" not in PAGE, PAGE[PAGE.index("{{"):][:60]
open(f"{R}/outputs/wiring/wiring.html", "w").write(PAGE); print("wrote", len(PAGE) // 1024, "KB")
