"""Diagnostic for a page-level prior: which letters does the frozen letter classifier 'see' across a whole map, and how far is that
letter mix from the letter frequencies of Greek text? Compares the standard Scroll 1 map, the weak model's map, and the maps after
adaptation on the Idea 5 gradient (left = adapted half, right = untouched half)."""
import sys, os, glob, re, unicodedata, collections, numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm
R = wm.R; LET = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"); ms = wm.load_letters(); dev = wm.dev
cnt = collections.Counter()
for f in glob.glob(f"{R}/data/greek_htr/perseus_grc/*.xml"):
    t = re.sub(r"<[^>]+>", " ", open(f, encoding="utf8").read()); t = "".join(c for c in unicodedata.normalize("NFD", t) if not unicodedata.combining(c)).upper().replace("Σ", "Ϲ"); cnt.update(c for c in t if c in LET)
q = np.array([cnt[c] for c in LET], float); q /= q.sum(); np.save(f"{R}/outputs/scoring_eval/HW/wholemap/greek_letter_freq.npy", q)
print("Greek text letter frequencies (Perseus, %d letters): " % sum(cnt.values()) + " ".join(f"{c}{100*v:.0f}" for c, v in sorted(zip(LET, q), key=lambda x: -x[1])))
@torch.no_grad()
def hist(P):
    S = wm.norm_map(torch.from_numpy(np.ascontiguousarray(P)).to(dev)); best = None
    for v in wm.views(S):
        p = torch.stack([wm.dense_probs(m, v) for m in ms]).mean(0)[0]; e = float((1 - p[24]).mean()); h = p[:24].sum((1, 2)); h = (h / h.sum()).cpu().numpy(); top = p[:24].argmax(0).flatten(); th = np.bincount(top.cpu().numpy(), minlength=24) / len(top)
        if best is None or e > best[0]: best = (e, h, th)
    return best
def show(name, P):
    e, h, th = hist(P); kl = float((h * np.log((h + 1e-9) / q)).sum()); o = np.argsort(-h)[:6]
    print(f"{name:52s} letter share {e:.2f}  distance from Greek letter mix (KL) {kl:.3f}  top letters " + " ".join(f"{LET[i]}{100*h[i]:.0f}" for i in o), flush=True)
A2 = f"{R}/outputs/scorer_loss/A2"; canon = cv2.resize(cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
def halves(name, P):
    for h, sl in (("adapted half", slice(0, 1536)), ("untouched half", slice(1536, 3072))): show(f"{name}, {h}", cv2.resize(P[:, sl], (281, 562), interpolation=cv2.INTER_AREA))
halves("standard Scroll 1 model", canon); halves("weak model before", np.load(f"{A2}/none/map000.npy").astype(np.float32))
for a, k in (("i5_s0", 25), ("i5_s0", 100), ("i5_s1", 100), ("oracle_s0", 100), ("d3_s1", 100), ("ent_s0", 100)): halves(f"{a} step {k}", np.load(f"{A2}/{a}/map{k:03d}.npy").astype(np.float32))
rng = np.random.default_rng(0); b = canon[:3072, :3072].reshape(96, 32, 96, 32).swapaxes(1, 2).reshape(-1, 32, 32); halves("standard model, 32 px blocks shuffled", b[rng.permutation(len(b))].reshape(96, 96, 32, 32).swapaxes(1, 2).reshape(3072, 3072))
