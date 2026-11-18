"""Line-context decoding: classifier posteriors x Greek char 5-gram LM (beam search) on contiguous runs of
annotated letters. Controls: shuffled letter order, mirrored line (h-flip crops + reversed order)."""
import sys, json, math, pickle, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/greek_htr")
import evaluate as E
from greek_lm import LM, LETTERS as LMLET
P = "/home/lucaswiman/personal/scrollprize"
RUN = sys.argv[1]
ck = E.load(RUN); LET = ck["letters"]; NOISE = len(LET) - 1
lm = pickle.load(open(f"{P}/data/greek_htr/greek_lm5.pkl", "rb"))
d = np.load(f"{P}/data/greek_htr/eval_real.npz"); names = list(d["names"]); X = torch.from_numpy(d["X"]).float().unsqueeze(1).cuda(); Y = d["Y"]
def idx(prefix, keys, y):
    r = []
    for k in keys:
        c = [i for i, n in enumerate(names) if n.startswith(prefix + "_") and n.split("_")[2] == str(k) and abs(int(n.split("_")[3]) - y) < 200]
        assert len(c) == 1, (prefix, k, c); r.append(c[0])
    return r
RUNS = {
 "off495 ΟΝΗϹΕΧΟΝΤΩΝ": idx("s1off", [1030, 1190, 1440, 1610, 1780, 1990, 2230, 2400, 2600, 2810, 3020], 1470),
 "off720 ϹΟΤΕΩ": idx("s1off", [2350, 2520, 2720, 3000, 3160], 2200),
 "off610 ΤϹΠΕΡΙΤΗϹ": idx("s1off", [1950, 2250, 2430, 2600, 2900, 3070, 3140, 3320, 3500], 1860),
 "crop0 ΡΙΤΗΡ": idx("s1", [1150, 1440, 1600, 2150, 2580], 50),
 "crop3 ΧΟΝΤΩ": idx("s1", [510, 850, 1140, 1550, 2080], 2040),
 "crop4 ΤϹΠΕΡΙ": idx("s1", [310, 850, 1260, 1800, 2190, 2530], 2780),
}
def beam(logp, lam, B=64):
    beams = [("", 0.0)]
    for t in range(len(logp)):
        cand = []
        for s, sc in beams:
            for c in np.argsort(-logp[t])[:8]:
                if c == NOISE: continue
                ch = LET[c]; cand.append((s + ch, sc + logp[t, c] + lam * math.log(lm.prob(s[-4:], ch))))
        cand.sort(key=lambda z: -z[1]); beams = cand[:B]
    return beams[0][0]
with torch.no_grad():
    Pr = E.predict(X, tta=True).cpu().numpy(); Ph = E.predict(X.flip(3), tta=True).cpu().numpy()
lp, lph = np.log(Pr + 1e-6), np.log(Ph + 1e-6)
rng = np.random.RandomState(0); out = {}
for lam in (0.0, 0.5, 1.0):
    tot = {"real": [0, 0], "shuffled": [0, 0]}; hall = {"shuffled_changed": [0, 0], "mirror_letters": []}
    for name, ii in RUNS.items():
        gt = "".join(LET[Y[i]] for i in ii)
        pr = beam(lp[ii], lam); tot["real"][0] += sum(a == b for a, b in zip(pr, gt)); tot["real"][1] += len(gt)
        for r in range(5):
            perm = rng.permutation(len(ii)); jj = [ii[k] for k in perm]; g2 = "".join(LET[Y[i]] for i in jj)
            p2 = beam(lp[jj], lam); p0 = beam(lp[jj], 0.0)
            tot["shuffled"][0] += sum(a == b for a, b in zip(p2, g2)); tot["shuffled"][1] += len(g2)
            hall["shuffled_changed"][0] += sum(a != b for a, b in zip(p2, p0)); hall["shuffled_changed"][1] += len(g2)
        mi = ii[::-1]; pm = beam(lph[mi], lam)
        hall["mirror_letters"].append(f"{name.split()[0]}:{pm}")
        if lam == 1.0 or lam == 0.0: out[f"lam{lam} {name}"] = pr
    out[f"lam{lam} acc_real"] = round(tot["real"][0] / tot["real"][1], 3)
    out[f"lam{lam} acc_shuffled_order"] = round(tot["shuffled"][0] / tot["shuffled"][1], 3)
    out[f"lam{lam} frac_changed_by_LM_on_shuffled"] = round(hall["shuffled_changed"][0] / hall["shuffled_changed"][1], 3)
    out[f"lam{lam} mirrored_line_decodes"] = " ".join(hall["mirror_letters"])
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(f"{RUN}/lm_decode.json", "w"), ensure_ascii=False, indent=1)
