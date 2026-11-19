"""Held-out checks for scorer candidates: two real map sets that were NOT used while iterating on the benchmark.
A2  = 53 distinct checkpoint maps of a weak ink model being adapted on Scroll 1 (13 runs x steps 10/25/50/100 plus the shared start;
      runs made later with a candidate scorer's own gradient, 'i5*', are excluded; label AP on the HOLD half
      ranges 0.28-0.84). Statistic: Spearman of the score (mean over the 10 HOLD frames) with HOLD label AP; and, per arm, the AP
      change from picking the step with the highest score ('selected gain') next to the best possible ('oracle gain').
T2  = official 2.4 um-scan Scroll 1 map vs the 1.129 um-scan map on aligned 1 cm frames; labels favour the 1.129 um map.
      Statistic: share of labelled frames where the score prefers the map with higher per-frame label AP.
usage: holdout.py   (evaluates the registered candidates)  -> outputs/scoring_eval/HW/holdout.md"""
import sys, os, json, glob, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision, cv2
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pages, bench, hw_model as H
from bench_arms import score_S
R = pages.R; dev = torch.device("cuda"); A2 = f"{R}/outputs/scorer_loss/A2"
A2_ORIG = ["none", "d2raw_s0", "d3_null_s0", "d3_s0", "d3_s1", "d3_s2", "d3_s3", "ent_s0", "oracle_s0", "pl_s0", "pl_s1", "pl_s2", "pl_s3", "post_s0"]
def a2_data():
    FR = [(y, x) for y in range(0, 2049, 512) for x in (1536, 2048)]; S, ap, key, ref = [], [], [], []
    for d in sorted(glob.glob(f"{A2}/*/eval.json")):
        a = os.path.basename(os.path.dirname(d)); e = json.load(open(d))
        for k in sorted((k for k in e if k.isdigit()), key=int):
            f = f"{A2}/{a}/map{int(k):03d}.npy"
            if not os.path.exists(f) or (k == "0" and a != "none") or a not in A2_ORIG: continue   # the original 53 checkpoints only (13 runs x 4 steps + the start)
            P = torch.from_numpy(np.load(f).astype(np.float32)).to(dev); fr = torch.stack([P[y:y + 1024, x:x + 1024] for y, x in FR])[:, None]
            S.append(pages.soft_rank(F.interpolate(fr, size=192, mode="area"))[:, 0].cpu().numpy()); ap.append(e[k]["HOLD"]["AP"]); key.append((a, int(k))); ref.append((e[k]["HOLD"]["V"], e[k]["HOLD"]["D2"]))
    return np.stack(S), np.array(ap), key, np.array(ref)
def t2_data():
    f = pickle.load(open(f"{R}/outputs/scoring_eval/T2/frames.pkl", "rb"))["n"]; ok = [i for i, l in enumerate(f["lab"]) if l is not None and l.get("ap_off") is not None and l.get("ap_p1") is not None]
    def S(a): x = torch.from_numpy(a[ok].astype(np.float32) / (255.0 if a.dtype == np.uint8 else 1.0)).to(dev)[:, None]; return F.interpolate(pages.soft_rank(x), size=192, mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    return S(f["off"]), S(f["p1"]), np.array([f["lab"][i]["ap_off"] for i in ok]), np.array([f["lab"][i]["ap_p1"] for i in ok])
_D = {}
def data():
    if not _D: _D["a2"] = a2_data(); _D["t2"] = t2_data()
    return _D
def a2_stats(sc, ap, key):
    rho = spearmanr(sc, ap).correlation; base = ap[key.index(("none", 0))]; s0 = sc[key.index(("none", 0))]; sel, orc = [], []
    for a in sorted({k[0] for k in key} - {"none"}):
        ii = [i for i, k in enumerate(key) if k[0] == a]; cs = np.array([s0] + [sc[i] for i in ii]); ca = np.array([base] + [ap[i] for i in ii]); sel.append(ca[int(np.argmax(cs))] - base); orc.append(ca.max() - base)
    return rho, float(np.mean(sel)), float(np.mean(orc)), int(np.sum(np.array(sel) < -0.01))
HDR = "| scorer | A2: Spearman with label AP (53 checkpoints) | A2: mean AP change at score-picked step (best possible) | A2: runs where the pick loses > 0.01 AP (of 13) | T2: frames preferring the 1.129 um map (judge 47/48, labels 41/64) |\n|---|---|---|---|---|"
def evaluate(name, fn):
    """fn: numpy [N,192,192] soft rank maps -> [N] scores (higher = better)."""
    D = data(); Sa, ap, key, ref = D["a2"]; sc = fn(Sa.reshape(-1, 192, 192)).reshape(Sa.shape[:2]).mean(1); rho, sel, orc, bad = a2_stats(sc, ap, key)
    So, Sp, ao, a1 = D["t2"]; d = fn(Sp) - fn(So); row = f"| {name} | {rho:+.3f} | {sel:+.3f} ({orc:+.3f}) | {bad} | {int((d > 0).sum())}/{len(d)} |"; print(row, flush=True); return row
def ref_rows():
    D = data(); Sa, ap, key, ref = D["a2"]; out = []
    for j, n in ((0, "V, the never-differentiated scorer of the loss experiments (stored values)"), (1, "current scorer (stored values)")):
        rho, sel, orc, bad = a2_stats(ref[:, j], ap, key); out.append(f"| {n} | {rho:+.3f} | {sel:+.3f} ({orc:+.3f}) | {bad} | - |")
    So, Sp, ao, a1 = D["t2"]; out.append(f"| (T2 has {len(ao)} labelled frames; labels prefer the 1.129 um map in {(a1 > ao).sum()}) | | | | |"); return out
def arm_fn(arm):
    ms = H.load_arm(arm, dev); return lambda S: score_S(ms, S[None])[0]
def idea5_fn(tag):
    """Idea 5 scorer or one of its controls, rebuilt from the saved heads. Tag suffixes: _imagenet / _random (backbone), _ft (backbone trained too)."""
    hd = "mlp" if "_mlp" in tag else "linear"; bb = "imagenet" if "_imagenet" in tag else ("random" if "_random" in tag else "letter"); ft = tag.endswith("_ft"); nets = []
    for f, ck in enumerate(H.LETTER):
        pth = f"{R}/outputs/scoring_eval/HW/idea5/{tag}_head{f}.pt"
        if not os.path.exists(pth): break
        torch.manual_seed(f); m = torchvision.models.resnet18(weights=None)          # same construction order as training, so a frozen random backbone is reproduced
        if bb == "letter": c = torch.load(H.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
        elif bb == "imagenet": m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"), map_location="cpu"))
        m.fc = nn.Identity(); h = nn.Linear(512, 1) if hd == "linear" else nn.Sequential(nn.Linear(512, 128), nn.ReLU(True), nn.Linear(128, 1)); sd = torch.load(pth, map_location="cpu")
        if ft: m.load_state_dict({k[2:]: v for k, v in sd.items() if k.startswith("m.")}); h.load_state_dict({k[2:]: v for k, v in sd.items() if k.startswith("h.")})
        else: h.load_state_dict(sd)
        nets.append((m.to(dev).eval(), h.to(dev).eval()))
    @torch.no_grad()
    def fn(S):
        out = np.zeros(len(S))
        for i in range(0, len(S), 256):
            x = torch.from_numpy(S[i:i + 256].astype(np.float32)).to(dev)[:, None]; l = 0
            for m, h in nets:
                for k in range(4):
                    for fl in (False, True):
                        v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v
                        with torch.autocast("cuda", dtype=torch.bfloat16): ft_ = m((v.repeat(1, 3, 1, 1) - 0.45) / 0.25).float()
                        l = l + h(ft_)[:, 0]
            out[i:i + 256] = (l / (8 * len(nets))).cpu().numpy()
        return out
    return fn
if __name__ == "__main__":
    names = sys.argv[1:] or ["R192", "H192lo", "H192fz"]; rows = [HDR] + ref_rows(); print("\n".join(rows))
    for n in names: rows.append(evaluate(n, idea5_fn(n) if n.startswith("idea5") else arm_fn(n)))
    open(f"{R}/outputs/scoring_eval/HW/holdout.md", "w").write("\n".join(rows) + "\n")
