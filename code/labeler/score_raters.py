"""Score the human and Fable raters against the answer keys.

Set 1 (104 labeler tiles): key = real vs synthetic-null catch trials (+ duplicate pairs).
Set 2 (150 LimeGS tiles): key = LimeGS positive/negative labels.
Uses whatever human ratings exist so far.
"""
import csv, json, os
import numpy as np

P = "/home/lucaswiman/personal/scrollprize/outputs"


def read_ratings(path, col="rating_0to3"):
    if not os.path.exists(path):
        return {}
    out = {}
    for r in csv.DictReader(open(path)):
        v = r.get(col, r.get("rating"))
        if v not in (None, ""):
            out[int(r["tile"])] = int(v)
    return out


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def spearman(a, b):
    from scipy.stats import spearmanr
    return spearmanr(a, b).correlation


def wkappa(a, b, k=4):
    a, b = np.asarray(a), np.asarray(b)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def set1():
    key = {k["tile"]: k for k in json.load(open(f"{P}/handwriting_score/rating_sheet_answer_key.json"))}
    H = read_ratings(f"{P}/labeler/ratings.csv")
    F = read_ratings(f"{P}/fable_labels/ratings_104.csv", "rating")
    Fsyn = {int(r["tile"]): r["synthetic"] for r in csv.DictReader(open(f"{P}/fable_labels/ratings_104.csv"))}
    print("=== Set 1: 104 Scroll 1 tiles (4 cm^2); key = real vs synthetic null ===")
    for name, R in [("human", H), ("fable", F)]:
        real = [R[t] for t in R if key[t]["kind"] in ("real", "dup")]
        null = [R[t] for t in R if key[t]["kind"] == "null"]
        print(f"{name:6s} n={len(R)}  hist={np.bincount(list(R.values()), minlength=4).tolist()}  "
              f"real-vs-null AUROC={auroc(real, null):.3f}  nulls rated>=2: {np.mean(np.array(null) >= 2):.2f}  "
              f"real rated 0: {np.mean(np.array(real) == 0):.2f}  mean null={np.mean(null):.2f}")
        # duplicate consistency: dup tile vs the real tile with same fid
        realtile = {k["fid"]: t for t, k in key.items() if k["kind"] == "real"}
        pairs = [(R[t], R[realtile[k["fid"]]]) for t, k in key.items()
                 if k["kind"] == "dup" and t in R and realtile.get(k["fid"]) in R]
        if pairs:
            d = np.array(pairs)
            print(f"        duplicates: n={len(d)} exact={np.mean(d[:, 0] == d[:, 1]):.2f} mean|diff|={np.abs(d[:, 0] - d[:, 1]).mean():.2f}")
    syn_true = [key[t]["kind"] == "null" for t in sorted(Fsyn)]
    syn_pred = [Fsyn[t] == "yes" for t in sorted(Fsyn)]
    tp = sum(a and b for a, b in zip(syn_true, syn_pred)); fp = sum(b and not a for a, b in zip(syn_true, syn_pred))
    fn = sum(a and not b for a, b in zip(syn_true, syn_pred))
    print(f"fable 'synthetic' guess: {tp} TP, {fp} FP, {fn} FN of {sum(syn_true)} nulls")
    common = sorted(set(H) & set(F))
    hr, fr = [H[t] for t in common], [F[t] for t in common]
    print(f"human vs fable: n={len(common)} exact={np.mean(np.array(hr) == np.array(fr)):.2f} "
          f"spearman={spearman(hr, fr):.2f} weighted-kappa={wkappa(hr, fr):.2f}")
    realc = [t for t in common if key[t]["kind"] != "null"]
    print(f"  real tiles only: n={len(realc)} spearman={spearman([H[t] for t in realc], [F[t] for t in realc]):.2f} "
          f"exact={np.mean([H[t] == F[t] for t in realc]):.2f}")
    cm = np.zeros((4, 4), int)
    for t in common:
        cm[H[t], F[t]] += 1
    print("  confusion (rows human 0-3, cols fable 0-3):\n", cm)


def set2():
    key = {int(k["tile"]): k for k in json.load(open(f"{P}/hs_v2/limegs_key/key.json"))}
    H = read_ratings(f"{P}/labeler_limegs/ratings.csv")
    F = read_ratings(f"{P}/fable_labels/ratings_limegs.csv", "rating")
    print("\n=== Set 2: 150 LimeGS tiles (1 cm^2); key = LimeGS positive/negative ===")
    for name, R in [("human", H), ("fable", F)]:
        if not R:
            print(f"{name}: no ratings yet"); continue
        pos = [R[t] for t in R if key[t]["label"] == "positive"]
        neg = [R[t] for t in R if key[t]["label"] == "negative"]
        msg = f"{name:6s} n={len(R)} (pos {len(pos)}, neg {len(neg)})  AUROC={auroc(pos, neg):.3f}"
        for thr in (2, 3):
            tpr = np.mean(np.array(pos) >= thr); fpr = np.mean(np.array(neg) >= thr)
            msg += f" | >= {thr}: TPR {tpr:.2f} FPR {fpr:.2f} acc {(tpr * len(pos) + (1 - fpr) * len(neg)) / (len(pos) + len(neg)):.2f}"
        print(msg)
        rounds = {}
        for t in R:
            if key[t]["label"] == "negative":
                rounds.setdefault(key[t]["round"], []).append(R[t])
        print("        negatives by source: " + ", ".join(f"{r}: n={len(v)} mean={np.mean(v):.2f} >=3:{np.mean(np.array(v) >= 3):.2f}" for r, v in sorted(rounds.items())))
    common = sorted(set(H) & set(F))
    if common:
        Fc = {t: F[t] for t in common}; Hc = {t: H[t] for t in common}
        pos = [t for t in common if key[t]["label"] == "positive"]; neg = [t for t in common if key[t]["label"] == "negative"]
        print(f"same {len(common)} tiles: human AUROC={auroc([Hc[t] for t in pos], [Hc[t] for t in neg]):.3f} "
              f"fable AUROC={auroc([Fc[t] for t in pos], [Fc[t] for t in neg]):.3f} "
              f"human-vs-fable spearman={spearman([Hc[t] for t in common], [Fc[t] for t in common]):.2f}")


if __name__ == "__main__":
    set1()
    set2()
