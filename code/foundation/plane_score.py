"""Compare matched CT detectors using whole spatial blocks as resampling units."""

import numpy as np
from plane_probe import MODES, OUT, arrays, write
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def draws(y, pred, group, weights):
    sort = np.argsort(-pred, kind="stable")
    group, y = group[sort], y[sort]
    breaks = np.r_[0, np.flatnonzero(np.diff(pred[sort])) + 1]
    ap = []
    for w in np.array_split(weights, 25):
        n = w[:, group]
        pos = np.add.reduceat(n * y, breaks, axis=1)
        den = np.add.reduceat(n, breaks, axis=1).cumsum(1)
        precision = pos.cumsum(1) / np.maximum(1, den)
        ap.extend((precision * pos).sum(1) / np.maximum(1, pos.sum(1)))
    return np.array(ap)


def conf(v):
    return np.quantile(v, [0.025, 0.975]).tolist()


def stats(y, s, who, blocks):
    group, ind = np.unique(
        np.array([f"{o}_{b}" for o, b in zip(who, blocks)]), return_inverse=True
    )
    weights = np.zeros((1000, len(group)), dtype="int16")
    rng = np.random.default_rng(89271)
    for o in np.unique(who):
        ids = np.unique(ind[who == o])
        weights[:, ids] = rng.multinomial(
            len(ids), np.ones(len(ids)) / len(ids), len(weights)
        )
    result, boot = {}, {}
    for tag, p in s.items():
        a = p["0"]
        ap = average_precision_score(y, a)
        f, t, _ = roc_curve(y, a)
        vals = [
            roc_auc_score(y[ind == g], a[ind == g])
            for g in range(len(group))
            if np.unique(y[ind == g]).size == 2
        ]
        boot[tag] = draws(y, a, ind, weights)
        row = {
            "ap": float(ap),
            "auc": float(roc_auc_score(y, a)),
            "recall_at_10fpr": float(np.interp(0.1, f, t)),
            "ap_ci": conf(boot[tag]),
            "within_auc": float(np.mean(vals)) if vals else None,
        }
        if "1" in p:
            shifted = np.mean([average_precision_score(y, p[d]) for d in ("1", "2")])
            delta = boot[tag] - np.mean(
                [draws(y, p[d], ind, weights) for d in ("1", "2")], axis=0
            )
            row.update(
                shift_mean_ap=float(shifted),
                shift_gain=float(ap - shifted),
                shift_ci=conf(delta),
            )
        result[tag] = row
    for tag, row in result.items():
        for ref in (
            "random",
            "random_79_0",
            "dual+random",
            "scratch",
            "adapt_random_31_0",
            "PS8",
        ):
            if ref in boot and ref != tag:
                row["vs_" + ref] = [
                    row["ap"] - result[ref]["ap"],
                    *conf(boot[tag] - boot[ref]),
                ]
    return {
        "n": len(y),
        "prevalence": float(y.mean()),
        "blocks": len(group),
        "mixed_blocks": len(vals),
        "models": result,
    }


def compare():
    out = {}
    for mode in MODES:
        info = {}
        scores = {}
        for p in (OUT / "probes").glob("*"):
            f = p / (mode + ".npz")
            if not f.exists():
                continue
            wide = p.name.startswith("dual+")
            idx, y, _, _ = arrays(mode, True, wide)
            if len(y) != len(np.load(f)["0"]):
                raise ValueError(str(f))
            scores[p.name] = dict(np.load(f))
            info[p.name] = idx
        idx, y, _who, _b = arrays(mode, True)
        if mode == "rolled":
            ps = np.load(OUT.parent / "paris_transfer/scores.npz")["ps8_native"][
                :, 1
            ].reshape(-1)
            scores["PS8"] = {str(d): ps[idx + d * 144] for d in (0, 1, 2)}
            info["PS8"] = idx
        for wide in (False, True):
            ix, labels, owners, blocks = arrays(mode, True, wide)
            ss = {}
            for tag, values in scores.items():
                if not wide and tag.startswith("dual+"):
                    continue
                index = np.searchsorted(info[tag], ix)
                if np.max(index) >= len(info[tag]) or not np.array_equal(
                    info[tag][index], ix
                ):
                    raise ValueError(f"{tag} needs a common contiguous site table")
                ss[tag] = {k: v[index] for k, v in values.items()}
            for label in [*np.unique(owners), "pooled"]:
                use = owners == label if label != "pooled" else np.ones(len(ix), bool)
                out[f"{mode}_{'wide' if wide else 'native'}_{label}"] = stats(
                    labels[use],
                    {k: {d: v[use] for d, v in a.items()} for k, a in ss.items()},
                    owners[use],
                    blocks[use],
                )
    write(OUT / "comparison.json", out)


if __name__ == "__main__":
    compare()
