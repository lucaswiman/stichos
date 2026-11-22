"""Compare raw-CT ink ranking across the same Paris 4 spatial blocks."""

import json

import numpy as np
from plane_ssl import ROOT
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score
from whole_scan_train import OUT

MODELS = ("small", "large", "nonzero_small", "nonzero_large")


def draws_for_blocks(blocks):
    rows = json.loads((ROOT / "data/paris_transfer/plan.json").read_text())["rows"]
    cohort = np.array([rows[i]["cohort"] for i in blocks])
    counts = np.zeros((2000, len(blocks)), dtype=int)
    rng = np.random.default_rng(1343)
    for name in np.unique(cohort):
        mask = cohort == name
        n = mask.sum()
        counts[:, mask] = rng.multinomial(n, np.full(n, 1/n), size=len(counts))
    return counts


def bootstrap_ap(labels, group, score, counts):
    order = np.argsort(-score, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(score[order])), len(order)-1]
    estimates = []
    for c in np.array_split(counts, 50):
        w = c[:, group[order]]
        cum_y = (w * labels[order]).cumsum(1)[:, end]
        cum_n = w.cumsum(1)[:, end]
        precision = cum_y / np.maximum(cum_n, 1)
        increments = np.diff(cum_y, axis=1, prepend=0)
        estimates.extend((increments*precision).sum(1) / np.maximum(cum_y[:, -1], 1))
    return np.array(estimates)


def corpus_audit():
    cache = ROOT / "data/whole_scan"
    train, valid, blank = 0, 0, 0
    for p in sorted((cache / "valid").glob("*.npz")):
        with np.load(p) as d:
            tree = cKDTree(d["centers"])
            valid += len(d["centers"])
        for i in range(8):
            with np.load(cache / f"train_{i:03d}" / p.name) as d:
                assert tree.query(d["centers"], p=np.inf)[0].min() >= 56
                train += len(d["centers"])
                blank += int((d["ct"].max(axis=(1, 2, 3)) == 0).sum())
    assert (train, valid) == (13440, 1680)
    return dict(train_anchors=train, valid_anchors=valid, empty_training_boxes=blank)


def main():
    directory = OUT / "native_ink"
    scores, bootstrap = {}, {}
    for step in (9600, 19200):
        for tag in ("local_mean", "oriented", "random_small", "random_large", *MODELS):
            key = f"{tag}_{step}"
            src = f"{tag}_{19200 if tag not in MODELS else step}"
            record = json.loads((directory / f"{src}.json").read_text())
            with np.load(directory / f"{src}_scores.npz") as d:
                labels, blocks, pred = d["labels"], d["blocks"], d["score"]
            if not scores:
                original = (labels, blocks)
                unique, group = np.unique(blocks, return_inverse=True)
                counts = draws_for_blocks(unique)
            assert np.array_equal(labels, original[0]) and np.array_equal(blocks, original[1])
            assert abs(average_precision_score(labels, pred) - record["average_precision"]) < 1e-8
            bootstrap[key] = bootstrap_ap(labels, group, pred, counts)
            record["donor_macro_auc"] = float(np.mean([v["within_mixed_block_auc"] for v in record["donor_validation"].values()]))
            scores[key] = record
    differences = {}
    for tag in ("nonzero_small", "nonzero_large"):
        key = tag + "_19200"
        for comparison in ("local_mean", tag.removeprefix("nonzero_"), "oriented", "random_" + tag.removeprefix("nonzero_")):
            other = comparison + "_19200"
            differences[f"{tag}_minus_{comparison}"] = dict(
                ap=scores[key]["average_precision"] - scores[other]["average_precision"],
                interval=np.quantile(bootstrap[key]-bootstrap[other], [.025, .975]).tolist(),
            )
    audit = {}
    for tag in MODELS:
        curve = json.loads((OUT / tag / "curve.json").read_text())
        history = curve["history"]
        assert history[-1]["step"] == 19200
        fraction = float(np.mean([r["train_nonempty"] for r in history]))
        if tag.startswith("nonzero_"):
            assert fraction == 1.0
        moments = np.mean([r["normal_second_moment"] for r in history], axis=0)
        audit[tag] = dict(nonempty_fraction=fraction, normal_second_moment=moments.tolist(),
                          validation_nonempty=history[-1]["validation"]["nonempty_raw"])
    result = dict(corpus=corpus_audit(), training=audit, scores=scores, paired_ap=differences)
    (OUT / "results.json").write_text(json.dumps(result, indent=2)+"\n")
    lines = ["# Whole-scan random-angle pretraining", "",
             "Every model in this table receives the same 12 randomly oriented native CT views at each labeled location. The control called surface-oriented was pretrained on surface-oriented patches. Its ink readout receives the same arbitrary angles as all other models here. The readout was fitted on 11,113 sites from three physical donors. Paris 4 contributes 9,760 labeled sites in 71 blocks with 2,044 marked positives. Seven blocks contain both labels.", "",
             "| Encoder | Updates | Paris 4 AP | Paris 4 within-block AUROC | Donor leave-one-scroll-out within-block AUROC |",
             "|---|---:|---:|---:|---:|"]
    names = dict(local_mean="Local voxel mean", oriented="Surface-oriented pretraining", random_small="Random small", random_large="Random large",
                 small="Whole grid, small", large="Whole grid, large", nonzero_small="Exactly-zero patches excluded, small",
                 nonzero_large="Exactly-zero patches excluded, large")
    for tag in names:
        for step in ((9600,19200) if tag in MODELS else (19200,)):
            row = scores[f"{tag}_{step}"]
            updates = "—" if tag.startswith("random") or tag == "local_mean" else f"{step:,}"
            lines.append(f"| {names[tag]} | {updates} | {row['average_precision']:.3f} | {row['within_mixed_block_auc']:.3f} | {row['donor_macro_auc']:.3f} |")
    lines.extend(["", "The donor metric averages AUROC across mixed blocks within each held-out donor and then across the three donors. The Paris 4 AP intervals below resample whole blocks within each of the three annotated cohorts, conditional on this scroll and one training seed.", ""])
    for name, rec in differences.items():
        lo, hi = rec["interval"]
        lines.append(f"- {name.replace('_',' ')}. AP difference {rec['ap']:+.3f} with 95% interval [{lo:+.3f}, {hi:+.3f}].")
    lines.extend(["", "[Experiment protocol](protocol.md) · [Scores, uncertainty and sampling audit](results.json)", ""])
    (OUT / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
