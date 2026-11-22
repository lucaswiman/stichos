"""Match single-plane acquisition and marginalize CT contrast polarity on rolled donors and Handmer's frame."""

import json

import cv2
import numpy as np
from plane_probe import OUT, infer, load_net, probe, score, write
from plane_rolled_donors import STORE
from plane_ssl import ROOT
from sklearn.metrics import average_precision_score, roc_auc_score


def measure(net, x):
    planes = np.repeat(x, 3, axis=1)
    ix = np.arange(len(x))
    return (infer(net, planes, ix) + infer(net, -planes, ix)) * 0.5


def main():
    prior = OUT.parent / "original_crackle"
    source = cv2.imread(
        str(ROOT / "data/crackle/original/author_original.png"), cv2.IMREAD_UNCHANGED
    )
    raw = source.astype("float32")
    reg = json.loads((prior / "native_registration.json").read_text())
    historical = {}
    for name in ("pi", "sigma"):
        with np.load(prior / (name + "_native_map.npz")) as ref:
            lab, eligible = ref["reference"], ref["eligible"]
        y, x = np.mgrid[4 : lab.shape[0] - 4 : 4, 4 : lab.shape[1] - 4 : 4].reshape(
            2, -1
        )
        centers = (np.array(reg[name]["affine"]) @ np.stack((x, y, np.ones_like(x)))).T
        m = eligible[y, x] & (
            (centers >= 26) & (centers < np.array(raw.shape[::-1]) - 26)
        ).all(1)
        a = np.stack([cv2.getRectSubPix(raw, (24, 24), tuple(c)) for c in centers[m]])
        b = np.stack(
            [
                cv2.resize(
                    cv2.getRectSubPix(raw, (48, 48), tuple(c)),
                    (24, 24),
                    interpolation=cv2.INTER_AREA,
                )
                for c in centers[m]
            ]
        )
        historical[name] = (np.stack((a, b), axis=1), lab[y[m], x[m]])
    models = ["randomrank_31_0", "topology_all_31_9600", "topology_all_79_19200"]
    results = {}
    for tag in models:
        net = load_net(tag)
        features = []
        labels = []
        obj = []
        for p in sorted(STORE.glob("PHerc*.npz")):
            with np.load(p) as d:
                x, y = d["x"][:, [1, 4]], d["y"]
            features.append(measure(net, x))
            labels.extend(y)
            obj.extend([p.name.split("_")[0]] * len(y))
        x, y, w = np.concatenate(features), np.array(labels), np.array(obj)
        model = probe(x, y, w)
        row = {}
        for g in np.unique(w):
            m = w == g
            row[g] = float(
                average_precision_score(y[m], score(probe(x[~m], y[~m], w[~m]), x[m]))
            )
        for name, (values, truth) in historical.items():
            pred = score(model, measure(net, values))
            row[name] = float(roc_auc_score(truth, pred))
        results[tag] = row
    write(OUT / "single_plane.json", results)


if __name__ == "__main__":
    main()
