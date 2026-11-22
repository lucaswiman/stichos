"""Evaluate preselected reads on registered regions of Handmer's original frame and a 3D rolled cohort."""

import json
import pickle

import cv2
import numpy as np
import torch
from plane_probe import OUT, infer, load_net, score, write
from plane_ssl import ROOT, init, normalized, sample
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F


def main(tags, head, destination=None):
    init(36)
    prior = ROOT / "outputs/foundation/original_crackle"
    raw = cv2.imread(
        str(ROOT / "data/crackle/original/author_original.png"), cv2.IMREAD_UNCHANGED
    )
    reg = json.loads((prior / "native_registration.json").read_text())
    inputs = {}
    refs = {}
    for name in ("pi", "sigma"):
        d = np.load(prior / (name + "_native_map.npz"))
        truth = d["reference"]
        yy, xx = np.mgrid[4 : truth.shape[0] - 4 : 4, 4 : truth.shape[1] - 4 : 4]
        y, x = yy.ravel(), xx.ravel()
        a = np.array(reg[name]["affine"])
        center = (a @ np.stack((x, y, np.ones_like(x)))).T
        selected = d["eligible"][y, x] & (
            (center >= 13) & (center < np.array(raw.shape[::-1]) - 13)
        ).all(1)
        center = center[selected]
        im = raw.astype("float32")
        patches = np.stack([cv2.getRectSubPix(im, (24, 24), tuple(c)) for c in center])
        v = normalized(torch.from_numpy(patches[:, None]).repeat(1, 3, 1, 1))
        inputs[name] = v.cpu().numpy()
        refs[name] = (
            truth[y[selected], x[selected]],
            d["score"][y[selected], x[selected]],
        )
    d = np.load(ROOT / "data/raw_sheet/crackle_sites.npz")
    ct = torch.from_numpy(d["x"]).cuda()
    normal = F.normalize(
        torch.from_numpy(d["n"][:, ::-1].copy()).cuda().nan_to_num(), dim=1
    )
    ref = F.one_hot(normal.abs().argmin(1), 3).float()
    t = F.normalize(torch.cross(ref, normal, dim=1), dim=1)
    axes = torch.stack((t, torch.cross(normal, t, dim=1), normal), 1)
    cubes = []
    for i in range(0, len(ct), 64):
        n = len(ct[i : i + 64])
        z = sample(
            ct[i : i + 64],
            torch.full((n, 3), 17.5, device="cuda"),
            axes[i : i + 64],
            torch.ones(n, device="cuda"),
            (-2.0, 0.0, 2.0),
        )
        cubes.append(normalized(z).cpu().numpy())
    inputs["pilot"] = np.concatenate(cubes)
    cases = sorted(
        r["name"]
        for r in json.loads((ROOT / "data/crackle/transformer/test.json").read_text())
        if r["name"].startswith("pilot")
    )
    good = d["ok"].reshape(-1, 3)[:, [0, 2]].all(1)
    result = {}
    for tag in tags:
        row = {}
        net = load_net(tag)
        with open(OUT / "probes" / tag / (head + ".pkl"), "rb") as f:
            readout = pickle.load(f)
        for name, batch in inputs.items():
            if tag.startswith("flat+"):
                batch = np.repeat(batch[:, 1:2], 3, axis=1)
            pred = score(readout, infer(net, batch, np.arange(len(batch))))
            if name == "pilot":
                vals = pred.reshape(-1, 3)
                win = (vals[:, 0] > vals[:, 2]) + 0.5 * (vals[:, 0] == vals[:, 2])
                means = {
                    k: float(win[(np.array(cases) == k) & good].mean())
                    for k in sorted(set(cases))
                }
                row[name] = {
                    "pairs": int(good.sum()),
                    "region_wins": means,
                    "mean": float(np.mean(list(means.values()))),
                }
            else:
                lab, old = refs[name]
                row[name] = {
                    "n": len(lab),
                    "prevalence": float(lab.mean()),
                    "auc": float(roc_auc_score(lab, pred)),
                    "ap": float(average_precision_score(lab, pred)),
                    "prior_auc": float(roc_auc_score(lab, old)),
                }
        result[tag] = row
    write(
        OUT
        / (
            destination
            or ("original.json" if head == "optical" else head + "_original.json")
        ),
        result,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--head", default="optical")
    p.add_argument("--output-name")
    a = p.parse_args()
    main(a.tags, a.head, a.output_name)
