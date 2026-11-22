"""Positive ink control on optical fragments, alternative donor head and density diagnostic."""

import json

import numpy as np
from paris_empty import reference
from paris_visible_align import DATA
from paris_visible_compare import match_pairs
from plane_angles import CACHE as ANGLE_CT
from plane_angles import OUT as ANGLES
from plane_convergence import OUT, SIZES, SOURCE
from plane_convergence_ink import angle_inputs, encode, ranks
from plane_depth_probe import features, paris4
from plane_probe import CACHE, probe, score
from plane_scale_probe import load_net
from plane_scale_train import model_for, write_json
from sklearn.metrics import average_precision_score, roc_auc_score


def density():
    raw, pairs, _, labels, _ = angle_inputs("holdout")
    with np.load(ANGLE_CT / "holdout_gap.npz") as data:
        gaps, ids = data["images"][:, 0], data["ids"]
    rows = json.loads((ANGLES / "holdout_gap_sites.json").read_text())
    np.testing.assert_array_equal(ids, [r["site_id"] for r in rows])
    near = np.array([r["occupancy"] > 0 for r in rows])

    def auc(a, b):
        return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])

    raw_mean, gap_mean = raw.mean((1, 2, 3)), gaps.mean((1, 2, 3))
    result = {}
    for k in ("mean_raw_attenuation", *SIZES):
        if k == "mean_raw_attenuation":
            v, g = raw_mean, gap_mean
        else:
            v = np.load(ANGLES / f"holdout_{k}.npz")["holdout"][:, 0]
            g = np.load(ANGLES / f"holdout_gap_{k}.npz")["holdout_gap"][:, 0]
        result[k] = {
            "ink_v_near_empty_auc": auc(v[labels == 1], g[near]),
            "bare_v_near_empty_auc": auc(v[labels == 0], g[near]),
            "paired_ink_v_bare": float((v[pairs[:, 0]] > v[pairs[:, 1]]).mean()),
        }
    return result


def run():
    optical = np.load(CACHE / "optical.npy", mmap_mode="r")
    with np.load(CACHE / "optical_sites.npz") as data:
        y, fragments = data["label"], data["obj"]
    train = np.isin(fragments, [1, 2, 6])
    owners = np.where(fragments == 6, "PHerc0051", "PHercParis2")
    (ox, _, tiles), _ = paris4()
    old_pairs = np.arange(len(ox)).reshape(-1, 2)
    reg, ids, _, _ = reference()
    key = json.loads((DATA / "published_sites.json").read_text())
    rp, rb, _ = match_pairs(key, ids.tolist(), np.ones(len(ids), bool))
    hold, hp, hb, _, _ = angle_inputs("holdout")
    result = {"density": density(), "optical": {}, "matched_donor": {}}
    for size in SIZES:
        for trained in (False, True):
            net = (
                load_net(size, SOURCE / f"{size}_76800.pt", "cuda")
                if trained
                else model_for(size).cuda().eval()
            )
            tag = size + ("_76800" if trained else "_random")
            z = features(net, optical[train], "legacy_joint", "cuda", 96)
            head = probe(z, y[train], owners[train])
            tests = {}
            for i in (4, 5):
                mask = fragments == i
                pred = score(
                    head, features(net, optical[mask], "legacy_joint", "cuda", 96)
                )
                tests[str(i)] = {
                    "n": int(mask.sum()),
                    "prevalence": float(y[mask].mean()),
                    "ap": average_precision_score(y[mask], pred),
                }
            result["optical"][tag] = tests
            if trained:
                with np.load(SOURCE / f"readout_{size}.npz") as source:
                    w = source["material_weights"]
                result["matched_donor"][size] = {
                    "historical861": ranks(
                        features(net, ox, "fixed3", "cuda", 96) @ w,
                        old_pairs,
                        tiles,
                        True,
                    ),
                    "holdout44": ranks(encode(hold, net) @ w, hp, hb),
                    "registered39": ranks(
                        np.stack([encode(r, net) @ w for r in reg]), rp, rb
                    ),
                }
            print(tag, tests, flush=True)
    write_json(OUT / "controls.json", result)


if __name__ == "__main__":
    run()
