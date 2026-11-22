"""Test whether restoring two discarded CT density statistics changes frozen transfer."""

import json

import numpy as np
from paris_empty import reference
from paris_visible_align import DATA
from paris_visible_compare import match_pairs
from plane_angles import CACHE as ANGLE_CT
from plane_angles import OUT as ANGLES
from plane_convergence import OUT, SOURCE
from plane_convergence_ink import angle_inputs, encode, ranks
from plane_depth_probe import THIN, donor_sites, features, paris4
from plane_probe import probe, score
from plane_scale_probe import load_net
from plane_scale_train import write_json
from sklearn.metrics import roc_auc_score


def stats(x):
    return np.stack([x.mean((1, 2, 3)), np.log1p(x.std((1, 2, 3)))], 1)


def transform(data, kind):
    f, moment = data
    if kind == "embedding":
        return f
    if kind == "embedding_plus_density":
        return np.concatenate([f, moment], 1)
    return moment


def predict(data, kind, head):
    return score(head, transform(data, kind)) if head is not None else data[1][:, 0]


def run():
    net = load_net("medium", SOURCE / "medium_76800.pt", "cuda")
    (dx, _, dy, donors), _, _ = donor_sites()
    sx, _, _, sy, regions = angle_inputs("new_regions")
    donor = features(net, dx, "fixed3", "cuda", 96), stats(dx[:, THIN])
    local = encode(sx, net), stats(sx)
    hold, pairs, blocks, labels, _ = angle_inputs("holdout")
    reg, ids, _, _ = reference()
    key = json.loads((DATA / "published_sites.json").read_text())
    rp, rb, _ = match_pairs(key, ids.tolist(), np.ones(len(ids), bool))
    (old, _, tiles), _ = paris4()
    gaps = np.load(ANGLE_CT / "holdout_gap.npz")["images"][:, 0]
    near = np.array(
        [
            r["occupancy"] > 0
            for r in json.loads((ANGLES / "holdout_gap_sites.json").read_text())
        ]
    )

    def input_set(x):
        return encode(x, net), stats(x)

    assays = {
        "registered39": ([input_set(s) for s in reg], rp, rb),
        "historical861": (
            [(features(net, old, "fixed3", "cuda", 96), stats(old[:, THIN]))],
            np.arange(len(old)).reshape(-1, 2),
            tiles,
        ),
        "holdout44": ([input_set(hold)], pairs, blocks),
    }
    gap_data = input_set(gaps)
    output = {}
    for kind in ("embedding", "density", "embedding_plus_density", "raw_mean"):
        output[kind] = {}
        for source, (inputs, y, group) in {
            "donor": (donor, dy, donors),
            "local": (local, sy, regions),
        }.items():
            if kind == "raw_mean" and source == "local":
                continue
            head = (
                probe(transform(inputs, kind), y, group) if kind != "raw_mean" else None
            )
            runs = {}
            for name, (samples, ij, b) in assays.items():
                pred = np.stack([predict(s, kind, head) for s in samples])
                runs[name] = ranks(pred, ij, b, name == "historical861")
                if name == "holdout44":
                    pos, gap = pred[0, labels == 1], predict(gap_data, kind, head)[near]
                    runs["ink_v_near_empty_auc"] = roc_auc_score(
                        np.r_[np.ones(len(pos)), np.zeros(len(gap))], np.r_[pos, gap]
                    )
            output[kind][source if head is not None else "unfitted"] = runs
    write_json(OUT / "density_side_channel.json", output)


if __name__ == "__main__":
    run()
