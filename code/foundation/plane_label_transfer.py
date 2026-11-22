"""Cross the ink-label source with the evaluation domain on a fixed physical CT grid."""

import json

import numpy as np
import torch
from plane_depth_probe import OBJECTS, donor_sites, features, paris4, specimen
from plane_depth_report import grouped_draws, tile_layout
from plane_depth_train import OUT as DEPTH
from plane_depth_train import make_model
from plane_joint_probe import wins
from plane_probe import CACHE, probe, score
from plane_score import draws
from plane_ssl import init
from sklearn.metrics import average_precision_score

OUT = DEPTH.parent / "plane_label_transfer"
SEEDS = (31, 79)
METHODS = ("rolled", "optical", "rolled_random", "optical_random")


def run():
    OUT.mkdir(exist_ok=True)
    (_, rolled, yr, owner), histogram, _ = donor_sites()
    held = {obj: specimen(obj, histogram)[0][1:] for obj in OBJECTS}
    (_, paris, paris_tiles), _ = paris4()
    optical = np.load(CACHE / "optical.npy", mmap_mode="r")
    with np.load(CACHE / "optical_sites.npz") as d:
        yo, frag, blocks = d["label"], d["obj"], d["block"]
    # Fragments 1 and 2 are two pieces of PHerc.Paris.2. Weight physical sources equally.
    optical_owner = np.where(frag == 6, "PHerc0051", "PHercParis2")
    train = np.isin(frag, [1, 2, 6])
    test = np.isin(frag, [4, 5])
    labels = {f"frag{i}": yo[frag == i] for i in (4, 5)}
    optical_scores, pair_scores, ap = {}, {}, {}
    for seed in SEEDS:
        for pretrained in (True, False):
            init(seed)
            net = make_model("fixed3")
            if pretrained:
                net.load_state_dict(
                    torch.load(
                        DEPTH / f"seed_{seed}/fixed3_19200.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
            net.cuda().eval()

            def encode(data, model=net):
                # The two historical thin caches already contain per-site normalized CT.
                return features(model, data, "legacy_joint", "cuda", 256)

            fr, fo, ot = encode(rolled), encode(optical[train]), encode(optical[test])
            fields = {k: encode(v[0]) for k, v in held.items()}
            pf = encode(paris)
            for domain in ("rolled", "optical"):
                tag = domain if pretrained else domain + "_random"
                if domain == "rolled":
                    readout = probe(fr, yr, owner)
                    drop = owner != "PHerc1667"
                    frag5_readout = probe(fr[drop], yr[drop], owner[drop])
                else:
                    readout = probe(fo, yo[train], optical_owner[train])
                    frag5_readout = readout
                for i in (4, 5):
                    optical_scores[seed, tag, i] = score(
                        frag5_readout if i == 5 else readout, ot[frag[test] == i]
                    )
                for obj, (_, y, matched) in held.items():
                    pred = score(readout, fields[obj])
                    ap[seed, tag, obj] = float(average_precision_score(y, pred))
                    for kind, (ij, tiles) in matched.items():
                        delta = pred[ij[:, 0]] - pred[ij[:, 1]]
                        pair_scores[seed, tag, obj, kind] = wins(delta, tiles)
                p = score(readout, pf).reshape(-1, 2)
                pair_scores[seed, tag, "Paris4", "hard"] = wins(
                    p[:, 0] - p[:, 1], paris_tiles
                )
    rng = np.random.default_rng(294513)
    result = {
        "optical": {},
        "rolled": {},
        "counts": {
            "rolled_donor_sites": len(yr),
            "rolled_donors": np.unique(owner).tolist(),
            "optical_donor_sites": int(train.sum()),
            "optical_donors": np.unique(optical_owner[train]).tolist(),
        },
    }
    for i in (4, 5):
        y = labels[f"frag{i}"]
        _, inverse = np.unique(blocks[frag == i], return_inverse=True)
        n = inverse.max() + 1
        resamples = rng.multinomial(n, np.full(n, 1 / n), size=1000)
        scores, boot = {}, {}
        for tag in METHODS:
            p = [optical_scores[s, tag, i] for s in SEEDS]
            scores[tag] = float(np.mean([average_precision_score(y, v) for v in p]))
            boot[tag] = np.mean([draws(y, v, inverse, resamples) for v in p], axis=0)
        result["optical"][str(i)] = {
            "sites": len(y),
            "prevalence": float(y.mean()),
            "ap": scores,
            "comparisons": compare(boot),
        }
    for kind, objects in (
        ("material", OBJECTS),
        ("histogram", OBJECTS),
        ("hard", ("Paris4",)),
    ):
        means, boots, by_object = [], [], {}
        for obj in objects:
            keys = sorted(pair_scores[31, "rolled", obj, kind])
            v = np.stack(
                [
                    np.mean(
                        [
                            [pair_scores[s, tag, obj, kind][k] for k in keys]
                            for s in SEEDS
                        ],
                        axis=0,
                    )
                    for tag in METHODS
                ],
                axis=1,
            )
            m, b = grouped_draws(tile_layout(keys), v, rng)
            by_object[obj] = dict(zip(METHODS, m.tolist(), strict=True))
            means.append(m)
            boots.append(b)
        result["rolled"][kind] = {
            "scores": dict(zip(METHODS, np.mean(means, axis=0).tolist(), strict=True)),
            "by_object": by_object,
            "comparisons": compare(
                dict(zip(METHODS, np.mean(boots, axis=0).T, strict=True))
            ),
        }
    result["rolled"]["site_ap"] = {
        o: {t: float(np.mean([ap[s, t, o] for s in SEEDS])) for t in METHODS}
        for o in OBJECTS
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


def compare(draws_by_method):
    pairs = (
        ("optical", "rolled"),
        ("rolled", "rolled_random"),
        ("optical", "optical_random"),
    )
    return {
        f"{a}_minus_{b}": np.quantile(
            draws_by_method[a] - draws_by_method[b], [0.025, 0.975]
        ).tolist()
        for a, b in pairs
    }


if __name__ == "__main__":
    run()
