"""Refit permuted and histogram-only representations on the optical donors and score untouched fragments."""

import numpy as np
from plane_probe import CACHE, OUT, arrays, load_net, probe, score, write
from plane_score import stats
from plane_texture_control import features


def main():
    x = np.load(CACHE / "optical.npy", mmap_mode="r")
    idx, y, w, _ = arrays("optical")
    it, yt, wt, bt = arrays("optical", True)
    train = w != 3
    scores = {}
    net = load_net("relief_all_31_9600")
    for kind in ("intact", "shuffle4", "shuffle24", "histogram"):
        f = features(net, x[idx[train]], kind, 9371)
        pred = score(probe(f, y[train], w[train]), features(net, x[it], kind, 618))
        scores["random" if kind == "intact" else kind] = {"0": pred}
    result = {}
    for obj in (4, 5):
        keep = wt == obj
        r = stats(
            yt[keep],
            {k: {"0": a["0"][keep]} for k, a in scores.items()},
            wt[keep],
            bt[keep],
        )
        r["models"]["intact"] = r["models"].pop("random")
        for k in scores:
            if k != "random":
                r["models"][k]["vs_intact"] = r["models"][k].pop("vs_random")
        result[str(obj)] = r
    write(OUT / "optical_texture_controls.json", result)


if __name__ == "__main__":
    main()
