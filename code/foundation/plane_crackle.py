"""Transfer a donor-only optical readout to marked ink versus nearby grooved bare papyrus in Paris 4."""

import argparse
import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from extended_texture_sites import BASE, CT, fetch
from extended_texture_sites import RUN as PRIOR
from plane_probe import CACHE, OUT, infer, load_net, score, write
from plane_ssl import normalized


def make(row, pool):
    cache = CACHE / "paris_crackle"
    cache.mkdir(exist_ok=True)
    dest = cache / (row["tile"] + ".npz")
    if dest.exists():
        return dest
    area = 128**2
    origins = np.array(row["origin_yx"]) // 128

    def chunk(rc):
        cy, cx = origins + rc
        b = fetch(
            f"{BASE}/{row['segment']}/{CT}/0/{cy}/{cx}",
            (36 * area, 69 * area - 1),
            missing_ok=True,
        )
        if b is None:
            return np.zeros((5, 128, 128), np.uint8)
        return np.frombuffer(b, np.uint8).reshape(33, 128, 128)[[0, 8, 16, 24, 32]]

    tiles = list(pool.map(chunk, list(np.ndindex(4, 4))))
    slab = np.concatenate(
        [np.concatenate(tiles[k : k + 4], axis=2) for k in range(0, 16, 4)], axis=1
    )
    pairs = np.array(row["pairs"])[:, [0, 2]].reshape(-1, 2)
    patches, known = [], []
    v, u = np.mgrid[-12:12, -12:12].astype("float32")
    for dy in (0, -64, 64):
        for y, x in pairs:
            both = []
            for spacing, z in [(8, [1, 2, 3]), (16, [0, 2, 4])]:
                both.append(
                    np.stack(
                        [
                            cv2.remap(
                                slab[j],
                                (x + dy + u * spacing / 9.6).astype("float32"),
                                (y + v * spacing / 9.6).astype("float32"),
                                cv2.INTER_LINEAR,
                            )
                            for j in z
                        ]
                    )
                )
            known.append(all((c > 0).mean() > 0.95 for c in both))
            patches.append(
                torch.cat(
                    [
                        normalized(torch.from_numpy(c[None].astype("float32")))
                        for c in both
                    ],
                    1,
                )[0]
                .half()
                .numpy()
            )
    np.savez_compressed(dest, x=np.stack(patches), known=known)
    return dest


def main(tags, head, destination=None):
    plan = json.loads((PRIOR / "sites.json").read_text())["tiles"]
    excluded = {
        m["tile"] for m in json.loads((PRIOR / "overlap.json").read_text())["matches"]
    }
    kept = [
        r
        for r in plan
        if r["segment"][-4:] in ("1619", "3852", "5351") and r["tile"] not in excluded
    ]
    assert len(kept) and sum(len(r["pairs"]) for r in kept) == 861
    with ThreadPoolExecutor(16) as pool:
        files = [make(r, pool) for r in kept]
    patches, masks = [], []
    for p in files:
        with np.load(p) as d:
            patches.append(d["x"])
            masks.append(d["known"].reshape(3, -1, 2).all(2))
    allx = np.concatenate(patches)
    result = {}
    for tag in tags:
        if head == "rank":
            base, _aug, _freeze = tag.rsplit("_", 2)
            net = load_net(base)
            state = torch.load(OUT / "rank" / tag / "model.pt", weights_only=True)
            net.load_state_dict(state["net"])
            x = allx if base.startswith("dual+") else allx[:, :3]
            linear = torch.nn.Linear(144 * x.shape[1] // 3, 1).cuda()
            linear.load_state_dict(state["head"])
            pred = infer(net, x, np.arange(len(x)), linear)
        else:
            path = OUT / "probes" / tag
            net = load_net(tag)
            with open(path / (head + ".pkl"), "rb") as f:
                model = pickle.load(f)
            x = allx if tag.startswith("dual+") else allx[:, :3]
            if tag.startswith("flat+"):
                x = np.repeat(x[:, 1:2], 3, axis=1)
            pred = score(model, infer(net, x, np.arange(len(x))))
        rows = []
        for item, w, q in zip(
            kept, masks, np.split(pred, np.cumsum([len(x) for x in patches])[:-1])
        ):
            q = q.reshape(3, -1, 2)
            win = (q[:, :, 0] > q[:, :, 1]) + 0.5 * (q[:, :, 0] == q[:, :, 1])
            valid = w.all(0)
            rows.append(
                {
                    "tile": item["tile"],
                    "segment": item["segment"],
                    "pairs": int(w[0].sum()),
                    "win": float(win[0, w[0]].mean()) if w[0].any() else None,
                    "common": int(valid.sum()),
                    "shift_delta": float((win[0] - (win[1] + win[2]) / 2)[valid].mean())
                    if valid.any()
                    else None,
                }
            )
        result[tag] = rows
    write(
        OUT
        / (
            destination
            or (
                "crackle_transfer.json"
                if head == "optical"
                else head + "_crackle_transfer.json"
            )
        ),
        result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument(
        "--head", choices=("optical", "rolled_surface", "rank"), default="optical"
    )
    p.add_argument("--output-name")
    args = p.parse_args()
    main(args.tags, args.head, args.output_name)
