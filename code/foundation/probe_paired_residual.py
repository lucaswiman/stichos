"""Supplement: decode normalized cross-scan residuals from frozen paired students."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_paired as paired


ARMS = ("scratch", "cross", "synthetic", "wrong", "cross_private")
SLAB = np.s_[:, :, 2:-2, 2:-2, 2:-2]


def flatten(x):
    return x[SLAB].movedim(1, -1).contiguous().flatten(0, -2).float()


@torch.inference_mode()
def probe(folder, seeds):
    torch.set_num_threads(2)
    _, train, held, inputs, _, residual = paired.load()
    y_train, y_held = (flatten(residual[ix]) for ix in (train, held))
    y_mean = y_train.mean(0)
    results = {}
    for arm in ARMS:
        rows = []
        for seed in seeds:
            net = paired.common.new_encoder(seed).eval()
            if arm != "scratch":
                ckpt = torch.load(folder / f"{arm}_{seed}_ssl.pt", weights_only=True)
                net.load_state_dict(ckpt["enc"])
            features = []
            for batch in inputs["native"].split(8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    features.append(net(batch[:, None].float()).float())
            all_features = torch.cat(features)
            x, test = (flatten(all_features[ix]) for ix in (train, held))
            means, scales = x.mean(0), x.std(0).clamp_min(1e-4)
            x, test = (x-means)/scales, (test-means)/scales
            n = len(x)
            gram = x.T @ x / n + 0.05*torch.eye(x.shape[-1],device=x.device)
            w = torch.linalg.solve(gram, x.T @ (y_train-y_mean) / n)
            resid = test @ w + y_mean - y_held
            rows.append(float(1 - resid.square().sum() / (y_held-y_mean).square().sum()))
        results[arm] = dict(seed_r2=rows, mean_r2=float(np.mean(rows)))
    paired.common.write_json(paired.OUT/"paired_residual.json",dict(
        results=results, seeds=seeds, train_cubes=len(train), validation_cubes=len(held),
        method="Train-only frozen feature ridge with 0.05 coefficient, predicting the 64 within-token normalized scan-difference samples.",
    ))
    print({k: round(r["mean_r2"], 4) for k, r in results.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="paired_1000_400")
    p.add_argument("--seeds", nargs="+", default=(0,1,2), type=int)
    args = p.parse_args()
    probe(paired.OUT / args.run, args.seeds)
