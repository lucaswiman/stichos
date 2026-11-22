"""Measure the spacing effect separately at fine and coarse native scan pitches."""

import argparse
import json

import numpy as np
import torch
from plane_depth_corpus import Bank
from plane_depth_train import ARMS, OUT, ROOT, losses, make_model, training_batch
from plane_ssl import init


@torch.inference_mode()
def evaluate(seed, step):
    init(20413)
    folder = OUT / f"seed_{seed}"
    models = {}
    for arm in ARMS:
        net = make_model(arm).cuda().eval()
        net.load_state_dict(torch.load(folder / f"{arm}_{step}.pt", weights_only=True))
        models[arm] = net
    bank = Bank(ROOT / "data/plane_depth_corpus")
    validation_sites = bank.ids[1]
    rng = np.random.default_rng(20413)
    torch.manual_seed(20413)
    records = []
    for name, ids in zip(bank.names, validation_sites, strict=True):
        # Keep all validation chunks from one scroll and draw 96 random views of it.
        bank.ids[1] = [ids]
        pitch = float(bank.pitches[int(ids[0])])
        values = {a: [] for a in ARMS}
        for _ in range(4):
            inputs, target = training_batch(bank, True, rng)
            for arm, model in models.items():
                values[arm].append(losses(model, inputs[arm], target))
        records.append(
            {
                "scroll": name,
                "pitch_um": pitch,
                "losses": {
                    a: torch.stack(v).mean(0).tolist() for a, v in values.items()
                },
            }
        )
    dest = folder / f"pitch_validation_{step}.json"
    dest.write_text(
        json.dumps(
            {
                "seed": seed,
                "updates": step,
                "views_per_scroll": 96,
                "order": ["curvature", "relief"],
                "scrolls": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--step", type=int, default=19200)
    args = p.parse_args()
    evaluate(args.seed, args.step)
