"""Paired evaluation of checkpoint improvements on freshly drawn held-out CT views."""

import argparse
import json

import numpy as np
import torch
from plane_convergence import OUT, PATIENCE, SIZES, SOURCE, START, WARM, WINDOW
from plane_depth_corpus import Bank
from plane_scale_train import BANK, BATCH, batch, model_for, write_json
from plane_scale_train import OUT as SCALE
from plane_ssl import equalized, init, relief_target, topology_target
from torch.nn import functional as F


def per_view(predictions, targets):
    return torch.stack(
        [
            F.smooth_l1_loss(v, target, beta=0.15, reduction="none").mean((1, 2, 3))
            for v, target in zip(predictions, targets, strict=True)
        ],
        1,
    )


def relative_change(a, b):
    rng = np.random.default_rng(11408)
    ix = rng.integers(len(a), size=(20000, len(a)))
    change = 100 * (1 - b.mean(0) / a.mean(0))
    ci = np.quantile(100 * (1 - b[ix].mean(1) / a[ix].mean(1)), [0.025, 0.975], axis=0)
    return {"reduction_pct": change.tolist(), "interval_by_target": ci.T.tolist()}


@torch.inference_mode()
def run(patient=False):
    folder = OUT / "patient" if patient else OUT
    stops = json.loads((folder / "continuation.json").read_text())["stops"]
    bank = Bank(BANK)
    bank.fixed = torch.tensor([-19.2, 0.0, 19.2], device=bank.device)
    paths = {}
    for size in SIZES:
        stop = stops[size]
        paths[size] = {
            "38400": SCALE / f"{size}_38400.pt",
            "76800": SOURCE / f"{size}_{START}.pt",
            "constant_83200": OUT / f"{size}_constant_{START + WARM}.pt",
            "lower_83200": OUT / f"{size}_decay_{START + WARM}.pt",
            "before_stop": folder / f"{size}_decay_{stop - WINDOW * PATIENCE}.pt",
            "stopped": folder / f"{size}_decay_{stop}.pt",
        }
        if patient:
            first = json.loads((OUT / "continuation.json").read_text())["stops"][size]
            paths[size]["first_plateau"] = OUT / f"{size}_decay_{first}.pt"
    init(250197)
    rng = np.random.default_rng(250197)
    owners, batches = [], []
    # Snapshot before each call to recover the exact scroll draws without advancing its RNG.
    replay = np.random.default_rng()
    for _ in range(224):
        replay.bit_generator.state = rng.bit_generator.state
        owners.extend(replay.integers(len(bank.names), size=BATCH))
        batches.append(batch(bank, True, rng, BATCH))
    owners = np.asarray(owners)

    def by_scroll(values):
        rows = torch.cat(values).cpu().numpy()
        return np.stack([rows[owners == i].mean(0) for i in range(len(bank.names))])

    baseline = {"zero": [], "filters_on_noisy_input": []}
    for x, y in batches:
        baseline["zero"].append(per_view([torch.zeros_like(t) for t in y], y))
        derived = [
            F.avg_pool2d(v, 2)
            for v in (topology_target(equalized(x)), relief_target(x))
        ]
        baseline["filters_on_noisy_input"].append(per_view(derived, y))
    result = {
        "seed": 250197,
        "n": len(owners),
        "scrolls": bank.names,
        "counts": np.bincount(owners).tolist(),
        "baselines": {k: by_scroll(v).mean(0).tolist() for k, v in baseline.items()},
    }
    for size, table in paths.items():
        net = (
            model_for(size).cuda().train()
        )  # Match training-time validation, with zero dropout.
        values = {}
        for name, path in table.items():
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            losses = []
            for x, y in batches:
                f = net.features(x)
                losses.append(per_view((net.head(f), net.relief_head(f)), y))
            values[name] = by_scroll(losses)
        result[size] = {
            "stop": stops[size],
            "by_scroll": {k: v.tolist() for k, v in values.items()},
            "means": {k: v.mean(0).tolist() for k, v in values.items()},
            "comparisons": {
                a + "_to_" + b: relative_change(values[a], values[b])
                for a, b in (
                    ("38400", "76800"),
                    ("76800", "constant_83200"),
                    ("constant_83200", "lower_83200"),
                    ("76800", "stopped"),
                    ("before_stop", "stopped"),
                )
            },
        }
        if patient:
            result[size]["comparisons"]["first_plateau_to_stopped"] = relative_change(
                values["first_plateau"], values["stopped"]
            )
        print(size, result[size]["comparisons"], flush=True)
    write_json(folder / "fresh_validation.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", action="store_true")
    run(parser.parse_args().patient)
