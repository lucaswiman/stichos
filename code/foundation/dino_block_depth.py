"""Apply the central eight PS8 blocks repeatedly and fit donor-only ink readers."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paris_transfer import ROOT, fit_readout, open_encoder, sample_batch, sha256
from train_cubes import atomic, write_json


def repeat_middle(model, repeats):
    def extra_pass(module, args, kwargs):
        state = args[0]
        for _ in range(repeats):
            for block in model.blocks[8:16]:
                state = block(state, *args[1:], **kwargs)
        return (state, *args[1:]), kwargs
    return model.blocks[16].register_forward_pre_hook(extra_pass, with_kwargs=True)


@torch.inference_mode()
def run(args):
    if args.dependencies:
        sys.path.insert(0, str(args.dependencies))
    torch.set_num_threads(2)
    device = torch.device("cuda")
    data, out = args.data, args.output
    out.mkdir(parents=True, exist_ok=True)
    base_path = ROOT / "outputs/foundation/paris_transfer/ps8_native.npz"
    base_rec = json.loads(base_path.with_suffix(".json").read_text())
    if sha256(base_path) != base_rec["score_file_sha256"] or sha256(args.weights) != base_rec["identity"]["weights_sha256"]:
        raise ValueError("Original logistic weights or PS8 release changed")
    for name, checksum in base_rec["identity"]["data_sha256"].items():
        if sha256(data / name) != checksum:
            raise ValueError(f"Data changed for {name}")
    baseline = np.load(base_path)
    rows = json.loads((data / "plan.json").read_text())["rows"]
    ct = np.load(data / "ct.npy", mmap_mode="r")
    points = np.load(data / "regions.npz")["points"]
    truth = np.load(data / "donor_truth.npz")
    donor_ids, known, ink = (truth[k] for k in ("index","known","ink"))
    if list(donor_ids) != [i for i, row in enumerate(rows) if row["role"] == "donor"]:
        raise ValueError("Donor labels do not match CT registry")
    objects = np.array([rows[i]["object"] for i in donor_ids])
    if set(objects) != {"PHerc0841","PHerc0814","PHerc1667"}:
        raise ValueError("Unexpected donor cohort")
    others = np.setdiff1d(np.arange(len(rows)), donor_ids)
    model, release = open_encoder("ps8", args.weights, args.source, device)
    if len(model.blocks) != 24:
        raise ValueError("Expected a 24-block PS8 checkpoint")

    def features(ids):
        return sample_batch(model, ct[ids], points[ids], False, device)

    # Same shape, archived batch size and local release backend as the original experiment.
    check_ids = donor_ids[:1]
    native = features(check_ids)
    with repeat_middle(model, 0):
        np.testing.assert_array_equal(features(check_ids), native)
    replay = native @ baseline["weights"] + baseline["intercept"]
    error = float(np.max(np.abs(replay - baseline["scores"][check_ids])))
    if error > .01:
        raise ValueError(f"Failed to reproduce native reader: {error}")
    for repeats in (1, 2):
        depth = 24 + 8 * repeats
        path = out / f"dino_{depth}.npz"
        record = path.with_suffix(".json")
        identity = dict(depth=depth, middle_zero_based=list(range(8,16)), repeats=repeats,
                        reference_sha256=sha256(base_path), program_sha256=sha256(__file__))
        if record.exists() and path.exists():
            prior = json.loads(record.read_text())
            if prior["identity"] != identity or prior["scores_sha256"] != sha256(path):
                raise ValueError(f"Existing run changed in {path}")
            continue
        frozen = np.empty_like(baseline["scores"])
        refit = np.empty_like(frozen)
        with repeat_middle(model, repeats):
            fitted = np.concatenate([features([i]) for i in donor_ids])
            coef, bias, support = fit_readout(fitted, known, ink, objects)
            frozen[donor_ids] = fitted @ baseline["weights"] + baseline["intercept"]
            refit[donor_ids] = fitted @ coef + bias
            del fitted
            for j, i in enumerate(others):
                array = features([i])[0]
                frozen[i] = array @ baseline["weights"] + baseline["intercept"]
                refit[i] = array @ coef + bias
                if j % 64 == 0:
                    print("depth", depth, "target and control cubes", j, "/", len(others), flush=True)
        if not (np.isfinite(refit).all() and np.isfinite(frozen).all()):
            raise ValueError("Nonfinite recurrent readout")
        atomic(path, lambda f: np.savez_compressed(f, fixed=frozen, refit=refit, weights=coef, intercept=bias))
        write_json(record, dict(identity=identity, scores_sha256=sha256(path), donor_support=support,
                                parameter_count=release["parameters"], accelerator=torch.cuda.get_device_name(),
                                baseline_max_abs_error=error, no_op_token_sampling_bit_exact=True))
        print("finished", depth, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/paris_transfer")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/foundation/block_depth")
    p.add_argument("--weights", type=Path, default=ROOT / "models/dinovol_foundation/teacher.pt")
    p.add_argument("--source", type=Path, default=ROOT / "models/dinovol_patch/official_ps6")
    p.add_argument("--dependencies", type=Path)
    run(p.parse_args())
