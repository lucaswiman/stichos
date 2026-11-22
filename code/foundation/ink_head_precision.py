"""Check the small reader's mean-replacement effects at full precision."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ink_head_intervene import FOLDER, cache_inputs, donor_means, load_reader, objects, predict
from seen_scroll import as_stacks
from train_cubes import OUT, write_json
from transformer_transfer import CORE, normalize_ct


def full_precision(model, readout, ct):
    return readout(model(normalize_ct(ct)))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    train = as_stacks(OUT / "train_ct.npy")
    ct = as_stacks(OUT / "eval_ct.npy").cuda()
    rows = json.loads((OUT / "manifest.json").read_text())["eval"]
    marked = objects(rows, np.load(OUT / "eval_label.npy", mmap_mode="r")[:, CORE, CORE])
    result = {}
    for seed in range(3):
        plan = json.loads((FOLDER / f"intervention_ids_both_{seed}.json").read_text())
        model, readout = load_reader("both", seed)
        mean = donor_means(model, readout, train[plan["donor_mean_ids"]].cuda(), full_precision)
        residual, base = cache_inputs(model, readout, ct, full_precision)
        def measure(values):
            return {obj: float(average_precision_score(ev.truth, values.ravel()[ev.flat]))
                    for obj, ev in marked.items()}
        observed = {"baseline": measure(base)}
        for name, choice in plan["selections"].items():
            conditions = [("three", choice["heads"]), *[(f"control{i}", v) for i, v in enumerate(choice["controls"])]]
            for label, group in conditions:
                scores = predict(model, readout, residual, mean, group, "mean", use_bfloat=False)
                observed[f"{name}_mean_{label}"] = measure(scores)
        result[str(seed)] = observed
        del residual, model, readout, mean
        print("full precision", seed, flush=True)
    write_json(FOLDER / "intervention_fp32.json", result)


if __name__ == "__main__":
    main()
