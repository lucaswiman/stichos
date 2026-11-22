"""Continue the original-size detectors from their previous longer-run checkpoints."""
import argparse
import hashlib
import json
import math

import numpy as np
import torch

from simple_scale import CrackleTask, WritingFaceTask, RUN as PREVIOUS, make_model
from train_cubes import atomic, write_json

RUN = PREVIOUS.parent / "extended_texture"
EVERY = 400
MIN_STEPS = 4000
MAX_STEPS = 12000
PATIENCE = 3200


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(task, seed):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(942766 + seed)
    rng = np.random.default_rng(539937 + seed)
    data = CrackleTask(seed) if task == "crackle" else WritingFaceTask()
    model = make_model(task, seed, "longer")
    base = PREVIOUS / f"{task}_longer_{seed}.pt"
    model.load_state_dict(torch.load(base, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    name = f"{task}_{seed}"
    RUN.mkdir(exist_ok=True, parents=True)
    record = dict(task=task, seed=seed, parent=base.name, parent_sha256=digest(base), history=[])
    best = -math.inf
    total = torch.zeros((), device="cuda")
    for step in range(MAX_STEPS + 1):
        if step:
            lr = 1e-4 * (.1 + .9 * (1 + math.cos(math.pi*step/MAX_STEPS)) / 2)
            optimizer.param_groups[0]["lr"] = lr
            model.train()
            x, y = data.batch(rng)
            loss = data.loss(model, x, y, torch.ones_like(y, dtype=torch.bool))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            total += loss.detach()
        if step % EVERY:
            continue
        model.eval()
        loss, ap = data.validate(model)
        if not (math.isfinite(loss) and math.isfinite(ap)):
            raise ValueError(f"Invalid validation result at {step}")
        row = dict(step=step, validation_loss=loss, validation_ap=ap,
                   training_loss=total.item()/EVERY if step else None)
        total.zero_()
        record["history"].append(row)
        if ap > best:
            best = ap
            record["selected"] = step
            atomic(RUN / (name+".pt"), lambda f: torch.save(model.state_dict(), f))
        done = (step >= MIN_STEPS and step-record["selected"] >= PATIENCE) or step == MAX_STEPS
        if done:
            record["stop"] = "budget" if step == MAX_STEPS else "validation patience"
            record["checkpoint_sha256"] = digest(RUN / (name+".pt"))
        write_json(RUN / (name+".json"), record)
        print(name, row, flush=True)
        if done:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["crackle","face"])
    p.add_argument("seed", type=int)
    args = p.parse_args()
    train(args.task, args.seed)

