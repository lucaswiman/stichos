"""Matched learning-rate runs from the original extended-training starting checkpoints."""
import argparse
import math

import numpy as np
import torch

from longer_texture import EVERY, MAX_STEPS, MIN_STEPS, PATIENCE, PREVIOUS, digest
from simple_scale import CrackleTask, make_model
from train_cubes import atomic, write_json

RUN = PREVIOUS.parent / "crackle_learning_rate"
RATES = ("1e-4", "3e-5", "1e-5")
DIAGNOSTIC_INTERVAL = 100


@torch.inference_mode()
def probe_loss(task, model, batches):
    return torch.stack([task.loss(model, x, y, mask) for x, y, mask in batches]).mean().item()


def train(seed, rates):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    task = CrackleTask(seed)
    probe_rng = np.random.default_rng(225389)
    probe = []
    for _ in range(6):
        x, y = task.batch(probe_rng)
        probe.append((x, y, torch.ones_like(y)))
    parent = PREVIOUS / f"crackle_longer_{seed}.pt"
    RUN.mkdir(exist_ok=True, parents=True)
    for rate in rates:
        torch.manual_seed(942766 + seed)
        rng = np.random.default_rng(539937 + seed)
        model = make_model("crackle", seed, "longer")
        model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True))
        peak = float(rate)
        optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=.01)
        prefix = f"seed{seed}_{rate}"
        history = []
        record = dict(seed=seed, peak=peak, parent=parent.name, parent_sha256=digest(parent), history=history)
        best = -math.inf
        stop = None
        recent = []
        lr = peak
        for step in range(MAX_STEPS + 1):
            if step:
                lr = peak * (.1 + .9 * (1 + math.cos(math.pi * step / MAX_STEPS)) / 2)
                optimizer.param_groups[0]["lr"] = lr
                model.train()
                x, y = task.batch(rng)
                loss = task.loss(model, x, y, torch.ones_like(y))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
                optimizer.step()
                recent.append(loss.detach())
            if step % DIAGNOSTIC_INTERVAL:
                continue
            model.eval()
            val_loss, ap = task.validate(model)
            if not math.isfinite(val_loss) or not math.isfinite(ap):
                raise ValueError(f"Invalid validation result at {step}")
            fixed = probe_loss(task, model, probe)
            losses = torch.stack(recent).cpu().numpy() if recent else None
            recent.clear()
            history.append(dict(step=step, lr=lr, validation_loss=val_loss, validation_ap=ap,
                                fixed_train_loss=fixed,
                                batch_mean=float(losses.mean()) if losses is not None else None,
                                batch_sd=float(losses.std()) if losses is not None else None))
            # Preserve deployment checkpoint selection while running all diagnostic curves to the same horizon.
            if step % EVERY == 0 and stop is None:
                if ap > best:
                    best = ap
                    record["selected"] = step
                    atomic(RUN / (prefix+".pt"), lambda f: torch.save(model.state_dict(), f))
                if (step>=MIN_STEPS and step-record["selected"]>=PATIENCE) or step==MAX_STEPS:
                    stop = step
                    record["rule_stop"] = step
                    record["checkpoint_sha256"] = digest(RUN / (prefix+".pt"))
            write_json(RUN / (prefix+".json"), record)
            if step % 2000 == 0:
                print(seed, rate, step, f"validation loss {val_loss:.4f}, AP {ap:.4f}", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=(0,1))
    parser.add_argument("--rates", nargs="+", choices=RATES, default=RATES)
    args=parser.parse_args()
    train(args.seed, args.rates)

