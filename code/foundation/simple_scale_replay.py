"""Replay the historical schedules on their original GPUs and compare their saved weights."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from raw_sheet_model import OUT
from raw_sheet_recto import train
from simple_scale import RUN, WritingFaceTask, CrackleTask
from train_cubes import write_json


def replay(seed):
    torch.set_num_threads(2)
    val = WritingFaceTask()
    RUN.mkdir(exist_ok=True, parents=True)
    for adapt in (False, True):
        steps = 600 if adapt else 1200
        name = ("adapt_recto_" if adapt else "recto_") + str(seed)
        points = set(range(0, steps+1, 100)) | {steps-50}
        history = []
        running = []
        def observe(step, model, loss):
            if loss is not None:
                running.append(loss)
            if step in points:
                model.eval()
                score, ap = val.validate(model)
                history.append(dict(step=step, training_mean=torch.stack(running).mean().item() if running else None,
                                    validation_loss=score, validation_ap=ap))
                running.clear()
                model.train()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.pt"
            train(seed, steps, adapt, on_step=observe, output=path)
            replayed = torch.load(path, weights_only=True, map_location="cpu")
        stored = torch.load(OUT / (name+".pt"), weights_only=True, map_location="cpu")
        weight_delta = max((stored[k]-v).abs().max().item() for k,v in replayed.items())
        write_json(RUN / ("replay_"+name+".json"), dict(seed=seed, max_weight_difference=weight_delta, history=history))
        print("replay", name, weight_delta, history[-3:], flush=True)


def replay_crackle(seed):
    from original_crackle_data import OUT as original
    from original_crackle_model import train as train_texture
    val = CrackleTask(seed)
    del val.training
    history, running = [], []
    def observe(step, model, loss):
        running.append(loss)
        if step % 100 == 0 or step == 1750:
            model.eval()
            loss, ap = val.validate(model)
            history.append(dict(step=step, training_mean=torch.stack(running).mean().item(),
                                validation_loss=loss, validation_ap=ap))
            running.clear()
            model.train()
    with TemporaryDirectory() as tmp:
        train_texture(seed, on_step=observe, output_dir=Path(tmp))
        replayed = torch.load(Path(tmp) / f"texture_{seed}.pt", weights_only=True, map_location="cpu")
    stored = torch.load(original / f"texture_{seed}.pt", weights_only=True, map_location="cpu")
    delta = max((stored[k]-v).abs().max().item() for k,v in replayed.items())
    write_json(RUN / f"replay_crackle_{seed}.json",
               dict(seed=seed, max_weight_difference=delta, history=history))
    print("replay crackle", seed, delta, history[-3:], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--crackle", action="store_true")
    args = parser.parse_args()
    (replay_crackle if args.crackle else replay)(args.seed)

