"""Compare six blocks, two passes through six blocks, and twelve independent blocks."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seen_scroll import as_stacks, digest, locked_json
from seen_scroll_ink import fit_ink
from train_cubes import OUT, sample_ids
from train_transformer import BATCH, STEPS, pretrain
from transformer_model import AttentionBlock, DEPTH, DIM, HEADS, VolumeTransformer

FOLDER = OUT / "block_depth"
ARMS = ("six", "loop", "twelve", "six_long", "twelve_fresh")


class RepeatStack(nn.Sequential):
    def forward(self, x):
        return super().forward(super().forward(x))


def encoder_for(arm, seed):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    encoder = VolumeTransformer()
    if arm == "loop":
        encoder.blocks = RepeatStack(*encoder.blocks)
    elif arm == "twelve":
        encoder.blocks = nn.Sequential(*encoder.blocks, *deepcopy(encoder.blocks))
    elif arm == "twelve_fresh":
        # Isolate the additional CPU draws so that all arms draw the same decoder.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(10101 + seed)
            upper = [AttentionBlock(DIM, HEADS) for _ in range(DEPTH)]
        encoder.blocks = nn.Sequential(*encoder.blocks, *upper)
    return encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    slots = OUT / "seen_scroll_data"
    corpus = as_stacks(OUT / "ssl_ct.npy")
    manifest = json.loads((OUT / "manifest.json").read_text())
    owners = np.array([r["object"] for r in manifest["ssl"]])
    groups = [np.flatnonzero(owners == obj) for obj in np.unique(owners)]
    if len(groups) != 6 or len(corpus) != len(owners):
        raise ValueError("Unexpected pretraining inventory")
    chunks = [corpus]
    for key in ("target0841", "target1447"):
        part = as_stacks(slots / f"{key}.npy")
        start = sum(map(len, chunks))
        groups.append(np.arange(start, start + len(part)))
        chunks.append(part)
    corpus = torch.cat(chunks).cuda()
    del chunks
    val = torch.from_numpy(np.load(OUT / "surface_val_ct.npy")).cuda()[:, None]
    val_obj = np.array([r["object"] for r in json.loads((OUT / "surface_val_coords.json").read_text())])
    train_x = as_stacks(OUT / "train_ct.npy").cuda()
    train_y = torch.from_numpy(np.load(OUT / "train_label.npy")).cuda()
    target_x = as_stacks(OUT / "eval_ct.npy").cuda()
    split = json.loads((slots / "data.json").read_text())
    for seed in args.seeds:
        rng = np.random.default_rng(721 + seed)
        schedule = np.asarray([sample_ids(groups, rng, BATCH) for _ in range(STEPS)], dtype="<i8")
        schedule_hash = hashlib.sha256(schedule.tobytes()).hexdigest()
        reference = json.loads((OUT / "seen_scroll_run/both" / f"exposure_{seed}.json").read_text())
        if reference["schedule_sha256"] != schedule_hash:
            raise ValueError("Donor/target CT exposure differs from the established six-block run")
        for arm in args.arms:
            steps = 2 * STEPS if arm == "six_long" else STEPS
            folder = FOLDER / arm
            model = encoder_for(arm, seed).cuda()
            locked_json(folder / f"architecture_{seed}.json", dict(
                arm=arm, seed=seed, train_steps=steps, block_evaluations=12 if arm in ("loop","twelve","twelve_fresh") else 6,
                distinct_blocks=len(model.blocks), encoder_parameters=sum(p.numel() for p in model.parameters()),
                encoder_schedule_first_1600=schedule_hash, hardware=torch.cuda.get_device_name(),
                dataset_protocol_sha256=digest(OUT / "seen_scroll_run/protocol.json"),
                shared_initialization=("untied second six drawn independently, other initializations paired"
                    if arm == "twelve_fresh" else "untied second six are initialized as independent copies of the first six")))
            pretrain(model, "outpaint", seed, folder, corpus, groups, val, val_obj, steps=steps)
            fit_ink(model, "head", seed, train_x, train_y, target_x, split, folder, torch.device("cuda"))
            print("completed", arm, seed, flush=True)


if __name__ == "__main__":
    main()
