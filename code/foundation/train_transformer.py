"""Train the scroll transformer MAEs and compare transfer to paired scratch runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_checks import unseen
from train_cubes import OUT, atomic, load_corpus, load_transfer, sample_ids, write_json
from train_surface import regions
from transformer_model import (DECODER_DIM, DEPTH, DIM, HEADS, ReconstructionDecoder,
                               VolumeTransformer, patchify, position_grid)
from transformer_transfer import fit_transfer


STEPS = 1600
BATCH = 8
TOKENIZERS = {"cubic": (8, 8, 8), "thin": (4, 8, 8)}


def surface_target(tokens, patch):
    """Pool 4 by 4 in-plane voxels and preserve each distinct measured depth."""
    b, n, _ = tokens.shape
    z, y, x = patch
    return tokens.reshape(b, n, z, y // 4, 4, x // 4, 4).mean((4, 6)).flatten(2)


class Completion:
    def __init__(self, arm, patch, device):
        self.arm = arm
        self.patch = patch
        if arm == "cube":
            size = (48, 48, 48)
            visible = torch.ones((1, 1, *size), device=device, dtype=torch.bool)
            visible[:, :, 16:32, 16:32, 16:32] = False
            scored = ~visible
        else:
            size = (16, 128, 128)
            vis, score = regions("outpaint")
            visible = vis.unsqueeze(2).expand(1, 1, *size)
            scored = score.unsqueeze(2).expand_as(visible)
        visibility = patchify(visible, patch)
        if (visibility.any(-1) != visibility.all(-1)).any():
            raise ValueError("Physical mask cuts through an encoder token")
        self.observed = visibility[0].all(-1).nonzero().flatten()
        weights = patchify(scored, patch).float()
        if arm == "outpaint":
            weights = surface_target(weights, patch)
        self.target = weights[0].any(-1).nonzero().flatten()
        self.weight = weights[:, self.target]
        self.denominator = self.weight.sum()
        if torch.isin(self.target, self.observed).any():
            raise ValueError("Reconstruction targets overlap encoder inputs")
        grid = tuple(n // p for n, p in zip(size, patch))
        enc_pos = position_grid(grid, DIM, device, patch)
        dec_pos = position_grid(grid, DECODER_DIM, device, patch)
        self.encoder_pos = enc_pos[:, self.observed]
        self.decoder_pos = dec_pos[:, self.observed], dec_pos[:, self.target]

    def values(self, x):
        patches = patchify(x.float(), self.patch)
        known = patches[:, self.observed]
        std, mean = torch.std_mean(known, dim=(1, 2), correction=0, keepdim=True)
        std = std.clamp_min(3)
        target = ((patches[:, self.target] - mean) / std).clamp(-6, 6)
        if self.arm == "outpaint":
            target = surface_target(target, self.patch)
        return ((known - mean) / std).clamp(-6, 6), target

    def predict(self, model, decoder, known):
        return decoder(model.encode(known, self.encoder_pos), *self.decoder_pos)

    def loss(self, pred, target):
        error = F.smooth_l1_loss(pred.float(), target, reduction="none")
        if self.arm == "cube":
            # Same two reconstruction terms as the previous 4³-token cube pilot.
            def detail(t):
                t = t.reshape(*t.shape[:2], 2, 4, 2, 4, 2, 4)
                return (t - t.mean((3, 5, 7), keepdim=True)).flatten(2)
            error = error + 0.5 * F.smooth_l1_loss(detail(pred.float()), detail(target), reduction="none")
        return (error * self.weight).sum() / (len(target) * self.denominator)


def donor_permutation(owners):
    order = np.arange(len(owners))
    for owner in np.unique(owners):
        group = np.flatnonzero(owners == owner)
        if len(group) < 2:
            raise ValueError("Need disjoint samples from the same object for the context control")
        order[group] = np.roll(group, 1)
    return order


@torch.inference_mode()
def validate(task, encoder, decoder, validation, owners):
    swapped = donor_permutation(owners)
    totals = np.zeros(3)
    for ids in np.array_split(np.arange(len(validation)), math.ceil(len(validation) / BATCH)):
        known, target = task.values(validation[ids])
        shuffled, _ = task.values(validation[swapped[ids]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = task.predict(encoder, decoder, known)
            wrong = task.predict(encoder, decoder, shuffled)
        scores = [task.loss(x, target) for x in (pred, wrong, torch.zeros_like(pred))]
        totals += torch.stack(scores).cpu().numpy() * len(ids)
    return dict(zip(("validation_loss", "wrong_context_loss", "zero_loss"), (totals / len(validation)).tolist()))


def pretrain(encoder, arm, seed, folder, train, groups, val, val_owners, steps=STEPS):
    path = folder / f"{arm}_{seed}_ssl.pt"
    result = path.with_suffix(".json")
    if path.exists() and result.exists():
        encoder.load_state_dict(torch.load(path, weights_only=True)["encoder"])
        return json.loads(result.read_text())["seconds"]
    task = Completion(arm, encoder.patch_shape, train.device)
    decoder = ReconstructionDecoder(task.weight.shape[-1]).cuda()
    params = [*encoder.parameters(), *decoder.parameters()]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=.05, fused=True)
    rng = np.random.default_rng(721 + seed)
    history = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(steps):
        ids = sample_ids(groups, rng, BATCH)
        x = train[ids]
        if arm == "cube":
            x = x.permute(0, 1, *rng.permutation([2, 3, 4]).tolist())
        elif i % 2:
            x = x.flip((-1,))
        known, target = task.values(x)
        warmup = min((i + 1) / 80, 1.)
        cosine = .1 + .9 * (1 + math.cos(math.pi * max(0, i - 79) / (steps - 80))) / 2
        for group in opt.param_groups:
            group["lr"] = 3e-4 * warmup * cosine
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = task.predict(encoder, decoder, known)
            loss = task.loss(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if i == 0 or (i + 1) % 200 == 0:
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"{arm} step {i + 1}, loss {value}")
            history.append([i + 1, value])
            print("pretrain", folder.name, arm, seed, i + 1, round(value, 4),
                  round(time.monotonic() - start, 1), flush=True)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    metrics = validate(task, encoder, decoder, val, val_owners)
    atomic(path, lambda f: torch.save(dict(encoder=encoder.state_dict(), decoder=decoder.state_dict(),
                                           patch_shape=encoder.patch_shape), f))
    write_json(result, dict(**metrics, seconds=seconds, steps=steps, batch=BATCH, training_loss=history,
                            training_examples=sum(map(len, groups)), validation_examples=len(val)))
    print("validation", arm, seed, metrics, flush=True)
    return seconds


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest, data = load_transfer()
    cube, owners, held = load_corpus()
    cube = cube[:, None]
    cube_groups = [np.flatnonzero((owners == key) & ~held) for key in sorted(set(owners))]
    source = torch.from_numpy(np.load(OUT / "ssl_ct.npy")).cuda().permute(0, 3, 1, 2)[:, None]
    source_owners = np.array([r["object"] for r in manifest["ssl"]])
    surface_groups = [np.flatnonzero(source_owners == key) for key in sorted(set(source_owners))]
    te, coords = unseen(manifest)
    datasets = {"cube": (cube, cube_groups, cube[held], owners[held]),
                "outpaint": (source, surface_groups, te[:, None], np.array([p["object"] for p in coords]))}
    for seed in args.seeds:
        for family in args.tokenizers:
            patch = TOKENIZERS[family]
            arms = ("cube", "outpaint") if family == "cubic" else ("outpaint",)
            folder = OUT / ("transformer_run" if family == "cubic" else "transformer_thin_run")
            folder.mkdir(exist_ok=True)
            def fresh():
                torch.manual_seed(seed)
                return VolumeTransformer(patch).cuda()
            protocol = dict(patch_shape=list(patch), embedding_dim=DIM, encoder_blocks=DEPTH, heads=HEADS,
                            encoder_parameters=sum(v.numel() for v in fresh().parameters()), pretrain_steps=STEPS,
                            ink_steps=400, pretrain_batch=BATCH, ink_batch=8, seeds=[0, 1, 2],
                            arms=["scratch", *arms, "matched"], decoder_blocks=2, decoder_dim=DECODER_DIM,
                            transfer_manifest_sha256=hashlib.sha256((OUT/"manifest.json").read_bytes()).hexdigest(),
                            cube_train_count=int((~held).sum()), cube_holdout_count=int(held.sum()),
                            surface_train_count=len(source), surface_holdout_count=len(te),
                            matched="scratch given the longest SSL wall time of its family and seed")
            config = folder / "protocol.json"
            if config.exists() and json.loads(config.read_text()) != protocol:
                raise ValueError(f"Run settings changed in {folder}")
            write_json(config, protocol)
            times = []
            for arm in (*arms, "scratch", "matched"):
                encoder = fresh()
                if arm in arms:
                    elapsed = pretrain(encoder, arm, seed, folder, *datasets[arm])
                    times.append(elapsed)
                for low in (True, False):
                    fit_transfer(encoder, arm, seed, low, data, manifest, folder,
                                 extra_seconds=max(times) if arm == "matched" else 0.)
            print("completed", family, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--tokenizers", choices=TOKENIZERS, nargs="+", default=list(TOKENIZERS))
    run(parser.parse_args())
