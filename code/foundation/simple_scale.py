"""Controlled continuations of the crackle and writing-face transformers."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from raw_sheet_model import DATA, ROOT, OUT, normalize
from raw_sheet_recto import load_recto, samples
from train_cubes import atomic, write_json

RUN = ROOT / "outputs/foundation/simple_scale"
ARMS = ("longer", "larger", "rotated")


def enlarge(blocks):
    """Preserve the checkpoint function while widening the MLPs and adding two blocks."""
    device = next(blocks.parameters()).device
    for block in blocks:
        old_in, old_out = block.linear1, block.linear2
        inner = old_in.out_features
        block.linear1 = nn.Linear(64, 512, device=device)
        block.linear2 = nn.Linear(512, 64, device=device)
        with torch.no_grad():
            block.linear1.weight[:inner].copy_(old_in.weight)
            block.linear1.bias[:inner].copy_(old_in.bias)
            block.linear2.weight.zero_()
            block.linear2.weight[:, :inner].copy_(old_out.weight)
            block.linear2.bias.copy_(old_out.bias)
    for _ in range(2):
        block = nn.TransformerEncoderLayer(64, 4, 512, dropout=0, batch_first=True,
                                          activation="gelu", norm_first=True, device=device)
        nn.init.zeros_(block.self_attn.out_proj.weight)
        nn.init.zeros_(block.self_attn.out_proj.bias)
        nn.init.zeros_(block.linear2.weight)
        nn.init.zeros_(block.linear2.bias)
        blocks.append(block)


def make_model(task, seed, arm):
    if task == "face":
        model = load_recto(seed, adapt=True)
        blocks = model.sheet.attention
    else:
        from original_crackle_model import load
        model = load(seed)
        blocks = model.transformer
    if arm == "larger":
        enlarge(blocks)
    return model


def rotate(x, y, rng):
    """Exact baseline views are retained in half the examples; mask unsupported targets."""
    dim = x.ndim - 2
    n = len(x)
    matrices = np.broadcast_to(np.eye(dim), (n, dim, dim)).copy()
    which = np.flatnonzero(rng.random(n) < .5)
    if dim == 3:
        from scipy.spatial.transform import Rotation
        if len(which):
            matrices[which] = Rotation.random(len(which), random_state=rng).as_matrix()
    else:
        theta = rng.uniform(-np.pi / 4, np.pi / 4, len(which))
        c, s = np.cos(theta), np.sin(theta)
        matrices[which] = np.stack([c, -s, s, c], axis=-1).reshape(-1, 2, 2)
    affine = np.pad(matrices, ((0, 0), (0, 0), (0, 1)))
    grid = F.affine_grid(torch.tensor(affine, device=x.device, dtype=x.dtype), x.shape, align_corners=False)
    v = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    target = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0]
    valid = grid.abs().amax(dim=-1) <= 1 - 1 / x.shape[-1] + 1e-6
    return v, target, valid, len(which)


def binary_loss(logit, target):
    y = target.float()
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=logit.new_tensor(2.0))
    p = logit.sigmoid()
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + .35 * dice


class WritingFaceTask:
    def __init__(self):
        splits = json.loads((OUT / "adapt_recto_split.json").read_text())
        sheets = json.loads((OUT / "usable.json").read_text())
        self.sx, self.sy = samples("cubes", sheets["train"], "labels")
        self.faces = [samples("recto", [n for n in splits["train"] if n.startswith(s)], "recto")
                      for s in ("s1_", "s4_", "s5_")]
        counts = np.bincount(self.sy.ravel(), minlength=4)[1:]
        self.weights = torch.tensor((counts.mean() / counts) ** .5, dtype=torch.float32, device="cuda")
        self.val = []
        for name in splits["validation"]:
            with np.load(DATA / "recto" / (name + ".npz")) as d:
                self.val.append((d["ct"][::4], d["recto"][::4]))

    def batch(self, rng):
        i = rng.integers(len(self.sx), size=4)
        x, y = [self.sx[i]], [self.sy[i]]
        for rx, ry in self.faces:
            i = rng.integers(len(rx), size=2)
            x.append(rx[i])
            y.append(ry[i])
        v = torch.from_numpy(np.concatenate(x)).cuda().float()[:, None]
        t = torch.from_numpy(np.concatenate(y)).cuda().long()
        perm = rng.permutation(3)
        axes = np.flatnonzero(rng.random(3) < .5)
        return (v.permute(0, 1, *[int(k+2) for k in perm]).flip([int(k+2) for k in axes]),
                t.permute(0, *[int(k+1) for k in perm]).flip([int(k+1) for k in axes]))

    def loss(self, model, v, target, valid):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            geo, face, _ = model(normalize(v))
        region = (slice(4, -4),) * 3
        y = target[(slice(None), *region)].long()
        ok = valid[(slice(None), *region)]
        sheet_truth = torch.where(ok[:4], y[:4] - 1, -1)
        mat = geo[(slice(0, 4), slice(None), *region)].float()
        logits = face[(slice(4, None), 0, *region)].float()
        return (F.cross_entropy(mat, sheet_truth, weight=self.weights, ignore_index=-1)
                + binary_loss(logits[ok[4:]], y[4:][ok[4:]]))

    @torch.inference_mode()
    def validate(self, model):
        loss, ap = [], []
        for ct, lab in self.val:
            scores, values, truth = [], [], []
            for start in range(0, len(ct), 8):
                x = torch.from_numpy(ct[start:start+8]).cuda().float()[:, None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    g, f, _ = model(normalize(x))
                ix = np.s_[:, 4:-4:3, 4:-4:3, 4:-4:3]
                valid = x[:, 0][ix] > 0
                logit = f[:, 0].float()[ix][valid]
                values.append(logit)
                scores.append(((1-g.float().softmax(1)[:, 0][ix][valid])*logit.sigmoid()).cpu().numpy())
                truth.append(torch.from_numpy(lab[start:start+8]).cuda()[ix][valid])
            y = torch.cat(truth)
            if y.any() and (~y).any():
                loss.append(binary_loss(torch.cat(values), y).item())
                ap.append(average_precision_score(y.cpu().numpy(), np.concatenate(scores)))
        return float(np.mean(loss)), float(np.mean(ap))


class CrackleTask:
    def __init__(self, seed):
        import cv2
        import original_crackle_data as source
        from original_crackle_model import dataset
        cv2.setNumThreads(1)
        if "CRACKLE_CASES" in os.environ:
            source.DATA = Path(os.environ["CRACKLE_CASES"])
        history = json.loads((source.OUT / f"training_{seed}.json").read_text())
        self.training = dataset(history["train"])
        self.val = [source.readcase(name) for name in history["validation"]]

    def batch(self, rng):
        from original_crackle_model import batch
        return batch(self.training, rng)

    def loss(self, model, x, y, valid):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(x)[:, 16:48, 16:48].float()
        keep = valid[:, 16:48, 16:48]
        return binary_loss(logit[keep], y[:, 16:48, 16:48][keep])

    @torch.inference_mode()
    def validate(self, model):
        from original_crackle_model import scan
        loss, ap = [], []
        for im, mask in self.val:
            p = scan(model, im, views=False)[::3, ::3].copy()
            y = mask[::3, ::3] > 0
            ap.append(average_precision_score(y.ravel(), p.ravel()))
            logit = torch.logit(torch.from_numpy(p), eps=1e-6)
            loss.append(binary_loss(logit, torch.from_numpy(y)).item())
        return float(np.mean(loss)), float(np.mean(ap))


def train(task_name, seed, arms, steps, every):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    task = WritingFaceTask() if task_name == "face" else CrackleTask(seed)
    RUN.mkdir(exist_ok=True, parents=True)
    for arm in arms:
        torch.manual_seed(238961 + seed)
        model = make_model(task_name, seed, arm)
        rng = np.random.default_rng(55331 + seed)
        angles = np.random.default_rng(88317 + seed)
        opt = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.01)
        record = {"task":task_name, "seed":seed, "arm":arm, "steps":steps,
                  "parameters":sum(p.numel() for p in model.parameters()), "history":[]}
        tag = f"{task_name}_{arm}_{seed}"
        best = -np.inf
        running = torch.zeros((), device="cuda")
        rotations = 0
        for step in range(steps+1):
            if step:
                model.train()
                x, y = task.batch(rng)
                if arm == "rotated":
                    x, y, valid, count = rotate(x, y, angles)
                    rotations += count
                else:
                    valid = torch.ones_like(y, dtype=torch.bool)
                loss = task.loss(model, x, y, valid)
                running += loss.detach()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2)
                opt.param_groups[0]["lr"] = .0002*(.15+.85*(1+np.cos(np.pi*step/steps))/2)
                opt.step()
            if step % every == 0 or step == steps:
                model.eval()
                loss, ap = task.validate(model)
                elapsed = step % every or every
                row = dict(step=step, validation_loss=loss, validation_ap=ap, rotations=rotations,
                           training_loss=float(running.item()/elapsed) if step else None)
                running.zero_()
                record["history"].append(row)
                if ap > best:
                    best = ap
                    record["selected"] = step
                    atomic(RUN / f"{tag}.pt", lambda f: torch.save(model.state_dict(), f))
                write_json(RUN / f"{tag}.json", record)
                print(tag, row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("crackle", "face"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--every", type=int, default=300)
    args = parser.parse_args()
    train(args.task, args.seed, args.arms, args.steps, args.every)

