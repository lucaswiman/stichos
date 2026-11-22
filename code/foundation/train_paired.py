"""Paired-acquisition and same-acquisition distillation on registered Paris 4 CT."""
import argparse
import json
import sys
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dino_surface as dino
import train_cubes as common


ROOT, OUT, DATA = common.ROOT, common.OUT, common.DATA
PAIRS = DATA / "pairs.npz"
TARGETS = DATA / "paired_teacher.npz"
REGISTRATION = OUT / "cube_registration.json"
ARMS = ("scratch", "cross", "synthetic", "wrong", "cross_private")
CHANNELS = 16
SIDE = 48
CROP_TOKENS = 8
PRIVATE_WEIGHT = 0.25


def make_split(centers):
    # Leave the highest-z contiguous fifth for validation. Lower-z cubes within
    # 64 coarse voxels of the split boundary are omitted from training.
    order = np.argsort(centers[:, 0], kind="stable")
    cutoff = centers[order[-int(np.ceil(len(order) / 5))], 0]
    train = np.flatnonzero(centers[:, 0] <= cutoff - 64)
    held = np.flatnonzero(centers[:, 0] >= cutoff)
    if len(train) < 20 or len(held) < 8:
        raise ValueError(f"Need more paired cubes, got {len(train)} train and {len(held)} validation")
    return train, held


def read_pairs():
    with np.load(PAIRS) as files:
        if "fine" not in files:
            raise ValueError("Rebuild pair archive to retain aligned 4.8 µm fine CT")
        names = ("ct", "fine", "target", "centers")
        pairs = {name: files[name] for name in names}
    n = len(pairs["ct"])
    if pairs["ct"].shape != (n, SIDE, SIDE, SIDE) or pairs["fine"].shape != (n, 2*SIDE, 2*SIDE, 2*SIDE):
        raise ValueError("Pair geometry differs from the fixed token grid")
    audit = [row for row in json.loads(REGISTRATION.read_text()) if row["passed"]]
    if not np.array_equal(pairs["centers"], [row["center"] for row in audit]):
        raise ValueError("Pair archive and registration audit describe different patches")
    reconstructed = np.rint(pairs["fine"].reshape(n, SIDE, 2, SIDE, 2, SIDE, 2).mean((2, 4, 6)))
    if not np.array_equal(pairs["target"], reconstructed):
        raise ValueError("Synthetic input does not match 2x area reduction of aligned fine cubes")
    return pairs


@torch.inference_mode()
def extract(batch):
    pairs = read_pairs()
    train, held = make_split(pairs["centers"])
    source_sha = sha256(PAIRS)
    if TARGETS.exists():
        with np.load(TARGETS) as current:
            if current["source_sha"].item() == source_sha:
                return
        raise ValueError("Existing teacher target archive refers to another set of paired cubes")
    net = dino.load_backbone("dino", torch.device("cuda"))
    result = []
    started = time.monotonic()
    for first in range(0, len(pairs["fine"]), batch):
        x = pairs["fine"][first:first+batch]
        x = np.stack(list(dino.normalization(np.minimum(x, 200))))
        x = torch.from_numpy(x[:, None]).to("cuda", torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = net.forward_features(x.contiguous(), view_kind="global")["x_norm_patchtokens"]
        if tokens.shape[1] != (SIDE // 4) ** 3 or not torch.isfinite(tokens).all():
            raise ValueError("Teacher fine-scale token grid does not match the coarse student grid")
        result.append(tokens.to(torch.float16).cpu().numpy())
    del net
    features = np.concatenate(result, axis=0)
    sample = features[train, ::4].reshape(-1, features.shape[-1]).astype(np.float32)
    fit = torch.from_numpy(sample).cuda()
    mean = fit.mean(0)
    torch.manual_seed(2188)
    _, scale, right = torch.pca_lowrank(fit - mean, q=32, center=False, niter=4)
    right = right[:, :CHANNELS].contiguous()
    scale = (scale[:CHANNELS] / (len(fit)-1)**.5).clamp_min(1e-4)
    targets = []
    for items in np.array_split(features, max(1, len(features) // batch)):
        v = torch.from_numpy(items).cuda().float()
        v = ((v-mean) @ right) / scale
        targets.extend(v.clamp(-6, 6).to(torch.float16).cpu().numpy())
    side = SIDE // 4
    y = np.asarray(targets).reshape(len(features), side, side, side, CHANNELS).transpose(0, 4, 1, 2, 3)
    common.atomic(TARGETS, lambda f: np.savez(f, target=y, centers=pairs["centers"],
                                               train=train, held=held, source_sha=source_sha))
    common.write_json(OUT / "paired_teacher.json", dict(
        target_grid=list(y.shape), fit_cubes=len(train), held_cubes=len(held), cube_pair_sha256=source_sha,
        fine_teacher_sha256=sha256(dino.WEIGHTS), pca_scale=scale.tolist(), seconds=time.monotonic()-started))
    print(f"Fine teacher extracted {len(y)} token grids in {time.monotonic()-started:.1f}s", flush=True)


def sha256(path):
    import hashlib
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load():
    pairs = read_pairs()
    with np.load(TARGETS) as d:
        if d["source_sha"].item() != sha256(PAIRS) or not np.array_equal(d["centers"], pairs["centers"]):
            raise ValueError("Fine teacher targets do not match the paired cubes")
        train, held = d["train"], d["held"]
        target = torch.from_numpy(d["target"].copy()).cuda().contiguous()
    inputs = {name: torch.from_numpy(np.minimum(pairs[key], 200)).cuda()
              for name, key in (("native", "ct"), ("synthetic", "target"))}
    def per_cube_normalize(x):
        x = x.float()[:, None]
        dims = (2, 3, 4)
        return ((x - x.mean(dims, keepdim=True)) / x.std(dims, keepdim=True, unbiased=False).clamp_min(3)).clamp(-6, 6)
    residual = common.pack(per_cube_normalize(inputs["native"]) - per_cube_normalize(inputs["synthetic"]))
    residual = residual - residual.mean(1, keepdim=True)
    return pairs["centers"], train, held, inputs, target, residual.half()


def patches(source, ids, offsets, side, factor=1):
    locations = np.arange(side * factor)[None] + offsets[:, :, None] * factor
    z, y, x = [torch.as_tensor(coords, device=source.device) for coords in locations.transpose(1, 0, 2)]
    ix = torch.as_tensor(ids, device=source.device)
    if source.ndim == 4:
        return source[ix[:, None, None, None], z[:, :, None, None],
                      y[:, None, :, None], x[:, None, None, :]][:, None]
    channel_last = source.permute(0, 2, 3, 4, 1)
    return channel_last[ix[:, None, None, None], z[:, :, None, None],
                        y[:, None, :, None], x[:, None, None, :]].permute(0, 4, 1, 2, 3)


@torch.inference_mode()
def validate(net, head, inputs, target, held, batch):
    result = {}
    for domain, x in inputs.items():
        predictions = []
        for ix in np.array_split(held, max(1, (len(held)+batch-1)//batch)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions.append(head(net(x[ix, None].float())).float())
        p = torch.cat(predictions).cpu().numpy()
        y = target[held].float().cpu().numpy()
        interior = np.s_[:,:,2:-2,2:-2,2:-2]
        def stats(ref):
            pp, yy = p[interior], ref[interior]
            # Measure per-cube cosine of spatial variations, after removing token-channel means.
            centered = lambda a: (a-a.mean((2,3,4),keepdims=True)).reshape(len(held), -1)
            pr, yt = centered(pp), centered(yy)
            nrm = np.linalg.norm(pr, axis=1)*np.linalg.norm(yt, axis=1)
            cos = (pr*yt).sum(1)/np.maximum(nrm,1e-8)
            mse = np.square(pp-yy).mean((1,2,3,4))
            null = np.square(yy).mean((1,2,3,4))
            return {"r2": float(1-mse.sum()/null.sum()), "cosine": float(cos.mean()),
                    "per_cube_cosine": cos.tolist(), "mse": float(mse.mean())}
        shifted = [stats(np.roll(y, k, axis))["cosine"] for axis in (2,3,4) for k in (-2,2)]
        result[domain] = stats(y) | {"shifted_cosine": float(np.mean(shifted))}
    return result


def pretrain(arm, seed, steps, batch, folder, datasets):
    centers, train, held, inputs, target, residual = datasets
    enc = common.new_encoder(seed)
    dest = folder / f"{arm}_{seed}_ssl.pt"
    if arm == "scratch":
        return enc
    if dest.exists():
        enc.load_state_dict(torch.load(dest, weights_only=True)["enc"])
        return enc
    head = nn.Conv3d(common.WIDTH, CHANNELS, 1).cuda()
    private = nn.Conv3d(common.WIDTH, 64, 1).cuda()
    opt = torch.optim.AdamW([*enc.parameters(), *head.parameters(), *private.parameters()], lr=.001)
    rng = np.random.default_rng(721 + seed)
    wrong_rng = np.random.default_rng(963 + seed)
    z_order = train[np.argsort(centers[train, 0], kind="stable")]
    far = np.array([np.roll(z_order, i) for i in range(1, len(train))
                    if np.min(np.max(np.abs(centers[z_order]-centers[np.roll(z_order, i)]), axis=1)) >= 128])
    if not len(far):
        raise ValueError("Wrong-pair control requires a distance-preserving derangement")
    values = inputs["synthetic" if arm == "synthetic" else "native"]
    hist = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(steps):
        ids = rng.integers(len(train), size=batch)
        xy = rng.integers(SIDE//4 - CROP_TOKENS + 1, size=(batch, 3))
        source = z_order[ids]
        teacher = far[wrong_rng.integers(len(far)), ids] if arm == "wrong" else source
        volume = patches(values, source, xy, CROP_TOKENS, factor=4)
        truth = patches(target, teacher, xy, CROP_TOKENS)
        private_truth = patches(residual, source, xy, CROP_TOKENS) if arm == "cross_private" else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = enc(volume.float())
            loss = F.smooth_l1_loss(head(features).float(), truth.float())
            if private_truth is not None:
                loss = loss + PRIVATE_WEIGHT * F.smooth_l1_loss(private(features).float(), private_truth.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0, 49, 199, steps-1):
            torch.cuda.synchronize()
            hist.append([step+1, float(loss.detach()), time.monotonic()-start])
            print(f"SSL {arm} seed {seed} step {step+1}/{steps} loss {hist[-1][1]:.4f} "
                  f"in {hist[-1][2]:.1f}s", flush=True)
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    metrics = validate(enc, head, inputs, target, held, batch)
    common.atomic(dest, lambda f: torch.save(dict(enc=enc.state_dict(), head=head.state_dict()), f))
    common.write_json(dest.with_suffix(".json"), dict(
        arm=arm, seed=seed, steps=steps, batch=batch, seconds=seconds,
        history=hist, validation=metrics, wrong_pair_permutations=len(far),
        private_weight=PRIVATE_WEIGHT if arm == "cross_private" else 0,
    ))
    return enc


def train(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    folder = OUT / f"paired_{args.steps}_{args.transfer}"
    folder.mkdir(parents=True, exist_ok=True)
    sets = load()
    centers, tr, va, _, _, _ = sets
    cfg = dict(data_sha256=sha256(PAIRS), targets_sha256=sha256(TARGETS), batch=args.batch,
               transfer_manifest_sha256=sha256(OUT/"manifest.json"), train=tr.tolist(), validation=va.tolist(),
               discarded=len(centers)-len(tr)-len(va), ssl_steps=args.steps, transfer_steps=args.transfer)
    dest = folder / "data.json"
    if dest.exists() and json.loads(dest.read_text()) != cfg:
        raise ValueError("Paired run configuration changed")
    common.write_json(dest, cfg)
    manifest, data = common.load_transfer()
    for seed in args.seeds:
        for arm in args.arms:
            net = pretrain(arm, seed, args.steps, args.batch, folder, sets)
            for low in (True, False):
                for frozen in (True, False):
                    common.transfer(net, arm, seed, low, frozen, args.transfer, args.batch, manifest, data, folder)
            del net


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("extract", "train"))
    p.add_argument("--extract-batch", type=int, default=2)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--transfer", type=int, default=400)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=(0,1,2))
    args = p.parse_args()
    if args.phase == "extract":
        torch.set_num_threads(2)
        extract(args.extract_batch)
    else:
        train(args)
