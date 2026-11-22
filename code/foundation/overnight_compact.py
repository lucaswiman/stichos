"""Matched donor boundary-loss trials for the six-block outpainting encoder."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cubes import atomic, write_json
from train_transformer import Completion
from transformer_model import ReconstructionDecoder, VolumeTransformer
from transformer_transfer import CORE, normalize_ct

DATA = Path("/tmp/scrollprize-data")
BATCH = 8
INFER_BATCH = 12


@dataclass(frozen=True)
class Condition:
    name: str
    encoder: str = "neither"
    reader: str = "local"
    unfreeze: int = 2
    objective_pair: str = "boundary"
    radius: int = 1
    weight: float = 4.0
    ssl_steps: int = 0
    expanded: bool = True
    donor_fit: str = "both"
    budget: float = 1.
    jitter: bool = False
    adaptation_steps: int = 48000
    seeds: tuple = (0, 1, 2)


PLANS = (
    Condition("seen-local-last2", encoder="both", adaptation_steps=12000),
    Condition("unseen-local-last2", adaptation_steps=12000),
    Condition("seen-local-long", encoder="both"),
    Condition("unseen-local-long"),
    Condition("seen-point-last2", encoder="both", reader="point"),
    Condition("unseen-point-last2", reader="point"),
    Condition("seen-local-ct-last2", encoder="both", reader="ct_skip"),
    Condition("unseen-local-ct-last2", reader="ct_skip"),
    Condition("seen-local-frozen", encoder="both", unfreeze=0),
    Condition("unseen-local-frozen", unfreeze=0),
    Condition("seen-local-pair-ranking", encoder="both", objective_pair="paired"),
    Condition("unseen-local-pair-ranking", objective_pair="paired"),
    Condition("seen-local-wide-band", encoder="both", radius=3, weight=2.),
    Condition("unseen-local-wide-band", radius=3, weight=2.),
    Condition("unseen-continued-local", ssl_steps=160000),
    Condition("seen-continued-local", encoder="both", ssl_steps=160000),
    Condition("seen-local-last4", encoder="both", unfreeze=4),
    Condition("unseen-local-last4", unfreeze=4),
    Condition("scratch-local-all", encoder="scratch", unfreeze=6, seeds=(0, 1, 2, 3, 4)),
    Condition("scratch-local-ct", encoder="scratch", reader="ct_skip", unfreeze=6, seeds=(0, 1, 2, 3, 4)),
    Condition("unseen-continued-local-ct", reader="ct_skip", ssl_steps=160000),
    Condition("seen-continued-local-ct", encoder="both", reader="ct_skip", ssl_steps=160000),
)
PLANS += tuple(Condition(f"{exposure}-{donor}-only", encoder=enc, donor_fit=donor)
               for exposure, enc in (("seen", "both"), ("unseen", "neither"))
               for donor in ("PHerc0009B", "PHerc0814"))
PLANS += tuple(Condition(f"{exposure}-{int(budget*100)}pct-{reader}", encoder=enc,
                         reader=reader, budget=budget)
               for exposure, enc in (("seen", "both"), ("unseen", "neither"))
               for budget in (.20, .50) for reader in ("local", "ct_skip"))
PLANS += tuple(Condition(f"{exposure}-depth-jitter-{reader}", encoder=enc,
                         reader=reader, jitter=True, objective_pair=method)
               for exposure, enc in (("seen", "both"), ("unseen", "neither"))
               for reader in ("local", "ct_skip") for method in ("boundary", "paired"))
PLANS += (
    Condition("seen-multiresolution-last2", encoder="both", reader="multi_ct"),
    Condition("unseen-multiresolution-last2", reader="multi_ct"),
    Condition("seen-continued-multiresolution", encoder="both", reader="multi_ct", ssl_steps=160000),
    Condition("unseen-registered-only-continued", ssl_steps=160000, expanded=False),
)
PLANS += tuple(Condition(f"{enc}-{reader}-{steps // 1000}k-ssl", encoder=enc, reader=reader,
                         ssl_steps=steps, seeds=(3, 4, 5))
               for enc in ("fresh_both", "fresh_neither")
               for steps in (40000, 160000) for reader in ("local", "ct_skip"))


EARLY = ("seen-local-last2", "unseen-local-last2", "seen-local-ct-last2",
         "seen-continued-local", "unseen-local-ct-last2", "seen-multiresolution-last2",
         "fresh_both-local-40k-ssl", "unseen-continued-local",
         "seen-local-pair-ranking", "fresh_neither-local-40k-ssl",
         "seen-continued-multiresolution", "unseen-local-pair-ranking")


def unlocked_jobs():
    order = []
    published = {}
    by_name = {setting.name: setting for setting in PLANS}
    queue = [by_name[name] for name in EARLY]
    queue.extend(setting for setting in PLANS if setting.name not in EARLY)
    for setting in queue:
        for seed in setting.seeds:
            for method in ("bce", setting.objective_pair):
                key = (setting.encoder, setting.reader, setting.unfreeze, setting.ssl_steps, setting.expanded,
                       setting.donor_fit, setting.budget, setting.jitter, setting.adaptation_steps,
                       seed, method, setting.radius if method == "boundary" else 0,
                       setting.weight if method == "boundary" else 0.)
                if key not in published:
                    published[key] = len(order)
                    order.append((setting, seed, method, published[key] if method == "bce" else ref))
                if method == "bce":
                    ref = published[key]
    return tuple(order)


JOBS = unlocked_jobs()



class DenseReader(nn.Module):
    """Ordered depth tokens, independent 8×8 phases, optional direct CT residual."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "point":
            self.tokens = nn.Conv2d(384, 64, 1)
        else:
            self.tokens = nn.Sequential(nn.Conv2d(384, 128, 3, padding=1), nn.GELU(),
                                        nn.Conv2d(128, 64, 1))
        if kind in ("ct_skip", "multi_ct"):
            self.direct = nn.Sequential(nn.Conv2d(16, 24, 3, padding=1), nn.GroupNorm(4, 24),
                                        nn.GELU(), nn.Conv2d(24, 16, 3, padding=1),
                                        nn.GELU(), nn.Conv2d(16, 1, 1))
            nn.init.zeros_(self.direct[-1].weight)
            nn.init.zeros_(self.direct[-1].bias)
        if kind == "multi_ct":
            self.coarse = nn.Sequential(nn.Conv2d(16, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, 1, 1))
            nn.init.zeros_(self.coarse[-1].weight)
            nn.init.zeros_(self.coarse[-1].bias)

    def forward(self, tokens, normalized):
        stacked = tokens.reshape(-1, 2, 16, 16, 192).permute(0, 1, 4, 2, 3).reshape(-1, 384, 16, 16)
        local = F.pixel_shuffle(self.tokens(stacked).contiguous(), 8)[:, 0]
        if self.kind in ("ct_skip", "multi_ct"):
            local = local + self.direct(normalized[:, 0])[:, 0]
        if self.kind == "multi_ct":
            coarse = self.coarse(F.avg_pool2d(normalized[:, 0], 4))
            local = local + F.interpolate(coarse, size=(128, 128), mode="bilinear", align_corners=False)[:, 0]
        return local.float()


def edge_pairs(labels, values):
    """Yield signed ink-minus-background scores over marked four-neighbour pairs."""
    for dim in (-1, -2):
        n = labels.shape[dim] - 1
        a, b = labels.narrow(dim, 0, n), labels.narrow(dim, 1, n)
        mask = (a != 0) & (b != 0) & (a != b)
        difference = values.narrow(dim, 0, n) - values.narrow(dim, 1, n)
        yield torch.where(a == 2, difference, -difference), mask


def contrast_band(labels, radius):
    width = radius * 2 + 1
    has_ink = F.max_pool2d((labels[:, None] == 2).float(), width, 1, radius)[:, 0] > 0
    has_bg = F.max_pool2d((labels[:, None] == 1).float(), width, 1, radius)[:, 0] > 0
    return has_ink & has_bg & (labels != 0)


def objective(logits, labels, method, radius, weight):
    known = labels != 0
    error = F.binary_cross_entropy_with_logits(logits.float(), (labels == 2).float(), reduction="none")
    weights = known.float()
    if method == "boundary":
        weights = weights + (weight - 1) * contrast_band(labels, radius)
    loss = (error * weights).sum() / weights.sum().clamp_min(1)
    if method == "paired":
        parts = [(F.softplus(-d) * mask, mask) for d, mask in edge_pairs(labels, logits.float())]
        edge = sum(value.sum() for value, _ in parts)
        count = sum(mask.sum() for _, mask in parts).clamp_min(1)
        loss = loss + 0.5 * edge / count
    return loss


def stack(path):
    x = np.load(path)
    if x.dtype != np.uint8 or x.shape[1:] != (128, 128, 16):
        raise ValueError(f"Invalid CT stack at {path}")
    return torch.from_numpy(x).permute(0, 3, 1, 2).unsqueeze(1).cuda()


def load_json(path):
    return json.loads(path.read_text())


def digest(tensor_path):
    fingerprint = hashlib.sha256()
    with tensor_path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 2 ** 20), b""):
            fingerprint.update(chunk)
    return fingerprint.hexdigest()


def save_pt(path, data):
    atomic(path, lambda stream: torch.save(data, stream))


def validate_known(labels):
    if not np.isin(labels, (0, 1, 2)).all():
        raise ValueError("Unknown, background, and ink must be encoded as 0, 1, and 2")
    return labels


def init_models(condition, seed, data):
    torch.manual_seed(seed)
    model = VolumeTransformer().cuda()
    starting = None
    if condition.encoder in ("neither", "both"):
        start = (data / "overnight_compact/checkpoints" / condition.encoder / f"outpaint_{seed}_ssl.pt")
        starting = torch.load(start, weights_only=True, map_location="cpu")
        model.load_state_dict(starting["encoder"])
    return model, starting


def cosine(update, steps, warmup):
    return min(update / warmup, 1.0) * (0.1 + 0.9 * (1 + math.cos(math.pi *
           max(0, update - warmup) / max(1, steps - warmup))) / 2)


@torch.no_grad()
def ssl_validation(task, model, decoder, ct, owners):
    model.eval()
    decoder.eval()
    swap = np.arange(len(owners))
    for obj in np.unique(owners):
        selected = np.flatnonzero(owners == obj)
        swap[selected] = np.roll(selected, 1)
    losses = []
    for ids in np.array_split(np.arange(len(ct)), math.ceil(len(ct) / BATCH)):
        known, target = task.values(ct[ids])
        other, _ = task.values(ct[swap[ids]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = task.predict(model, decoder, known)
            wrong = task.predict(model, decoder, other)
        losses.append(np.array([float(task.loss(p, target)) for p in
                               (prediction, wrong, torch.zeros_like(prediction))]) * len(ids))
    return dict(zip(("aligned", "wrong_context", "zero"), (np.sum(losses, axis=0) / len(ct)).tolist()))


def extend_ssl(model, starting, condition, seed, data, manifest, args, identity, folder):
    if not condition.ssl_steps:
        return None
    ssl_key = {k: v for k, v in identity["data_sha256"].items()
               if k not in ("train_ct.npy", "train_label.npy", "eval_ct.npy", "seen_scroll_data/data.json")}
    ssl_id = dict(encoder=condition.encoder, seed=seed, steps=condition.ssl_steps,
                  pilot=args.pilot_steps, expanded=condition.expanded, inputs=ssl_key,
                  worker=identity["worker_sha256"])
    store = hashlib.sha256(json.dumps(ssl_id, sort_keys=True).encode()).hexdigest()[:16]
    cache = args.out / "ssl_starts" / store
    cache.mkdir(parents=True, exist_ok=True)
    prologue = cache / "ssl_finished.pt"
    resume = cache / "ssl_resume.pt"
    steps = min(condition.ssl_steps, args.pilot_steps) if args.pilot_steps else condition.ssl_steps
    if prologue.exists():
        saved = torch.load(prologue, map_location="cpu", weights_only=True)
        if saved["identity"] != ssl_id:
            raise ValueError("Completed outpainting artifact does not match this condition")
        model.load_state_dict(saved["encoder"])
        return saved["metrics"]
    task = Completion("outpaint", model.patch_shape, torch.device("cuda"))
    decoder = ReconstructionDecoder(task.weight.shape[-1]).cuda()
    if starting is not None:
        decoder.load_state_dict(starting["decoder"])
    params = [*model.parameters(), *decoder.parameters()]
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=.05, fused=True)
    corpus = stack(data / "ssl_ct.npy")
    owners = np.asarray([r["object"] for r in manifest["ssl"]])
    names = ("target0841", "target1447") if condition.encoder.removeprefix("fresh_") == "both" else ("reference0841", "reference1447")
    slots = [stack(data / "seen_scroll_data" / f"{n}.npy") for n in names]
    full = torch.cat([corpus, *slots])
    del corpus, slots
    owners = np.concatenate((owners, *[np.repeat(n, len(np.load(data / "seen_scroll_data" / f"{n}.npy",
                                        mmap_mode="r"))) for n in names]))
    pools = [np.flatnonzero(owners == name) for name in np.unique(owners)]
    if len(owners) != len(full):
        raise ValueError("Outpainting source labels and rows mismatch")
    slab_paths = slab_files(data) if condition.expanded else []
    native = []
    native_counts = {}
    for path in slab_paths:
        with np.load(path, allow_pickle=False) as archive:
            slabs, held = archive["ct"], archive["held"]
        part = torch.from_numpy(slabs[~held, None]).cuda()
        if not len(part):
            raise ValueError(f"No eligible slabs at {path}")
        native.append(part)
        native_counts[path.stem] = len(part)
    n_registered = 4 if native else BATCH
    rng = np.random.default_rng(9531 + seed)
    start, elapsed = 0, 0.0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["identity"] != ssl_id:
            raise ValueError("Outpainting resume fingerprint mismatch")
        model.load_state_dict(saved["encoder"])
        decoder.load_state_dict(saved["decoder"])
        opt.load_state_dict(saved["opt"])
        start, elapsed = saved["step"], saved["elapsed"]
        rng.bit_generator.state = json.loads(saved["rng_json"])
    model.train()
    decoder.train()
    tick = time.monotonic()
    for update in range(start + 1, steps + 1):
        registered = [rng.choice(pools[g]) for g in rng.integers(len(pools), size=n_registered)]
        x = full[registered]
        if native:
            sampled = [native[g][rng.integers(len(native[g]))] for g in rng.integers(len(native), size=BATCH - n_registered)]
            x = torch.cat((x, torch.stack(sampled)))
        if update % 2 == 0:
            x = x.flip(-1)
        known, target = task.values(x)
        opt.param_groups[0]["lr"] = 1.5e-4 * cosine(update, steps, 120)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = task.loss(task.predict(model, decoder, known), target)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if update % 800 == 0 or update == steps:
            elapsed += time.monotonic() - tick
            write_json(folder / "progress.json", dict(stage="outpaint", step=update, steps=steps,
                       loss=float(loss.detach()), training_seconds=elapsed))
            save_pt(resume, dict(identity=ssl_id, encoder=model.state_dict(), decoder=decoder.state_dict(),
                    opt=opt.state_dict(), step=update, elapsed=elapsed, rng_json=json.dumps(rng.bit_generator.state)))
            print("outpaint", update, "/", steps, round(float(loss.detach()), 4), flush=True)
            tick = time.monotonic()
    validation = torch.from_numpy(np.load(data / "surface_val_ct.npy")).cuda()[:, None]
    owners = np.asarray([r["object"] for r in load_json(data / "surface_val_coords.json")])
    checks = ssl_validation(task, model, decoder, validation, owners)
    metrics = dict(steps=steps, training_seconds=elapsed, validation=checks, source_slots=names,
                   native_non_target_groups=native_counts, registered_batch=n_registered)
    save_pt(prologue, dict(identity=ssl_id, encoder=model.state_dict(), metrics=metrics))
    resume.unlink(missing_ok=True)
    return metrics


def predict(model, head, ct):
    normal = normalize_ct(ct)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return head(model(normal), normal)


@torch.inference_mode()
def predict_all(model, head, ct):
    model.eval()
    head.eval()
    return torch.cat([predict(model, head, batch).cpu() for batch in ct.split(INFER_BATCH)])


def masked_metrics(prediction, labels, rows):
    output = {}
    owners = np.array([r["object"] for r in rows])
    for owner in np.unique(owners):
        ids = owners == owner
        p = prediction[ids, CORE, CORE]
        y = torch.from_numpy(labels[ids, CORE, CORE])
        m = y != 0
        target = (y[m] == 2).numpy()
        scores = p[m].numpy()
        edge = contrast_band(y, 1)
        edge_y, edge_p = (y[edge] == 2).numpy(), p[edge].numpy()
        comparisons = torch.cat([delta[valid] for delta, valid in edge_pairs(y, p)])
        shifted = []
        for dy, dx in ((-16, 0), (16, 0), (0, -16), (0, 16)):
            view = prediction[ids, 32+dy:96+dy, 32+dx:96+dx]
            shifted.append(float(average_precision_score(target, view[m].numpy())))
        ap = float(average_precision_score(target, scores))
        output[str(owner)] = dict(ap=ap, auc=float(roc_auc_score(target, scores)),
                             prevalence=float(target.mean()), sites=int(ids.sum()), pixels=len(target),
                             boundary_ap=float(average_precision_score(edge_y, edge_p)) if len(edge_y) else None,
                             boundary_prevalence=float(edge_y.mean()) if len(edge_y) else None,
                             edge_pair_accuracy=float(((comparisons > 0).float() + .5 *
                                                       (comparisons == 0)).mean()) if len(comparisons) else None,
                             edge_pairs=len(comparisons), shifted_ap=float(np.mean(shifted)),
                             ap_minus_shifted=ap - float(np.mean(shifted)))
    return output


def adapt(model, condition, seed, method, data, manifest, split, args, identity, folder):
    eligible = np.asarray(split["adapt_indices"], dtype=np.int64)
    heldout = np.asarray(split["calibration_indices"], dtype=np.int64)
    rows = manifest["train"]
    if (len(eligible) != 496 or len(heldout) != 121
            or len(np.unique(np.concatenate((eligible, heldout)))) != len(rows)
            or {rows[i]["segment"] for i in eligible} & {rows[i]["segment"] for i in heldout}):
        raise ValueError("Unexpected donor crop split")
    x = stack(data / "train_ct.npy")
    lab = validate_known(np.load(data / "train_label.npy"))
    train_y = torch.from_numpy(lab).cuda()
    objects = np.array([r["object"] for r in rows])
    donor_names = list(np.unique(objects[eligible])) if condition.donor_fit == "both" else [condition.donor_fit]
    chosen = np.random.default_rng(95003 + seed)
    groups = []
    for name in donor_names:
        available = chosen.permutation(eligible[objects[eligible] == name])
        groups.append(available[:max(1, round(len(available) * condition.budget))])
    if any(not len(g) for g in groups) or BATCH % len(groups):
        raise ValueError("Expected nonempty training groups and a balanced batch")
    rng = np.random.default_rng(42170 + seed)
    steps = args.pilot_steps or args.steps or condition.adaptation_steps
    sequence = np.stack([rng.choice(g, size=(steps, BATCH // len(groups))) for g in groups], axis=1)
    sequence = torch.from_numpy(sequence.reshape(steps, BATCH)).cuda()
    model.requires_grad_(False)
    if condition.unfreeze:
        for block in model.blocks[-condition.unfreeze:]:
            block.requires_grad_(True)
        model.norm.requires_grad_(True)
    if condition.unfreeze == len(model.blocks):
        model.embed.requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(28102 + seed)
        head = DenseReader(condition.reader)
    head.cuda()
    encoder_params = [p for p in model.parameters() if p.requires_grad]
    params = [*head.parameters(), *encoder_params]
    buckets = [dict(params=list(head.parameters()), lr=3e-4)]
    if encoder_params:
        buckets.append(dict(params=encoder_params, lr=3e-5 if condition.encoder != "scratch" else 1.5e-4))
    rates = [g["lr"] for g in buckets]
    opt = torch.optim.AdamW(buckets, weight_decay=.05, fused=True)
    resume = folder / "adapt_resume.pt"
    best_file = folder / "best_donor.pt"
    best_score = -math.inf
    start, elapsed, trace = 0, 0., []
    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError("Adaptation resume fingerprint mismatch")
        start, elapsed, trace = saved["step"], saved["elapsed"], saved["trace"]
        model.load_state_dict(saved["encoder"])
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"])
    if best_file.exists():
        previous = torch.load(best_file, weights_only=True, map_location="cpu")
        if previous["identity"] != identity:
            raise ValueError("Best donor checkpoint fingerprint mismatch")
        best_score = previous["selection_score"]
    torch.cuda.synchronize()
    tick = time.monotonic()
    for update in range(start + 1, steps + 1):
        ids = sequence[update - 1]
        ct, y = x[ids], train_y[ids]
        if update % 2 == 0:
            ct, y = ct.flip(-1), y.flip(-1)
        if condition.jitter:
            dz = (update * 7 + seed) % 5 - 2
            planes = (torch.arange(16, device=ct.device) + dz).clamp(0, 15)
            ct = ct.index_select(2, planes)
        opt.zero_grad(set_to_none=True)
        for group, rate in zip(opt.param_groups, rates):
            group["lr"] = rate * cosine(update, steps, 100)
        pred = predict(model, head, ct)
        loss = objective(pred, y, method, condition.radius, condition.weight)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        if update % min(800, steps) == 0 or update == steps:
            torch.cuda.synchronize()
            elapsed += time.monotonic() - tick
            scalar = float(loss.detach())
            if not math.isfinite(scalar):
                raise FloatingPointError(f"Nonfinite objective at {update}")
            entry = dict(step=update, loss=scalar, training_seconds=elapsed)
            if update % 2400 == 0 or update == steps:
                entry["donor"] = masked_metrics(predict_all(model, head, x[heldout]), lab[heldout],
                                                [rows[i] for i in heldout])
                # Single-donor runs select only on the fitted object, keeping the other independent.
                score = float(np.mean([val["ap"] for obj, val in entry["donor"].items()
                                      if obj in donor_names]))
                if score > best_score:
                    best_score = score
                    save_pt(best_file, dict(identity=identity, selection_score=score, step=update,
                            encoder=model.state_dict(), head=head.state_dict(), donor=entry["donor"]))
            trace.append(entry)
            save_pt(resume, dict(identity=identity, step=update, elapsed=elapsed, trace=trace,
                                encoder=model.state_dict(), head=head.state_dict(), opt=opt.state_dict()))
            write_json(folder / "progress.json", dict(stage="adapt", steps=steps, **entry))
            print("adapt", condition.name, seed, method, update, "/", steps, round(scalar, 4),
                  round(elapsed, 1), flush=True)
            tick = time.monotonic()
    state_path = folder / "frozen_reader.pt"
    winner = torch.load(best_file, weights_only=True, map_location="cpu")
    model.load_state_dict(winner["encoder"])
    head.load_state_dict(winner["head"])
    save_pt(state_path, winner)
    # Save predictions before opening the target-label object.
    target_logits = predict_all(model, head, stack(data / "eval_ct.npy"))
    atomic(folder / "target_logits.npy", lambda f: np.save(f, target_logits.numpy()))
    labels = validate_known(np.load(data / "eval_label.npy"))
    targets = masked_metrics(target_logits, labels, manifest["eval"])
    return dict(steps=steps, training_seconds=elapsed, heldout_donors=winner["donor"], donor_selected_step=winner["step"],
                adaptation_crops={name: len(g) for name, g in zip(donor_names, groups)}, targets=targets, trace=trace, trainable_encoder=sum(p.numel() for p in encoder_params),
                weights_sha256=digest(state_path), predictions_sha256=digest(folder / "target_logits.npy"))



def slab_files(data):
    slabs = sorted((data / "overnight_compact/outpaint_slabs").glob("*.npz"))
    if len(slabs) != 32 or {p.stem for p in slabs} & {"PHerc0841", "PHerc1447", "PHerc1451"}:
        raise ValueError("Expected 32 cached expanded-slab groups, excluding target objects")
    return slabs


def fingerprint(args, condition, seed, method):
    data = args.data
    inputs = [data / p for p in ("manifest.json", "seen_scroll_data/data.json", "train_ct.npy",
                                 "train_label.npy", "eval_ct.npy")]
    if condition.encoder in ("both", "neither"):
        inputs.append(data / "overnight_compact/checkpoints" / condition.encoder / f"outpaint_{seed}_ssl.pt")
    if condition.ssl_steps:
        inputs += [data / p for p in ("ssl_ct.npy", "surface_val_ct.npy", "surface_val_coords.json")]
        slots = ("target0841", "target1447") if condition.encoder.removeprefix("fresh_") == "both" else ("reference0841", "reference1447")
        inputs += [data / "seen_scroll_data" / (name + ".npy") for name in slots]
        if condition.expanded:
            inputs += slab_files(data)
    return dict(job=args.job, condition=json.loads(json.dumps(asdict(condition))), seed=seed, objective=method,
                pilot_steps=args.pilot_steps, nominal_steps=args.steps, batch=BATCH,
                data_sha256={str(p.relative_to(data)): digest(p) for p in inputs},
                worker_sha256=digest(Path(__file__)))


def run(args):
    condition, seed, method, reference = JOBS[args.job]
    folder = args.out / "jobs" / f"{args.job:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(args, condition, seed, method)
    result = folder / "result.json"
    if result.exists():
        saved = load_json(result)
        if saved["identity"] != identity:
            raise ValueError(f"Result does not match requested job {args.job}")
        print("Already complete", result, flush=True)
        return
    data = args.data
    manifest, split = [load_json(data / p) for p in ("manifest.json", "seen_scroll_data/data.json")]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.cuda.get_device_name()
    tick = time.monotonic()
    model, starting = init_models(condition, seed, data)
    exposure = extend_ssl(model, starting, condition, seed, data, manifest, args, identity, folder)
    del starting
    metrics = adapt(model, condition, seed, method, data, manifest, split, args, identity, folder)
    write_json(result, dict(identity=identity, host=socket.gethostname(), device=device,
              wall_seconds=time.monotonic() - tick, pretraining=exposure, reference_job=reference, **metrics))
    (folder / "adapt_resume.pt").unlink(missing_ok=True)
    (folder / "best_donor.pt").unlink(missing_ok=True)
    print("complete", result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job", type=int)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--steps", type=int)
    cli.add_argument("--pilot-steps", type=int)
    cli.add_argument("--list", action="store_true")
    args = cli.parse_args()
    if args.list:
        print(json.dumps([dict(job=i, **asdict(c), seed=seed, objective=method, reference_job=ref)
                          for i, (c, seed, method, ref) in enumerate(JOBS)], indent=2))
        raise SystemExit(0)
    if args.job is None or not 0 <= args.job < len(JOBS) or not args.out:
        cli.error(f"Use --job 0..{len(JOBS)-1} and --out DIRECTORY")
    if (args.steps is not None and args.steps <= 0) or (args.pilot_steps is not None and args.pilot_steps <= 0):
        cli.error("Training step counts must be positive")
    run(args)
