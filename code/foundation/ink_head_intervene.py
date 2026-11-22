"""Causal attention-head tests in the fixed donor-trained ink reader."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_surface import bootstrap_ap
from seen_scroll import as_stacks, digest, locked_json
from train_cubes import OUT, write_json
from transformer_model import DEPTH, HEADS, VolumeTransformer
from transformer_transfer import BATCH, CORE, InkHead, ink_logits


ARM_SEEDS = [(arm, seed) for arm in ("both", "random") for seed in range(3)]
FOLDER = OUT / "ink_heads"


def load_reader(arm, seed):
    path = OUT / "seen_scroll_run" / arm / f"head_{seed}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model, readout = VolumeTransformer(), InkHead()
    model.load_state_dict(state["encoder"])
    readout.load_state_dict(state["head"])
    return model.cuda().eval(), readout.cuda().eval()


def donor_means(model, readout, ct, forward=ink_logits):
    totals = [None] * DEPTH
    def accumulate(layer, x):
        total = x.float().sum(0)
        totals[layer] = total if totals[layer] is None else totals[layer] + total
    with ExitStack() as stack:
        for layer, block in enumerate(model.blocks):
            stack.enter_context(block.project.register_forward_pre_hook(
                lambda module, args, layer=layer: accumulate(layer, args[0])))
        for batch in ct.split(BATCH):
            forward(model, readout, batch)
    return [(total / len(ct)).reshape(512, HEADS, -1) for total in totals]


def cache_inputs(model, readout, ct, forward=ink_logits):
    # Clean residuals allow each intervention to start at its earliest changed block.
    layers = [[] for _ in model.blocks]
    logits = []
    with ExitStack() as stack:
        for layer, block in enumerate(model.blocks):
            stack.enter_context(block.register_forward_pre_hook(
                lambda module, args, layer=layer: layers[layer].append(args[0])))
        for batch in ct.split(BATCH):
            logits.append(forward(model, readout, batch)[:, CORE, CORE].cpu())
    return layers, torch.cat(logits).numpy()


def replace_heads(values, heads, mode, mean):
    b, n, width = values.shape
    view = values.reshape(b, n, HEADS, width // HEADS)
    updated = view.clone()
    if mode == "mean":
        updated[:, :, heads] = mean[None, :, heads].to(values.dtype)
    elif mode == "shift":
        original = view[:, :, heads].reshape(b, 2, 16, 16, len(heads), -1)
        updated[:, :, heads] = original.roll(2, dims=3).reshape(b, n, len(heads), -1)
    else:
        raise ValueError(mode)
    return updated.reshape_as(values)


def predict(model, readout, layers, means, selected, mode, use_bfloat=True):
    grouped = defaultdict(list)
    for layer, head in selected:
        grouped[layer].append(head)
    first = min(grouped)
    outputs = []
    with ExitStack() as stack, torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat):
        for layer, heads in grouped.items():
            def hook(module, args, heads=heads, mean=means[layer]):
                return (replace_heads(args[0], heads, mode, mean),)
            stack.enter_context(model.blocks[layer].project.register_forward_pre_hook(hook))
        for x in layers[first]:
            for block in list(model.blocks)[first:]:
                x = block(x)
            outputs.append(readout(model.norm(x))[:, CORE, CORE].float().cpu())
    return torch.cat(outputs).numpy()


class MarkedObject:
    def __init__(self, rows, labels, obj):
        indices = [i for i, row in enumerate(rows) if row["object"] == obj]
        blocks = [(rows[i]["segment"], rows[i]["y"] // 1024, rows[i]["x"] // 1024) for i in indices]
        _, block = np.unique([str(k) for k in blocks], return_inverse=True)
        self.n_blocks = len(set(blocks))
        self.flat = np.concatenate([i * labels[0].size + np.flatnonzero(labels[i]) for i in indices])
        self.truth = labels.ravel()[self.flat] == 2
        self.blocks = np.repeat(block, [np.count_nonzero(labels[i]) for i in indices])
        self.weights = np.random.default_rng(1804).multinomial(
            self.n_blocks, np.full(self.n_blocks, 1 / self.n_blocks), size=500)

    def measure(self, scores, baseline, bootstrap):
        v = scores.ravel()[self.flat]
        original = baseline.ravel()[self.flat]
        # Every logit was cast from bf16. Sort its 16-bit codes and preserve every tie.
        if not np.isfinite(v).all() or (v.view(np.uint32) & 65535).any():
            raise ValueError("Expected finite bfloat16 scores converted to float32")
        bits = (v.view(np.uint32) >> 16).astype(np.uint16)
        bits[bits == 32768] = 0
        ordered = bits ^ np.where(bits & 32768, 65535, 32768).astype(np.uint16)
        active = np.bincount(ordered, minlength=65536) > 0
        bins = active.cumsum()[ordered] - 1
        n = int(active.sum())
        hist = np.bincount((self.blocks * n + bins) * 2 + self.truth,
                           minlength=self.n_blocks * n * 2).reshape(self.n_blocks, n, 2)
        neg, pos = hist.sum(0).T
        rev = pos[::-1]
        precision = rev.cumsum() / (neg[::-1] + rev).cumsum()
        change = (original - v).astype(np.float64)
        m = dict(ap=float(np.dot(precision, rev) / rev.sum()),
                 auc=float(np.dot(pos, neg.cumsum() - .5 * neg) / (neg.sum() * float(pos.sum()))),
                 contrast_loss=float(change[self.truth].mean() - change[~self.truth].mean()),
                 mean_abs_logit_change=float(np.abs(change).mean()),
                 prevalence=float(self.truth.mean()), blocks=self.n_blocks)
        return m, bootstrap_ap(hist, self.weights) if bootstrap else None


def objects(rows, labs):
    return {obj: MarkedObject(rows, labs, obj) for obj in sorted({r["object"] for r in rows})}


def controls(selection, seed):
    rng = np.random.default_rng(seed)
    controls = []
    layers = sorted({layer for layer, _ in selection})
    while len(controls) < 6:
        picks = []
        for layer in layers:
            excluded = {head for level, head in selection if level == layer}
            # When all three candidates are in one layer only one disjoint triple exists.
            pool = sorted(set(range(HEADS)) - excluded)
            picks.extend((layer, int(h)) for h in rng.choice(pool, len(excluded), replace=False))
        if sorted(picks) not in controls:
            controls.append(sorted(picks))
        if len(layers) == 1:
            break
    return controls


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["select", "test"])
    args = p.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((OUT / "manifest.json").read_text())
    split = json.loads((OUT / "seen_scroll_data/data.json").read_text())
    probe_path = FOLDER / "ranked_ids.json"
    probes = json.loads(probe_path.read_text())["seeds"]
    cal = split["calibration_indices"]
    fit = np.random.default_rng(901).choice(sorted(split["adapt_indices"]), 96, replace=False).tolist()
    train_ct = as_stacks(OUT / "train_ct.npy")
    mean_ct = train_ct[fit].cuda()
    if args.phase == "select":
        ct = train_ct[cal].cuda()
        rows = [manifest["train"][i] for i in cal]
        lab = np.load(OUT / "train_label.npy", mmap_mode="r")[cal, CORE, CORE]
    else:
        if not all((FOLDER / f"intervention_ids_{a}_{s}.json").is_file() for a, s in ARM_SEEDS):
            raise ValueError("Lock all six sets of donor-only candidates first")
        ct = as_stacks(OUT / "eval_ct.npy").cuda()
        rows = manifest["eval"]
        lab = np.load(OUT / "eval_label.npy", mmap_mode="r")[:, CORE, CORE]
    evaluators = objects(rows, lab)
    for arm, seed in ARM_SEEDS:
        target_path = FOLDER / f"intervention_test_{arm}_{seed}.json"
        lock_path = FOLDER / f"intervention_ids_{arm}_{seed}.json"
        boot_path = FOLDER / f"intervention_boot_{arm}_{seed}.npz"
        if lock_path.is_file():
            saved = json.loads(lock_path.read_text())
            weights = OUT / "seen_scroll_run" / arm / f"head_{seed}.pt"
            if saved["probe_rank_sha256"] != digest(probe_path) or saved["checkpoint_sha256"] != digest(weights):
                raise ValueError(f"Donor ranking or encoder changed since {lock_path}")
            if args.phase == "select":
                continue
            if target_path.is_file() and boot_path.is_file():
                if json.loads(target_path.read_text())["ids_sha256"] != digest(lock_path):
                    raise ValueError(f"Target results do not match the donor lock at {lock_path}")
                continue
        model, readout = load_reader(arm, seed)
        means = donor_means(model, readout, mean_ct)
        layers, baseline = cache_inputs(model, readout, ct)
        selected = {}
        if args.phase == "select":
            base = {obj: ev.measure(baseline, baseline, False)[0]["ap"] for obj, ev in evaluators.items()}
            tested = []
            for l in range(DEPTH):
                for h in range(HEADS):
                    scores = predict(model, readout, layers, means, [(l, h)], "mean")
                    drops = {obj: base[obj] - ev.measure(scores, baseline, False)[0]["ap"]
                             for obj, ev in evaluators.items()}
                    tested.append(dict(layer=l, head=h, ap_drop=drops, macro=float(np.mean(list(drops.values())))))
            tested.sort(key=lambda row: -row["macro"])
            for i, (key, candidates) in enumerate([
                ("probe", next(r for r in probes if r["seed"] == seed)[arm]),
                ("causal", tested)]):
                triples = [(r["layer"], r["head"]) for r in candidates[:3]]
                selected[key] = dict(heads=triples, controls=controls(triples, 1104 + seed * 3 + i))
            locked_json(lock_path, json.loads(json.dumps(dict(
                arm=arm, seed=seed, donor_mean_ids=fit, unmodified_donor_ap=base, ranked=tested,
                selections=selected, probe_rank_sha256=digest(probe_path),
                checkpoint_sha256=digest(OUT / "seen_scroll_run" / arm / f"head_{seed}.pt")))))
        else:
            plan = json.loads(lock_path.read_text())
            prior = np.load(OUT / "seen_scroll_run" / arm / f"head_{seed}_logits.npy")
            max_error = float(np.max(np.abs(baseline - prior)))
            if max_error > .08 or not np.isfinite(baseline).all():
                raise ValueError(f"Replay disagrees with archived reader: {max_error}")
            metrics, boot = {}, {}
            def record(name, scores):
                metrics[name] = {}
                for obj, ev in evaluators.items():
                    metrics[name][obj], boot[name + "_" + obj] = ev.measure(scores, baseline, True)
            record("baseline", baseline)
            for key, selection in plan["selections"].items():
                heads = selection["heads"]
                record(key + "_one", predict(model, readout, layers, means, heads[:1], "mean"))
                for mode in ("mean", "shift"):
                    for name, picks in [("three", heads), *[(f"control{i}", group)
                                       for i, group in enumerate(selection["controls"])]]:
                        record(f"{key}_{mode}_{name}", predict(model, readout, layers, means, picks, mode))
            np.savez_compressed(boot_path, **boot)
            write_json(target_path, dict(arm=arm, seed=seed, archived_logits_max_abs_error=max_error,
                       ids_sha256=digest(lock_path), metrics=metrics))
        print(args.phase, arm, seed, "complete", flush=True)
        del layers, model, readout, means


if __name__ == "__main__":
    with torch.inference_mode():
        run()
