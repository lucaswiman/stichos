"""Frozen ViT transfer to the prelocked exposed-fragment infrared benchmark."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fragment_ir as fragment
from transformer_model import VolumeTransformer
from transformer_transfer import InkHead, ink_logits


OUT = fragment.OUT
REPORT = OUT / "transformer_fragment.md"
VARIANTS = {
    (8, 8, 8): (OUT / "transformer_run", ("scratch", "cube", "outpaint")),
    (4, 8, 8): (OUT / "transformer_thin_run", ("scratch", "outpaint")),
}
SEEDS = (0, 1, 2)


def data():
    needed = [*(fragment.CACHE / f"layer{n:02d}.npy" for n in fragment.LAYERS),
              *(fragment.CACHE / f"{name}.png" for name in ("mask", "inklabels", "ir"))]
    missing = [p.name for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing locked fragment cache files: {', '.join(missing)}")
    ct = fragment.patchify(np.stack([fragment.layer(n) for n in fragment.LAYERS], axis=-1))
    x = torch.from_numpy(ct).permute(0, 3, 1, 2)[:, None]
    valid = fragment.patchify(fragment.ref("mask")) == 255
    label = fragment.patchify(fragment.ref("inklabels")) > 127.5
    ir = -fragment.patchify(fragment.ref("ir"))
    ids = [i for i in range(len(ct)) if i % fragment.N < fragment.N - 1
           and np.any(valid[i, 32:96, 32:96] & valid[i + 1, 32:96, 32:96])]
    next_ids = np.add(ids, 1)
    optic, _, mask, truth = fragment.evaluate(ir, label, valid, ids, next_ids)
    grid = [(i // fragment.N, (i % fragment.N) // 3) for i in ids]
    groups = sorted(set(grid))
    blocks = [groups.index(b) for b in grid]
    weights = np.random.default_rng(20261120).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=500)
    locked = json.loads((OUT / "fragment_ir.json").read_text())
    if (ids != locked["ids"] or int(mask.sum()) != locked["n"] or len(groups) != locked["blocks"]
            or any(abs(optic[k] - locked["ir"][k]) > 1e-10 for k in optic)):
        raise ValueError("Fragment data differ from the original locked optical benchmark")
    support = dict(crops=len(ids), pixels=int(mask.sum()), blocks=len(groups),
                   prevalence=float(truth[mask].mean()), infrared=optic)
    return x, label, valid, ids, next_ids, blocks, weights, support


def checkpoints(budget):
    result = {}
    for patch_shape, (folder, arms) in VARIANTS.items():
        protocol = json.loads((folder / "protocol.json").read_text())
        if tuple(protocol["patch_shape"]) != patch_shape:
            raise ValueError(f"Checkpoint architecture differs from protocol in {folder.name}")

        def files(arm):
            return [folder / f"{arm}_{seed}_{budget}_tune.pt" for seed in SEEDS]

        selected = arms if budget == "full" else ("scratch", "outpaint")
        result[patch_shape] = {arm: files(arm) for arm in selected}
        matched = files("matched")
        if budget == "full" and all(p.is_file() for p in matched):
            result[patch_shape]["matched"] = matched
    missing = [str(p) for arms in result.values() for paths in arms.values()
               for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {budget} donor checkpoints: " + ", ".join(missing))
    return result


@torch.inference_mode()
def predict(path, patch_shape, x, batch, device):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    encoder = VolumeTransformer(patch_shape).to(device).eval()
    head = InkHead(patch_shape).to(device).eval()
    encoder.load_state_dict(ck["encoder"])
    head.load_state_dict(ck["head"])
    encoder.requires_grad_(False)
    head.requires_grad_(False)
    primary, reversed_ = [], []
    for slab in x.split(batch):
        slab = slab.to(device)
        primary.append(ink_logits(encoder, head, slab).cpu().numpy())
        reversed_.append(ink_logits(encoder, head, slab.flip(2)).cpu().numpy())
    return np.concatenate(primary), np.concatenate(reversed_)


def evaluate(models, locked, batch, device):
    x, labels, valid, ids, next_ids, blocks, weights, _ = locked
    results, draws = {}, {}
    for shape, arms in models.items():
        branch, draw = results[shape], draws[shape] = {}, {}
        for arm, paths in arms.items():
            record = branch[arm] = {"seeds": []}
            aligned_boot, shifted_boot, reversed_boot, reversed_shifted_boot = [], [], [], []
            for seed, path in zip(SEEDS, paths):
                aligned, reverse = predict(path, shape, x, batch, device)
                if aligned.shape != labels.shape or reverse.shape != labels.shape:
                    raise ValueError(f"Unexpected patch prediction dimensions at {path}")
                if not np.isfinite(aligned).all() or not np.isfinite(reverse).all():
                    raise ValueError(f"Nonfinite optical prediction at {path}")
                metrics, score, mask, truth = fragment.evaluate(aligned, labels, valid, ids, next_ids)
                swapped, reverse_score, _, _ = fragment.evaluate(reverse, labels, valid, ids, next_ids)
                record["seeds"].append(metrics | dict(reversed_ap=swapped["ap"],
                                                        reversed_shifted_ap=swapped["shifted_ap"]))
                aligned_boot.append(fragment.boot(score, truth, mask, blocks, weights))
                shifted = aligned[next_ids, 32:96, 32:96]
                shifted_boot.append(fragment.boot(shifted, truth, mask, blocks, weights))
                reversed_boot.append(fragment.boot(reverse_score, truth, mask, blocks, weights))
                reverse_shifted = reverse[next_ids, 32:96, 32:96]
                reversed_shifted_boot.append(fragment.boot(reverse_shifted, truth, mask, blocks, weights))
                print("Optical", shape, arm, seed, round(metrics["ap"], 4), flush=True)
            draw[arm] = np.mean(aligned_boot, axis=0)
            record["shift_interval"] = np.nanquantile(
                draw[arm] - np.mean(shifted_boot, axis=0), [.025, .975]).tolist()
            record["reverse_shift_interval"] = np.nanquantile(
                np.mean(reversed_boot, axis=0) - np.mean(reversed_shifted_boot, axis=0), [.025, .975]).tolist()
            for key in record["seeds"][0]:
                record[key] = float(np.mean([seed[key] for seed in record["seeds"]]))
            record["scratch_interval"] = np.nanquantile(draw[arm] - draw["scratch"], [.025, .975]).tolist()
    cubic, thin = VARIANTS
    direct = results[thin]["outpaint"]["ap"] - results[cubic]["outpaint"]["ap"]
    ci = np.nanquantile(draws[thin]["outpaint"] - draws[cubic]["outpaint"], [.025, .975]).tolist()
    return results, (direct, ci)


def delta(value, bounds):
    return f"{value:+.4f} [{bounds[0]:+.4f}, {bounds[1]:+.4f}]"


def render(experiments, support):
    ir = support["infrared"]
    budgets = {"low": "Low donor budget", "full": "Full donor budget"}
    lines = [
        "# Frozen transformer transfer to an exposed fragment",
        "",
        f"The PHerc. Paris 2 Fr 47 optical benchmark uses {support['crops']} fixed aligned patch pairs, "
        f"{support['blocks']} spatial blocks and {support['pixels']:,} jointly material-masked model-grid "
        f"pixels. Ink prevalence is {support['prevalence']:.3f}. Infrared darkness scored AP "
        f"{ir['ap']:.3f} at the registered coordinates and {ir['shifted_ap']:.3f} after a 1.24 mm "
        "lateral displacement. This registration check uses the photograph from which the ink labels were drawn.",
        "",
        "Each arm uses three fixed seeds. We evaluated 16 observed CT planes in the prelocked public "
        "file order, then reversed the input planes in a separate sensitivity check. The depth sign "
        "relative to the rolled-scroll donor meshes is unverified. CT and the infrared ink reference "
        "come from distinct sensing modalities.",
    ]
    for budget, (results, comparison) in experiments.items():
        lines.extend([
            "", f"## {budgets[budget]}", "",
            "| Token shape | Arm | Seed 0 AP | Seed 1 AP | Seed 2 AP | Aligned AP | AUROC | Shifted AP | Aligned − shifted [95%] | Aligned − own scratch [95%] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for shape, rows in results.items():
            shape_text = "×".join(map(str, shape))
            for arm, record in rows.items():
                aps = [r["ap"] for r in record["seeds"]]
                fields = [*(f"{n:.4f}" for n in aps),
                          *(f"{record[k]:.4f}" for k in ("ap", "auc", "shifted_ap")),
                          delta(record["ap"] - record["shifted_ap"], record["shift_interval"]),
                          delta(record["ap"] - rows["scratch"]["ap"], record["scratch_interval"])
                          if arm != "scratch" else "—"]
                lines.append("| " + " | ".join((shape_text, arm, *fields)) + " |")
        lines.extend([
            "",
            f"At equal supervised update count, thin-minus-cubic outpaint AP was {delta(*comparison)}.",
        ])
    lines.extend([
        "",
        "## Reversed-order sensitivity",
        "",
        "The primary evaluation retains the prelocked public plane order. The reversed-order "
        "comparison below uses the same paired spatial blocks and lateral displacement.",
        "",
        "| Donor budget | Token shape | Arm | Reversed aligned AP | Reversed displaced AP | Difference [95%] |",
        "|---|---|---|---:|---:|---|",
    ])
    for budget, (results, _) in experiments.items():
        for shape, rows in results.items():
            shape_text = "×".join(map(str, shape))
            for arm, record in rows.items():
                aligned, shifted = record["reversed_ap"], record["reversed_shifted_ap"]
                effect = delta(aligned - shifted, record["reverse_shift_interval"])
                lines.append(f"| {budget} | {shape_text} | {arm} | {aligned:.4f} | {shifted:.4f} | {effect} |")
    lines.extend([
        "",
        "The thinner tokens increase attention compute. Intervals use the same 500 spatial block "
        "resamples within this one exposed fragment and average the fixed seeds.",
        "",
        "The benchmark covers an exposed sheet at 9.72 µm after resampling. It measures transfer to "
        "a physically distinct specimen and registration to optical ink in this area. "
        "[Locked fragment protocol](fragment_protocol.md) · "
        "[EduceLab-Scrolls methods](https://arxiv.org/html/2304.02084)",
    ])
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = cli.parse_args()
    if args.batch <= 0:
        raise ValueError("Batch size must be positive")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    locked = data()
    device = torch.device(args.device)
    results = {}
    for budget in ("low", "full"):
        print(f"Optical {budget} donor budget", flush=True)
        results[budget] = evaluate(checkpoints(budget), locked, args.batch, device)
    REPORT.write_text(render(results, locked[-1]))
    print(REPORT)


if __name__ == "__main__":
    main()
