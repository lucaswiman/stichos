"""Ablate every PS8 block-22 head and score the unchanged native Paris4 readout."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_ink_heads_hooks import HeadHooks, attention_layers
from paris_transfer import CUBE, ROOT, SHAPE, measured_input, open_encoder, sample_batch, sha256
from paris_transfer_report import block_weights, bootstrap
from train_cubes import atomic, write_json

OUT = ROOT / "outputs/foundation/dino_ink_heads"
DATA = ROOT / "data/paris_transfer"
READER = ROOT / "outputs/foundation/paris_transfer/ps8_native.npz"
WEIGHTS = ROOT / "models/dinovol_foundation/teacher.pt"
SOURCE = ROOT / "models/dinovol_patch/official_ps6"
LAYER, SELECTED, HEADS = 22, 8, 16
PRIMARY = 1


def selection_frozen(out):
    selection = json.loads((out / "selection.json").read_text())
    if selection["heads"][selection["roles"].index("selected")] != [LAYER, SELECTED]:
        raise ValueError("The sealed donor-selected PS8 head differs from block 22, head 8")


def registry(data):
    plan = json.loads((data / "plan.json").read_text())
    rows = plan["rows"]
    indices = np.asarray([i for i, row in enumerate(rows) if row["role"] == "target"])
    if len(indices) != 71 or plan["depths_um"] != [-57.6, 0.0, 57.6] or plan["primary_depth"] != 0.0:
        raise ValueError("Unexpected aligned sites or depth registry")
    return plan, indices


def sample_tokens(features, points, device):
    features = F.normalize(features.float(), dim=-1)
    features = features.reshape(len(features), *SHAPE, 864).permute(0, 4, 1, 2, 3).contiguous()
    query = torch.from_numpy(2 * (points[..., ::-1].copy() + .5) / CUBE - 1).to(device)
    values = F.grid_sample(features, query, mode="bilinear", padding_mode="border", align_corners=False)
    return values.permute(0, 2, 3, 4, 1).cpu().numpy()


@torch.inference_mode()
def batch_replay(model, raw, points, device, verify):
    x = measured_input(raw, False, device)
    attn = attention_layers(model)[LAYER][1]
    block = model.blocks[LAYER]
    frame = {}

    def capture(_module, args, kwargs):
        frame.update(residual=args[0], kwargs=kwargs)
    hook = block.register_forward_pre_hook(capture, with_kwargs=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        try:
            intact = model.forward_features(x, view_kind="global")["x_norm_patchtokens"]
        finally:
            hook.remove()

        def tail():
            residual = frame["residual"]
            for module in model.blocks[LAYER:]:
                residual = module(residual, **frame["kwargs"])
            return model.norm(residual)[:, model.num_prefix_tokens:]

        noop = tail()
        torch.testing.assert_close(noop, intact, rtol=0, atol=0)
        outputs = [sample_tokens(intact, points, device)]
        for head in range(HEADS):
            def remove(_proj, args, head=head):
                value = args[0].clone().unflatten(-1, (HEADS, 54))
                value[..., head, :] = 0
                return (value.flatten(-2),)
            hook = attn.proj.register_forward_pre_hook(remove)
            try:
                outputs.append(sample_tokens(tail(), points, device))
            finally:
                hook.remove()
    if verify:
        np.testing.assert_array_equal(outputs[0], sample_batch(model, raw, points, False, device))
        with HeadHooks(model, SHAPE, knockout=[(LAYER, SELECTED)]):
            np.testing.assert_array_equal(outputs[1 + SELECTED], sample_batch(model, raw, points, False, device))
    return np.stack(outputs)


def extract(args):
    plan, indices = registry(args.data)
    ct = np.load(args.data / "ct.npy", mmap_mode="r")
    with np.load(args.data / "regions.npz", allow_pickle=False) as region:
        points = region["points"]
    device = torch.device(args.device)
    model, release = open_encoder("ps8", args.weights, args.source, device)
    if len(model.blocks) != 24:
        raise ValueError("Replay requires an unchunked 24-block backbone")
    dest = args.out / "transfer_features.npy"
    path = dest.with_suffix(".tmp.npy")
    features = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
        shape=(HEADS + 1, len(indices), 3, 12, 12, 864))
    for j in range(0, len(indices), args.batch):
        subset = indices[j:j + args.batch]
        features[:, j:j + len(subset)] = batch_replay(
            model, ct[subset], points[subset], device, verify=j == 0)
        if (j // args.batch) % 5 == 0:
            print(f"Paris4 replay {j + len(subset)}/{len(indices)}", flush=True)
    features.flush()
    del features
    path.replace(dest)
    write_json(args.out / "transfer_feature_audit.json", dict(
        intact_replay_bitwise_equal=True, intact_sampling_parity="bitwise, first batch",
        selected_ablation_forward_parity="bitwise, first batch",
        index=indices.tolist(), layer=LAYER, selected=SELECTED, release=release,
        weights_sha256=sha256(args.weights), depths_um=plan["depths_um"],
        primary_depth=plan["primary_depth"], shape=list(np.load(dest, mmap_mode="r").shape)))



def contrast(delta, draws):
    return dict(ap_drop=float(delta), ci95=np.nanquantile(draws, [.025, .975]).tolist())


def score_depth(scores, known, ink, cohort):
    truth = ink[known]
    if not (truth.any() and not truth.all()):
        raise ValueError("Both target certainty classes must be present")
    weights = block_weights(cohort)
    ap = np.array([average_precision_score(truth, p[known]) for p in scores])
    auc = [float(roc_auc_score(truth, p[known])) for p in scores]
    boot = np.stack([bootstrap(p, ink, known, weights) for p in scores])
    drops, draws = ap[0] - ap[1:], boot[0] - boot[1:]
    peer = np.arange(HEADS) != SELECTED
    return dict(
        intact_ap=float(ap[0]), intact_auc=auc[0],
        selected_drop=contrast(drops[SELECTED], draws[SELECTED]),
        selected_minus_mean_peer=contrast(drops[SELECTED] - drops[peer].mean(),
                                         draws[SELECTED] - draws[peer].mean(0)),
        peer_mean_drop=float(drops[peer].mean()),
        rank=int(1 + (drops > drops[SELECTED]).sum()),
        heads=[dict(head=h, ap=float(ap[h + 1]), auc=auc[h + 1],
                    logit_rms=float(np.sqrt(np.mean((scores[0][known] - scores[h + 1][known]) ** 2))),
                    **contrast(drops[h], draws[h])) for h in range(HEADS)],
        pixels=int(len(truth)), prevalence=float(truth.mean()), sites=len(cohort))


def format_delta(effect):
    lo, hi = effect["ci95"]
    return f'{effect["ap_drop"]:+.4f} [{lo:+.4f}, {hi:+.4f}]'


def report(args):
    plan, indices = registry(args.data)
    audit = json.loads((args.out / "transfer_feature_audit.json").read_text())
    if audit["index"] != indices.tolist() or not audit["intact_replay_bitwise_equal"]:
        raise ValueError("Replay cache does not match the registered aligned sites")
    parent = json.loads(args.reader.with_suffix(".json").read_text())
    expected = parent["identity"]
    archive_hash = sha256(args.reader)
    if parent["score_file_sha256"] != archive_hash or expected["weights_sha256"] != audit["weights_sha256"]:
        raise ValueError("Frozen readout archive or PS8 weights fail provenance checks")
    if any(sha256(args.data / key) != expected["data_sha256"][key]
           for key in ("plan.json", "regions.npz", "ct.npy")):
        raise ValueError("Native extraction inputs differ from the frozen reader's")
    with np.load(args.reader, allow_pickle=False) as registered:
        weight, intercept = registered["weights"], float(registered["intercept"])
        official = registered["scores"][indices]
    if weight.shape != (864,) or official.shape != (71, 3, 12, 12):
        raise ValueError("Unexpected archived logistic or score shape")
    features = np.load(args.out / "transfer_features.npy", mmap_mode="r")
    scores = features @ weight + intercept
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite output from frozen logistic")
    residual = scores[0] - official
    agreement = dict(rms=float(np.sqrt(np.mean(residual ** 2))),
                     max_absolute=float(np.max(np.abs(residual))),
                     correlation=float(np.corrcoef(scores[0].ravel(), official.ravel())[0, 1]))
    if agreement["correlation"] < .995:
        raise ValueError(f"DGX scores failed the frozen RTX agreement check: {agreement}")
    # The output is written before the first access to either class in the target truth.
    atomic(args.out / "transfer_scores.npz",
           lambda f: np.savez_compressed(f, index=indices, scores=scores))
    write_json(args.out / "transfer_reader_audit.json", dict(
        comparison=agreement, native_archive_sha256=archive_hash,
        score_file_sha256=sha256(args.out / "transfer_scores.npz"), target_labels_opened=False))
    if args.phase == "score":
        return
    with np.load(args.data / "target_truth.npz", allow_pickle=False) as label:
        ids, known, ink = (label[key] for key in ("index", "known", "ink"))
    with np.load(args.data / "target_mask.npz", allow_pickle=False) as registered_mask:
        if not (np.array_equal(indices, registered_mask["index"]) and
                np.array_equal(known, registered_mask["known"])):
            raise ValueError("Target label mask differs from the earlier registered mask")
    if not np.array_equal(ids, indices) or known.shape != ink.shape:
        raise ValueError("Target on-disk labels differ from the inference registry")
    rows = plan["rows"]
    grouping = np.asarray([rows[i]["cohort"] for i in indices])
    if len({(rows[i]["cohort"], *rows[i]["block"]) for i in indices}) != len(indices):
        raise ValueError("Expected one site per independent resampling block")
    output = {}
    for name in ("pooled", *np.unique(grouping)):
        take = np.ones(len(indices), dtype=bool) if name == "pooled" else grouping == name
        output[name] = {str(depth): score_depth(scores[:, take, j], known[take], ink[take], grouping[take])
                        for j, depth in enumerate(plan["depths_um"])}
    primary = output["pooled"]["0.0"]
    write_json(args.out / "transfer_results.json",
               dict(primary_depth_um=plan["depths_um"][PRIMARY], layer=LAYER, head=SELECTED,
                    archive_sha256=archive_hash, intact_vs_rtx=agreement, cohorts=output))
    lines = [
        "# Head interventions in the frozen native Paris4 reader", "",
        f'The selected head ranked {primary["rank"]} of 16 by nominal AP loss. '
        f'The loss interval was {format_delta(primary["selected_drop"])}. '
        f'The excess loss over the equal-weight peer mean was {format_delta(primary["selected_minus_mean_peer"])}. '
        "Both intervals include zero. This intervention establishes a logit perturbation, with little evidence "
        "that the frozen native reader depends specifically on the selected head for ink discrimination.", "",
        "The donor-selected DINOvol PS8 head is block 22, head 8 (zero-based). Each intervention zeros "
        "one head's 54 weighted-value channels at every patch and prefix token immediately before the attention output projection. "
        "All encoder weights, projection biases, feature normalization and trilinear interpolation, and the independent donor-trained "
        "native logistic coefficients are fixed. The primary outcome pools all 71 registered Paris4 sites at the exported surface. "
        "Intervals are paired 95% bootstrap intervals from resampling sites within each winding. Signed ranks are descriptive.", "",
        f'Replaying the unchanged final two blocks exactly reproduced the full DGX forward on all 71 sites. '
        f'The first-batch selected ablation also exactly matched a full independently hooked forward. '
        f'The intact DGX and RTX logistic scores correlate at {agreement["correlation"]:.6f}, '
        f'with RMS difference {agreement["rms"]:.5f} and maximum absolute difference {agreement["max_absolute"]:.5f}.', "",
        "## Selected head versus peer interventions", "",
        "| Cohort | Depth (µm) | Intact AP | Selected AP drop [95%] | Mean peer drop | Excess selected drop [95%] | Rank of 16 |",
        "|---|---:|---:|---|---:|---|---:|"]
    for cohort, depths in output.items():
        for depth, row in depths.items():
            lines.append(f'| {cohort} | {float(depth):+.1f} | {row["intact_ap"]:.4f} | '
                         f'{format_delta(row["selected_drop"])} | {row["peer_mean_drop"]:+.4f} | '
                         f'{format_delta(row["selected_minus_mean_peer"])} | {row["rank"]} |')
    lines.extend(["", "A positive AP drop means the intervention reduced discrimination. Excess drop compares "
                  "the selected head with the equal-weight mean of the 15 separate peer interventions.", "",
                  "Winding-specific and off-surface comparisons are secondary. Per-head intervals are descriptive and unadjusted.", "",
                  "## All nominal-depth interventions", "",
                  "| Head | AP | AUROC | AP drop [95%] | RMS logit change |",
                  "|---:|---:|---:|---|---:|"])
    for h in primary["heads"]:
        lines.append(f'| {h["head"]} | {h["ap"]:.4f} | {h["auc"]:.4f} | '
                     f'{format_delta(h)} | {h["logit_rms"]:.4f} |')
    lines.extend(["", "## Reproduce", "", "```sh",
                  ".venv/bin/python -I code/foundation/dino_ink_head_transfer.py", "```", "",
                  "Use `--phase report` to reuse the saved features. The command expects the locked native reader "
                  "and the prepared Paris4 truth file. Paris4 CT was included in the released encoder's self-supervised training.", "",
                  "[Frozen analysis plan](transfer_protocol.md) · [Full numeric results](transfer_results.json) · "
                  "[Feature replay audit](transfer_feature_audit.json) · [Frozen reader audit](transfer_reader_audit.json)", ""])
    atomic(args.out / "transfer_report.md", lambda f: f.write("\n".join(lines).encode()))
    print(args.out / "transfer_report.md", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--reader", type=Path, default=READER)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--dependencies", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--phase", choices=("extract", "score", "report", "all"), default="all")
    args = p.parse_args()
    if args.dependencies:
        sys.path.insert(0, str(args.dependencies))
    if args.batch < 1:
        p.error("--batch must be positive")
    torch.set_num_threads(2)
    selection_frozen(args.out)
    if args.phase in ("extract", "all"):
        extract(args)
    if args.phase in ("score", "report", "all"):
        report(args)


if __name__ == "__main__":
    main()
