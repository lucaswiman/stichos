"""Blind CPU evaluation of joint-pretrained transformers on the locked fragment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_surface import bootstrap_ap
from train_cubes import atomic, write_json
from transformer_hierarchy import NestedVolumeTransformer
from transformer_model import VolumeTransformer
from transformer_transfer import InkHead, ink_logits

OUT = Path(__file__).resolve().parents[2] / "outputs/foundation"
FAMILIES = ("plain", "nested")
ARMS = ("scratch", "joint")
BUDGETS = ("low", "full")
SEEDS = (0, 1, 2)
CORE = slice(32, 96)
CACHE_STATE = None


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def bootstrap(scores, label, mask, block, weights):
    """The locked fragment_ir rank-bin method using the shared AP reducer."""
    edges = np.unique(np.quantile(scores[mask], np.linspace(0, 1, 513)[1:-1]))
    hist = np.zeros((weights.shape[1], len(edges) + 1, 2), np.int64)
    for i, group in enumerate(block):
        bins = np.searchsorted(edges, scores[i][mask[i]])
        classes = label[i][mask[i]].astype(int)
        hist[group] += np.bincount(2 * bins + classes, minlength=2 * (len(edges) + 1)).reshape(-1, 2)
    return bootstrap_ap(hist, weights)


def stage(path):
    # Pillow and the release inputs are only needed by the established local loader.
    import transformer_fragment as fixed
    import fragment_ir as fragment

    x, label, valid, primary, following, blocks, weights, support = fixed.data()
    merged = np.unique(np.concatenate((primary, following)))
    primary_core = label[primary, CORE, CORE]
    mask = valid[primary, CORE, CORE] & valid[following, CORE, CORE]
    ir = -fragment.patchify(fragment.ref("ir"))
    optical = ir[primary, CORE, CORE]
    original = fragment.boot(optical, primary_core, mask, blocks, weights)
    packed = bootstrap(optical, primary_core, mask, blocks, weights)
    if not np.array_equal(original, packed, equal_nan=True) or not np.isfinite(packed).all():
        raise ValueError("The packed benchmark changed the original optical bootstrap")
    support = support | {
        "compact_contexts": int(len(merged)),
        "native_bands": list(fragment.BANDS),
        "public_planes": list(fragment.LAYERS),
        "original_ids": primary,
        "source_protocol_sha256": digest(OUT / "fragment_protocol.md"),
    }
    atomic(path, lambda f: np.savez_compressed(
        f, ct=x[merged.tolist()].contiguous().numpy(), label=primary_core, mask=mask,
        primary=np.searchsorted(merged, primary), shifted=np.searchsorted(merged, following),
        blocks=np.asarray(blocks), weights=weights, support=np.asarray(json.dumps(support)),
    ))
    print(f"Locked {support['crops']} optical pairs in {len(merged)} unique contexts, "
          f"{path.stat().st_size:,} bytes, sha256={digest(path)}", flush=True)


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        a = {key: data[key] for key in data.files}
    info = json.loads(str(a.pop("support")))
    if (info["crops"] != 49 or info["pixels"] != 193455 or info["blocks"] != 19 or
            a["mask"].sum() != info["pixels"] or a["ct"].shape[1:] != (1, 16, 128, 128) or
            a["weights"].shape != (500, 19) or
            abs(info["prevalence"] - a["label"][a["mask"]].mean()) > 1e-12):
        raise ValueError("Unexpected data in the compact locked optical benchmark")
    return a, info


def paths(root, task):
    family, arm, budget, seed = task
    base = root / f"joint_{family}_run" / f"{arm}_{seed}_{budget}_tune"
    return base.with_suffix(".pt"), base.with_suffix(".json")


def configure_worker(path, threads, batch):
    global CACHE_STATE
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    arrays, _ = load_cache(path)
    CACHE_STATE = arrays, torch.from_numpy(arrays["ct"]), batch


@torch.inference_mode()
def predict(path, family, cubes, batch):
    state = torch.load(path, weights_only=True, map_location="cpu")
    encoder = (NestedVolumeTransformer() if family == "nested" else VolumeTransformer()).eval()
    head = InkHead().eval()
    encoder.load_state_dict(state["encoder"], strict=True)
    head.load_state_dict(state["head"], strict=True)
    direct, reverse = [], []
    for chunk in cubes.split(batch):
        direct.append(ink_logits(encoder, head, chunk)[:, CORE, CORE].numpy())
        reverse.append(ink_logits(encoder, head, chunk.flip(2))[:, CORE, CORE].numpy())
    return np.concatenate(direct), np.concatenate(reverse)


def evaluate_checkpoints(task, checkpoint, metadata, result_path, input_hash, program_hash):
    family, arm, budget, seed = task
    identity = {"input_sha256": input_hash, "program_sha256": program_hash,
                "checkpoint_sha256": digest(checkpoint), "training_record_sha256": digest(metadata)}
    if result_path.is_file():
        known = json.loads(result_path.read_text())
        if known["identity"] == identity:
            return task, known
    tag = json.loads(metadata.read_text())
    if (tag["arm"], tag["seed"], tag["low"], tag["steps"], tag["batch"], tag["frozen"]) != (
            arm, seed, budget == "low", 400, 8, False):
        raise ValueError(f"Unexpected training protocol at {metadata}")
    if tuple(tag.get("patch_shape", (8, 8, 8))) != (8, 8, 8):
        raise ValueError(f"Unexpected parent-token shape at {metadata}")
    arrays, cubes, batch = CACHE_STATE
    start = time.monotonic()
    forward, backward = predict(checkpoint, family, cubes, batch)
    query = {
        "aligned": forward[arrays["primary"]],
        "shifted": forward[arrays["shifted"]],
        "reversed": backward[arrays["primary"]],
    }
    mask, truth, blocks, weights = (arrays[k] for k in ("mask", "label", "blocks", "weights"))
    label = truth[mask]
    stats, draws = {}, {}
    for key, values in query.items():
        scores = values[mask]
        if len(scores) != 193455 or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores for {checkpoint} ({key})")
        stats[key] = {"ap": float(average_precision_score(label, scores)),
                      "auc": float(roc_auc_score(label, scores))}
        draws[key] = bootstrap(values, truth, mask, blocks, weights).tolist()
    rec = dict(identity=identity, family=family, arm=arm, budget=budget, seed=seed,
               metrics=stats, draws=draws, seconds=time.monotonic() - start)
    write_json(result_path, rec)
    return task, rec


def summarize(entries, support, protocols, input_hash):
    fixed = ("aligned", "shifted", "reversed")
    groups = {}
    for budget in BUDGETS:
        for family in FAMILIES:
            for arm in ARMS:
                rows = [entries[family, arm, budget, seed] for seed in SEEDS]
                groups[family, arm, budget] = rows

    def difference(terms):
        # Use fixed seed and matched spatial weights before averaging across seeds.
        point, sim = [], []
        for i in range(len(SEEDS)):
            point.append(sum(k * groups[family, arm, budget][i]["metrics"][part]["ap"]
                             for family, arm, budget, part, k in terms))
            sim.append(sum(k * np.asarray(groups[family, arm, budget][i]["draws"][part])
                           for family, arm, budget, part, k in terms))
        return {"mean": float(np.mean(point)), "per_seed": point,
                "interval": np.nanquantile(np.mean(sim, axis=0), [.025, .975]).tolist()}

    result = {}
    for budget in BUDGETS:
        branch = result[budget] = {"models": {}, "comparisons": {}}
        for family in FAMILIES:
            arms = branch["models"][family] = {}
            for arm in ARMS:
                recordings = groups[family, arm, budget]
                means = {key: {m: float(np.mean([row["metrics"][key][m] for row in recordings]))
                               for m in ("ap", "auc")} for key in fixed}
                comparisons = {}
                for part in ("shifted", "reversed"):
                    comparisons["aligned_vs_" + part] = difference([
                        (family, arm, budget, "aligned", 1), (family, arm, budget, part, -1)])
                if arm == "joint":
                    comparisons["aligned_vs_own_scratch"] = difference([
                        (family, arm, budget, "aligned", 1), (family, "scratch", budget, "aligned", -1)])
                arms[arm] = dict(means=means, comparisons=comparisons, seeds=recordings)
        for arm in ARMS:
            branch["comparisons"]["nested_minus_plain_" + arm] = difference([
                ("nested", arm, budget, "aligned", 1), ("plain", arm, budget, "aligned", -1)])
        branch["comparisons"]["nested_pretraining_gain_minus_plain"] = difference([
            ("nested", "joint", budget, "aligned", 1), ("nested", "scratch", budget, "aligned", -1),
            ("plain", "joint", budget, "aligned", -1), ("plain", "scratch", budget, "aligned", 1)])
    return dict(fragment="PHerc. Paris 2 Fr 47", host="mcr.local", execution="CPU float32",
                input_sha256=input_hash, support=support, protocols=protocols, budgets=result)


def contrast(row):
    lo, hi = row["interval"]
    return f"{row['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def render(summary):
    support = summary["support"]
    ir = support["infrared"]
    lines = [
        "# Joint transformer optical transfer",
        "",
        f"The locked PHerc. Paris 2 Fr 47 benchmark covers {support['crops']} pairs in {support['blocks']} "
        f"spatial blocks and {support['pixels']:,} jointly material-masked pixels. Ink prevalence is "
        f"{support['prevalence']:.3f}. Infrared darkness reached AP {ir['ap']:.3f} aligned and "
        f"{ir['shifted_ap']:.3f} after the fixed 1.24 mm lateral shift. The labels were drawn from that photograph.",
        "",
        "The joint checkpoints alternate masked 3D cube completion and surface outpainting before donor ink fitting. "
        "Both families use 8³ parent tokens. The nested encoder mixes eight 4³ subtokens within each parent. "
        "Each model is compared with its own architecture-matched scratch at 400 supervised steps. "
        "Seeds 0–2 and both donor budgets were fixed before fragment scoring. Inference ran in float32 on the Intel CPU at mcr.local.",
        "",
        "The optical benchmark kept the 16 measured CT planes in public file order, with reversal as a sensitivity check. "
        "The CT-to-ink depth sign relative to the donor scrolls is unverified. This is one exposed papyrus specimen.",
        "",
    ]
    for budget in BUDGETS:
        title = "10% donor region budget" if budget == "low" else "100% donor region budget"
        report = summary["budgets"][budget]
        lines.extend([
            f"## {title}", "",
            "| Family | Fit | Seed APs | Aligned AP | AUROC | Shifted AP | Reversed AP | Aligned − shifted [95%] | Joint − own scratch [95%] |",
            "|---|---|---|---:|---:|---:|---:|---|---|",
        ])
        for family in FAMILIES:
            for arm in ARMS:
                rec = report["models"][family][arm]
                m = rec["means"]
                aps = " / ".join(f"{r['metrics']['aligned']['ap']:.4f}" for r in rec["seeds"])
                scratch = contrast(rec["comparisons"]["aligned_vs_own_scratch"]) if arm == "joint" else "—"
                lines.append(f"| {family} | {arm} | {aps} | {m['aligned']['ap']:.4f} | "
                             f"{m['aligned']['auc']:.4f} | {m['shifted']['ap']:.4f} | {m['reversed']['ap']:.4f} | "
                             f"{contrast(rec['comparisons']['aligned_vs_shifted'])} | {scratch} |")
        direct = report["comparisons"]["nested_minus_plain_joint"]
        adjusted = report["comparisons"]["nested_pretraining_gain_minus_plain"]
        lines.extend(["", f"Nested-minus-plain joint AP was {contrast(direct)}. "
                      f"The difference in gains over each family's scratch was {contrast(adjusted)}.", ""])
    lines.extend([
        "Intervals reuse the benchmark's 500 paired spatial-block resamples and average fixed seeds within draws. "
        "All alignments and controls use the same locked label and material mask.",
        "",
        "[Locked fragment protocol](fragment_protocol.md) · [Per-seed measurements and paired draws](joint_optical.json)",
        "",
    ])
    return "\n".join(lines)


def run(args):
    arrays, support = load_cache(args.cache)
    del arrays
    protocols = {family: json.loads((args.root / f"joint_{family}_run/protocol.json").read_text())
                 for family in FAMILIES}
    if any(proto["model"] != family or tuple(proto["global_patch"]) != (8, 8, 8) or
           proto["pretrain_steps"] != 3200 or proto["ink_steps"] != 400
           for family, proto in protocols.items()):
        raise ValueError("Joint checkpoint protocol differs from the requested experiment")
    for name in ("transformer_model.py", "transformer_hierarchy.py", "transformer_transfer.py"):
        implementation_hash = digest(Path(__file__).with_name(name))
        if any(implementation_hash != proto["code_sha256"][name] for proto in protocols.values()):
            raise ValueError(f"Optical runtime differs from the training implementation of {name}")
    input_hash = digest(args.cache)
    program_hash = digest(Path(__file__)) + ":" + protocols["plain"]["code_sha256"]["transformer_transfer.py"]
    tasks = [(family, arm, budget, seed) for seed in SEEDS for budget in BUDGETS
             for family in FAMILIES for arm in ARMS]
    interim = args.cache.parent / "joint_optical_cases"
    entries, active = {}, {}
    expires = time.monotonic() + args.wait_seconds
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"),
                             initializer=configure_worker,
                             initargs=(args.cache, args.threads, args.batch)) as pool:
        while tasks or active:
            pending = []
            for task in tasks:
                checkpoint, metadata = paths(args.root, task)
                if len(active) < args.workers and checkpoint.is_file() and metadata.is_file():
                    entry_file = interim / ("_".join(map(str, task)) + ".json")
                    f = pool.submit(evaluate_checkpoints, task, checkpoint, metadata, entry_file,
                                    input_hash, program_hash)
                    active[f] = task
                else:
                    pending.append(task)
            tasks = pending
            if active:
                done, _ = wait(active, timeout=3, return_when=FIRST_COMPLETED)
                for f in done:
                    name, record = f.result()
                    entries[name] = record
                    del active[f]
                    print(f"{len(entries)}/24", name, record["metrics"]["aligned"]["ap"], flush=True)
            elif tasks:
                if time.monotonic() >= expires:
                    raise FileNotFoundError(f"Timed out waiting for checkpoints {tasks}")
                time.sleep(4)
    summary = summarize(entries, support, protocols, input_hash)
    atomic(args.output / "joint_optical.md", lambda f: f.write(render(summary).encode()))
    write_json(args.output / "joint_optical.json", summary)
    print("Completed", args.output / "joint_optical.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "run"))
    p.add_argument("--cache", type=Path, default=Path("/tmp/scrollprize-data/joint_optical_input.npz"))
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--wait-seconds", type=int, default=2700)
    args = p.parse_args()
    if min(args.workers, args.threads, args.batch) <= 0:
        p.error("Worker, thread and batch counts must be positive")
    if args.action == "stage":
        stage(args.cache)
    else:
        run(args)


if __name__ == "__main__":
    main()
