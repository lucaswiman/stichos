"""Cache existing ink references and render every completed overnight result in queue order."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/foundation"
DEFAULT = OUT / "overnight_20261121"
SHIFTS = ((-16, 0), (16, 0), (0, -16), (0, 16))
CORES = slice(32, 96)
COMPACT_REFS = {
    "argus256": "Argus-v3, 256-pixel tiles",
    "argus256tta": "Argus-v3, 256-pixel tiles with test-time augmentation",
    "window_mean": "Argus-v3 window means",
    "constant": "Constant score",
}
NATIVE_REFS = {
    "ps8_native": "PS8 native frozen logistic",
    "window_mean": "PS8 native window means",
    "constant": "Constant score",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def save(path, text):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(text)
    Path(stream.name).replace(path)


def argus_crops(rows, variant):
    scores = np.full((len(rows), 128, 128), np.nan, dtype=np.float32)
    for segment in sorted({r["segment"] for r in rows}):
        folder = ROOT / "data" / segment / "maps"
        oy, ox = read(folder / "crop.json")["origin"]
        prediction = np.load(folder / f"{variant}.npy", mmap_mode="r")
        h, w = prediction.shape
        for i, region in enumerate(rows):
            if region["segment"] != segment:
                continue
            y, x = region["y"] - oy, region["x"] - ox
            y0, y1 = max(0, y), min(h, y + 128)
            x0, x1 = max(0, x), min(w, x + 128)
            if y0 >= y1 or x0 >= x1:
                raise ValueError(f"No {variant} coverage for {region}")
            scores[i, y0 - y:y1 - y, x0 - x:x1 - x] = prediction[y0:y1, x0:x1]
    return scores


def compact_reference():
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from overnight_compact import masked_metrics

    torch.set_num_threads(2)
    manifest = OUT / "manifest.json"
    rows = read(manifest)["eval"]
    label_path = OUT / "eval_label.npy"
    labels = np.load(label_path, allow_pickle=False)
    core = labels[:, CORES, CORES]
    if labels.shape != (len(rows), 128, 128) or set(np.unique(labels)) != {0, 1, 2}:
        raise ValueError("Unexpected compact certainty labels")
    known = core > 0
    native = argus_crops(rows, "argus256")
    aug = argus_crops(rows, "argus256tta")
    for arr in (native, aug):
        for y, x in ((0, 0), *SHIFTS):
            if not np.isfinite(arr[:, 32+y:96+y, 32+x:96+x][known]).all():
                raise ValueError("Reference map lacks a marked aligned or displaced pixel")
    avg = np.nanmean(native[:, CORES, CORES], axis=(1, 2), keepdims=True)
    map_scores = {
        "argus256": native, "argus256tta": aug,
        "window_mean": np.broadcast_to(avg, native.shape).copy(),
        "constant": np.zeros(native.shape, dtype=np.float32),
    }
    metrics = {name: masked_metrics(torch.from_numpy(p), labels, rows)
               for name, p in map_scores.items()}
    owners = np.asarray([r["object"] for r in rows])
    support = {}
    for obj in np.unique(owners):
        select = owners == obj
        y = core[select]
        mixed = (y == 1).any((1, 2)) & (y == 2).any((1, 2))
        support[str(obj)] = dict(mixed_windows=int(mixed.sum()), windows=len(y))
        for name, full in map_scores.items():
            disp = [adjacent_pairs(full[select, 32+dy:96+dy, 32+dx:96+dx], y == 2, y != 0)
                    for dy, dx in SHIFTS]
            if {d["edge_pairs"] for d in disp} != {metrics[name][obj]["edge_pairs"]}:
                raise ValueError("Displacement has changed the compact pair denominator")
            metrics[name][obj]["shifted_pair_win"] = float(np.mean([d["edge_pair_accuracy"] for d in disp]))
    return dict(models=metrics, support=support, manifest_sha256=digest(manifest),
                labels_sha256=digest(label_path))


def native_marks():
    folder = ROOT / "data/paris_transfer"
    plan_path, truth_path = folder / "plan.json", folder / "target_truth.npz"
    plan = read(plan_path)
    rows = plan["rows"]
    with np.load(truth_path, allow_pickle=False) as label:
        idx, mask, truth = [label[k] for k in ("index", "known", "ink")]
    if idx.tolist() != [i for i, r in enumerate(rows) if r["role"] == "target"]:
        raise ValueError("Paris4 certainty sites differ from the locked target layout")
    groups = np.asarray([rows[i]["cohort"] for i in idx])
    return plan, plan_path, truth_path, idx, mask, truth, groups


def local_native(scores, ink, known):
    mixed = (ink & known).any((1, 2)) & (~ink & known).any((1, 2))
    aurocs, aps = [], []
    for values, gold, mask in zip(scores[mixed], ink[mixed], known[mixed]):
        aurocs.append(float(roc_auc_score(gold[mask], values[mask])))
        aps.append(float(average_precision_score(gold[mask], values[mask])))
    return (dict(mixed_windows=int(mixed.sum()), mean_within_mixed_auc=float(np.mean(aurocs)) if aurocs else None,
                 mean_within_mixed_ap=float(np.mean(aps)) if aps else None)
            | adjacent_pairs(scores, ink, known))


def adjacent_pairs(scores, ink, known):
    deltas = []
    wins_by_window = np.zeros(len(known), bool)
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:, :, :-1], np.s_[:, :, 1:])):
        a, b = ink[left], ink[right]
        valid = known[left] & known[right] & (a != b)
        delta = np.where(a, scores[left] - scores[right], scores[right] - scores[left])
        deltas.append(delta[valid])
        wins_by_window |= valid.any((1, 2))
    d = np.concatenate(deltas)
    win = float((np.count_nonzero(d > 0) + .5 * np.count_nonzero(d == 0)) / len(d)) if len(d) else None
    return dict(edge_pair_accuracy=win, edge_pairs=len(d), edge_windows=int(wins_by_window.sum()))


def native_job_local(path, recorded, marks):
    plan, _, _, idx, known, ink, groups = marks
    rows = plan["rows"]
    scores_path = path.with_name("target_logits.npy")
    if not scores_path.is_file():
        return {}
    if digest(scores_path) != recorded.get("target_logits_sha256"):
        raise ValueError("The sealed native prediction file differs from its recorded hash")
    scores = np.load(scores_path, allow_pickle=False, mmap_mode="r")
    wanted = [i for i,r in enumerate(rows) if r["role"] != "donor"]
    if scores.shape != (len(wanted), len(plan["depths_um"]), *known.shape[1:]):
        raise ValueError("Native predictions have an unexpected locked grid or depth layout")
    query = {value: position for position, value in enumerate(wanted)}
    depth = plan["depths_um"].index(0)
    aligned = scores[[query[i] for i in idx], depth]
    shifts = {(r["pair"], int(np.sign(r["shift_yx"][1]))): query[i] for i, r in enumerate(rows)
              if r["role"] == "shifted"}
    displaced = [scores[[shifts[int(i), sign] for i in idx], depth] for sign in (-1, 1)]
    if not np.isfinite(aligned).all():
        raise ValueError("Native prediction file has nonfinite scores")
    local = {}
    for obj, summary in recorded["target"].items():
        keep = groups == obj if obj != "pooled" else np.ones(len(groups), dtype=bool)
        valid, truth, p = known[keep], ink[keep], aligned[keep]
        if (int(keep.sum()) != summary["blocks"] or int(valid.sum()) != summary["pixels"]
                or abs(average_precision_score(truth[valid], p[valid]) - summary["ap"]) > 1e-9):
            raise ValueError(f"Native local mask/logit indexing differs from recorded AP on {obj}")
        local[obj] = local_native(p, truth, valid)
        pair_views = [adjacent_pairs(plane[keep], truth, valid)["edge_pair_accuracy"] for plane in displaced]
        local[obj]["shifted_pair_win"] = float(np.mean(pair_views)) if None not in pair_views else None
    return local


def native_reference():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paris_transfer_report import block_weights, stats

    plan, plan_path, truth_path, idx, mask, truth, place = native_marks()
    rows = plan["rows"]
    lookup = {(r["pair"], int(np.sign(r["shift_yx"][1]))): i for i, r in enumerate(rows)
              if r["role"] == "shifted"}
    get = [idx, *[np.asarray([lookup[int(i), sign] for i in idx]) for sign in (-1, 1)]]
    raw_file = OUT / "paris_transfer/ps8_native.npz"
    source = np.load(raw_file, allow_pickle=False)["scores"]
    depth = plan["depths_um"].index(0)
    measured = [source[r, depth] for r in get]
    if any(p.shape != truth.shape for p in measured):
        raise ValueError("Native reference scores differ from target geometry")
    native_mean = [np.broadcast_to(p.mean((1, 2), keepdims=True), p.shape) for p in measured]
    models = {"ps8_native": measured,
              "window_mean": native_mean,
              "constant": [np.zeros_like(truth, dtype=np.float32)] * 3}
    references = {k: {} for k in models}
    archived = read(OUT / "paris_transfer/results.json")["cohorts"]
    for key in ("Paris4_w00", "Paris4_w01", "pooled"):
        choose = place == key if key != "pooled" else np.ones(len(place), dtype=bool)
        known, ink = mask[choose], truth[choose]
        y = ink[known]
        weights = block_weights(place[choose])
        weights = weights[(weights @ (known & ink).sum((1, 2))) > 0]
        for model, inputs in models.items():
            views = [stats(p[choose], ink, known, weights) for p in inputs]
            aligned, left, right = views
            aligned_data = inputs[0][choose]
            shifted = float((left["ap"] + right["ap"]) / 2)
            draw = np.asarray(aligned["draws"]) - np.mean([left["draws"], right["draws"]], axis=0)
            local = local_native(aligned_data, ink, known)
            references[model][key] = dict(
                ap=aligned["ap"], auc=aligned["auc"], prevalence=float(y.mean()),
                pixels=len(y), blocks=int(choose.sum()),
                ap_left=left["ap"], ap_right=right["ap"], ap_shift_mean=shifted,
                ap_minus_shift=aligned["ap"] - shifted,
                ap_minus_shift_interval=np.quantile(draw, [.025, .975]).tolist(),
                **local,
                shifted_pair_win=float(np.mean([
                    adjacent_pairs(p[choose], ink, known)["edge_pair_accuracy"] for p in inputs[1:]
                ])) if local["edge_pairs"] else None,
            )
        q = references["ps8_native"][key]
        prior = archived[key]["depths"]["0.0"]["models"]["ps8_native"]
        np.testing.assert_allclose([q["ap"], q["ap_shift_mean"]],
                                   [prior["aligned"]["ap"], prior["lateral_mean"]["ap"]], atol=1e-10, rtol=0)
        if archived[key]["two_class_blocks"] != q["mixed_windows"]:
            raise ValueError("Unexpected native mixed-window support")
    return dict(models=references, plan_sha256=digest(plan_path), labels_sha256=digest(truth_path),
                scores_sha256=digest(raw_file))


def number(x, signed=False):
    return "—" if x is None else f"{x:+.4f}" if signed else f"{x:.4f}"


def interval(point, bounds):
    return number(point, True) if bounds is None else (
        f"{number(point, True)} [{number(bounds[0], True)}, {number(bounds[1], True)}]")


def reference_text(reference):
    lines = [
        "# Overnight ink-transfer references",
        "",
        "These scores reuse existing predictions on the fixed target marks. The review compares "
        "models on the same pixels and shows each run and seed in queue order.",
        "",
        "## Compact, registered scroll cores",
        "",
        "Argus-v3 is an established externally supervised ink reader. The project's recorded model "
        "card excludes PHerc0841 and PHerc1447 from its training and selection. Argus uses different "
        "supervision and a larger inference context than the compact overnight readers. The fixed "
        "Argus variants show the standard parent and its test-time augmentation. [Recorded provenance](../../../EXPERIMENTS.md)",
        "",
        "The scoring core is the central 64×64 pixels of each measured 128×128 crop. The four spatial "
        "controls move predictions 16 pixels along the chart axes and average the four AP values. "
        "Boundary AP uses the exact radius-one band of the overnight compact worker. Local pair win "
        "compares each adjacent four-connected ink–background pair with half credit for ties. "
        "The window-mean control uses a constant Argus mean within each crop, preserving between-crop "
        "ranking. Constant-score AP equals marked ink prevalence, and its local pair win is 0.5.",
        "",
        "| Reference | Target | Marked pixels | Mixed windows | Adjacent pairs | AP | AUROC | Shifted AP | Aligned minus shifted AP | Boundary AP | Local pair win | Shifted pair win |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, title in COMPACT_REFS.items():
        for obj, q in reference["compact"]["models"][model].items():
            support = reference["compact"]["support"][obj]
            row = [title, obj, f"{q['pixels']:,}", str(support["mixed_windows"]), f"{q['edge_pairs']:,}",
                   number(q["ap"]), number(q["auc"]), number(q["shifted_ap"]), number(q["ap_minus_shifted"], True),
                   number(q["boundary_ap"]), number(q["edge_pair_accuracy"]), number(q["shifted_pair_win"])]
            lines.append("| " + " | ".join(row) + " |")
    lines.extend([
        "",
        "## Native Paris 4",
        "",
        "The PS8 reference is the archived zero-depth native-resolution DINOvol logistic probe. "
        "Its encoder had unlabeled Paris 4 and PHerc0814 CT exposure. The logistic reader fits "
        "PHerc0814, PHerc0841 and PHerc1667 labels. Overnight fits use their own donor folds. "
        "This reference quantifies established performance on the target support under a different "
        "fit and supervision regime. [Native reference study](../paris_transfer/results.md)",
        "",
        "Lateral AP averages two displacements of 64 chart pixels (about 614 µm nominal). "
        "The alignment intervals resample fixed windows within each winding. Within-window AUROC "
        "averages each mixed window equally. Only seven pooled windows contain both classes, so "
        "the local native estimates can move substantially with individual windows. The adjacent-pair "
        "check uses four-neighbour ink–background pairs on those same 12×12 native query grids.",
        "",
        "| Reference | Winding | Marked pixels | Mixed / total windows | AP | AUROC | Shifted AP | Aligned minus shifted [95%] | Within-mixed AUROC | Adjacent pair win (pairs) | Shifted pair win |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for model, title in NATIVE_REFS.items():
        for obj, q in reference["native"]["models"][model].items():
            row = [title, obj, f"{q['pixels']:,}", f"{q['mixed_windows']} / {q['blocks']}", number(q["ap"]),
                   number(q["auc"]), number(q["ap_shift_mean"]), interval(q["ap_minus_shift"], q["ap_minus_shift_interval"]),
                   number(q["mean_within_mixed_auc"]),
                   f"{number(q['edge_pair_accuracy'])} ({q['edge_pairs']})", number(q["shifted_pair_win"])]
            lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "[Cached reference data](reference.json)"])
    return "\n".join(lines) + "\n"


def discover(root):
    jobs, problems = [], []
    for host in ("dgx", "mcr"):
        for p in sorted((root / host).glob("jobs/*/result.json")):
            try:
                result = read(p)
                if "identity" in result and "targets" in result:
                    cfg = result["identity"]
                    family = "compact"
                elif "target" in result and "config" in result:
                    cfg = result["config"]
                    family = "native"
                else:
                    raise ValueError("unrecognized job record fields")
                jid = cfg.get("job", result.get("job", int(p.parent.name)))
                jobs.append((host, family, int(jid), cfg, result, p))
            except (ValueError, TypeError, KeyError) as problem:
                problems.append(f"{p.relative_to(root)} ({problem})")
    return jobs, problems


def config_key(cfg, result, family):
    if family == "compact":
        return json.dumps(cfg["condition"], sort_keys=True), cfg["seed"], result.get("steps"), cfg.get("pilot_steps")
    raw = {k: v for k, v in cfg.items() if k not in {"job", "objective", "loss", "job_id", "boundary_weight"}}
    return json.dumps(raw, sort_keys=True)


def native_settings(cfg):
    names = ("layer", "layers", "reader", "views", "fold", "donor_groups", "updates", "steps")
    return ", ".join(f"{k}={cfg[k]}" for k in names if k in cfg) or "predeclared configuration"


def review(reference, jobs, problems):
    controls = {}
    for host, family, _, cfg, r, _ in jobs:
        if cfg.get("objective", cfg.get("loss")) == "bce":
            controls[(host, family, config_key(cfg, r, family), r.get("smoke", False))] = r
    lines = [
        "# Overnight queue review",
        "",
        "[Established references and spatial controls](reference.md)",
        "",
        "Completed jobs appear in queue order. AP changes against BCE use the same host, "
        "model settings, seed and supervised budget. Pilot runs are identified separately. "
        "The established references use different training histories and serve as benchmarks.",
        "",
        f"Completed records on DGX **{sum(j[0] == 'dgx' for j in jobs)}**, "
        f"mirrored from mcr **{sum(j[0] == 'mcr' for j in jobs)}**.",
        "",
        "## Registered compact scrolls",
        "",
        "| Queue · job | Condition | Seed | Objective | Steps | Comparison set | Target | AP | Δ AP vs Argus-256 | Boundary AP | Local pair win | Δ local pair win vs BCE | Aligned minus shifted AP | Δ AP vs BCE |",
        "|---|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for host, family, jid, cfg, r, path in jobs:
        if family != "compact":
            continue
        condition, seed, objective = cfg["condition"], cfg["seed"], cfg["objective"]
        ref = controls.get((host, family, config_key(cfg, r, family), r.get("smoke", False))) if objective != "bce" else None
        pilot = "pilot" if cfg.get("pilot_steps") else "production"
        for obj, q in r["targets"].items():
            argus = reference["compact"]["models"]["argus256"][obj]
            if q["pixels"] != argus["pixels"] or q["edge_pairs"] != argus["edge_pairs"]:
                problems.append(f"{host} job {jid} compact marked support differs on {obj}")
                argus = None
            match = ref["targets"].get(obj) if ref else None
            delta = q["ap"] - match["ap"] if match and match["pixels"] == q["pixels"] else None
            pair_delta = (q["edge_pair_accuracy"] - match["edge_pair_accuracy"]
                          if match and match["edge_pairs"] == q["edge_pairs"] and q["edge_pairs"] else None)
            row = [f"{host} · {jid:04d}", condition["name"], str(seed), objective,
                   str(r.get("steps", "—")), pilot, obj, number(q["ap"]),
                   number(q["ap"] - argus["ap"] if argus else None, True), number(q["boundary_ap"]),
                   number(q["edge_pair_accuracy"]), number(pair_delta, True),
                   number(q["ap_minus_shifted"], True), number(delta, True)]
            lines.append("| " + " | ".join(row) + " |")
    lines.extend([
        "",
        "## Native Paris 4",
        "",
        "Within-window scores are computed from sealed zero-depth logits on the locked marks. The "
        "pooled native target contains seven mixed windows. Pair scores from the same window are "
        "spatially dependent. The constant and crop-mean controls in the reference "
        "table give 0.5000 on both local metrics.",
        "",
        "| Queue · job | Settings | Seed | Objective | Set | Winding | AP | Δ AP vs archived PS8 | Δ AP vs BCE | Shifted AP | AP minus shifted [95%] | Within-mixed AUROC (windows) | Adjacent pair win (pairs) | Shifted pair win |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---:|",
    ])
    marks = None
    for host, family, jid, cfg, r, path in jobs:
        if family != "native" or not r["target"]:
            continue
        objective = cfg.get("objective", cfg.get("loss", "—"))
        pilot = "pilot" if (cfg.get("pilot_steps") or r.get("pilot_steps") or r.get("smoke")) else "production"
        own = controls.get((host, family, config_key(cfg, r, family), r.get("smoke", False)))
        if objective == "bce":
            own = None
        if own and any(own.get(k) != r.get(k) for k in ("sequence_sha256", "head_initial_sha256", "donor_support")):
            problems.append(f"{host} job {jid} native BCE artifacts are not paired")
            own = None
        local = {}
        if path.with_name("target_logits.npy").is_file():
            try:
                if marks is None:
                    marks = native_marks()
                    if digest(marks[1]) != reference["native"]["plan_sha256"] or digest(marks[2]) != reference["native"]["labels_sha256"]:
                        raise ValueError("Native mark coordinates or labels differ from the cached benchmark")
                local = native_job_local(path, r, marks)
            except (ValueError, OSError) as exc:
                problems.append(f"{host} job {jid} native local metrics ({exc})")
        for obj, q in r["target"].items():
            ref = reference["native"]["models"]["ps8_native"].get(obj)
            match = ref is not None and all(q.get(k) == ref[k] for k in ("pixels", "blocks"))
            if ref and not match:
                problems.append(f"{host} job {jid} native marked support differs on {obj}")
            base = own["target"].get(obj) if own else None
            delta = q["ap"] - base["ap"] if base and base["pixels"] == q["pixels"] else None
            measures = local.get(obj, q)
            within = measures.get("mean_within_mixed_auc", measures.get("within_mixed_auc"))
            pair_win = measures.get("edge_pair_accuracy")
            row = [f"{host} · {jid:04d}", native_settings(cfg), str(cfg.get("seed", "—")), str(objective),
                   pilot, obj, number(q.get("ap")), number(q["ap"] - ref["ap"] if match else None, True),
                   number(delta, True), number(q.get("ap_shift_mean")),
                   interval(q.get("ap_minus_shift"), q.get("ap_minus_shift_interval")),
                   f"{number(within)} ({measures['mixed_windows']})" if within is not None else "—",
                   f"{number(pair_win)} ({measures['edge_pairs']})" if pair_win is not None else "—",
                   number(measures.get("shifted_pair_win"))]
            lines.append("| " + " | ".join(row) + " |")
    if problems:
        lines.extend(["", "## Records to verify", "", *(f"- {x}" for x in problems)])
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT)
    cli.add_argument("--build-reference", action="store_true")
    args = cli.parse_args()
    base = args.root
    base.mkdir(parents=True, exist_ok=True)
    if args.build_reference:
        reference = dict(compact=compact_reference(), native=native_reference())
        save(base / "reference.json", json.dumps(reference, indent=2, allow_nan=False) + "\n")
        save(base / "reference.md", reference_text(reference))
        print(base / "reference.md")
    else:
        reference = read(base / "reference.json")
    jobs, problems = discover(base)
    save(base / "review.md", review(reference, jobs, problems))
    print(base / "review.md")


if __name__ == "__main__":
    main()
