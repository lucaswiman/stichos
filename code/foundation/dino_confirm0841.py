"""Confirm the fixed w00 depth on a buffered independently annotated PHerc0841 mesh."""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_prototype0841 import DISPLACE_UM, N_FINE, NATIVE, REFERENCE, fine_plan, interpolate_mesh, read_cubes, scores
from dino_surface import CACHE, OUT, ROOT, load_backbone
import ds_lib

ID = "20260221022814"
BLOCK = 384
MIN_UM = 550
SHIFTS = ((0, 0), (-48, 0), (48, 0), (0, -48), (0, 48))
PREVIOUS = OUT / "dino_prototype0841.json"


def read_mesh(path):
    zyx = np.stack([tifffile.imread(path / f"{ax}.tif") for ax in "zyx"], -1)
    valid = (zyx[..., 2] > 0) & (zyx[..., 0] > 8)
    return zyx, valid


def choose_sites():
    base = CACHE / "confirm0841" / ID
    source = base / "mesh"
    sc = np.asarray(json.loads((source / "meta.json").read_text())["scale"])[::-1]
    mesh, valid = read_mesh(source)
    norm = ds_lib.normals(mesh, valid, sigma=1)
    rw00, vw00 = read_mesh(ROOT / "data/pherc0841_mesh/w00_fine_t2")
    old = json.loads(PREVIOUS.read_text())["units"]
    starts, _, _ = fine_plan(old, np.arange(len(old)))
    # Conservative distance from all sampled w00 mesh vertices and pilot cube centers.
    exclusion = cKDTree(np.concatenate((rw00[vw00], starts + (N_FINE - 1) / 2)))
    def label(name):
        return np.asarray(zarr.open_array(str(base / name / "2"), mode="r")) > 0
    foreground, certainty = label("inklabels.zarr"), label("supervision.zarr")
    eligible_anchors = {}
    for y in range(72, foreground.shape[0] - 72, 24):
        for x in range(72, foreground.shape[1] - 72, 24):
            crop = (slice(y - 8, y + 8), slice(x - 8, x + 8))
            lab = certainty[crop]
            if lab.sum() < 128:
                continue
            center = np.asarray((y, x), dtype=float)
            candidates = center[None] + np.asarray(SHIFTS)
            p = interpolate_mesh(mesh, ((4 * candidates + 1.5) * sc).T)
            if (p < 0).any() or np.min(exclusion.query(p)[0]) * NATIVE < MIN_UM:
                continue
            contexts = []
            common = lab.copy()
            min_distance = np.inf
            for dy, dx in SHIFTS:
                coordinates = np.stack(np.meshgrid(np.arange(y - 8 + dy, y + 8 + dy),
                                                   np.arange(x - 8 + dx, x + 8 + dx), indexing="ij"))
                uv = (4 * coordinates + 1.5) * sc[:, None, None]
                actual = interpolate_mesh(mesh, uv)
                ok = map_coordinates(valid.astype(np.float32), uv, order=1, mode="constant",
                                     cval=0, prefilter=False) > 0.999
                if not ok.any():
                    common[:] = False
                    break
                directions = interpolate_mesh(norm, uv)
                directions /= np.maximum(np.linalg.norm(directions, axis=-1, keepdims=True), 1e-9)
                low, high = actual[ok].min(0), actual[ok].max(0)
                start = np.rint((low + high - (N_FINE - 1)) / 2).astype(int)
                distance = float(exclusion.query(start + (N_FINE - 1) / 2)[0] * NATIVE)
                min_distance = min(min_distance, distance)
                if distance < MIN_UM:
                    common[:] = False
                    break
                depth = DISPLACE_UM if (dy, dx) == (0, 0) else (DISPLACE_UM[0],)
                query = ((actual - start)[None] + np.asarray(depth)[:, None, None, None] *
                         directions[None] / NATIVE)
                common &= ok & ((query >= 3.5) & (query <= N_FINE - 4.5)).all(axis=(0, 3))
                contexts.append((start, query))
            if common.sum() >= 128:
                record = (y, x, contexts, common, min_distance)
                eligible_anchors.setdefault((y // BLOCK, x // BLOCK), []).append(record)
    selected = []
    rng = np.random.default_rng(112841)
    for block, candidates in sorted(eligible_anchors.items()):
        candidates = sorted(candidates, key=lambda a: (a[0], a[1]))
        order = rng.permutation(len(candidates))
        first = candidates[order[0]]
        selected.append((block, first))
        for j in order[1:]:
            next_ = candidates[j]
            if np.hypot(next_[0] - first[0], next_[1] - first[1]) >= 64:
                selected.append((block, next_))
                break
    plan = dict(segment=ID, model="fixed published PS8 Paris4 mean vector",
                axial_um=list(DISPLACE_UM), primary_axial_um=DISPLACE_UM[0],
                lateral_yx_pixels=list(SHIFTS), block_px=BLOCK, selected=[
                    dict(block=block, yx=rec[:2], eligible_candidates=len(eligible_anchors[block]),
                         distance_to_sampled_w00_um=rec[-1]) for block, rec in selected])
    if not selected:
        raise RuntimeError("No geometrically eligible certainty-labelled sites")
    (OUT / "dino_confirm0841_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return selected, foreground, plan


def ap_ranker(p, y):
    ix = np.argsort(-p, kind="stable")
    p, y = p[ix], y[ix]
    jumps = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
    def apply(w):
        w = w[ix]
        total = np.add.reduceat(w, jumps)
        positive = np.add.reduceat(w * y, jumps)
        npos = positive.sum()
        if npos == 0:
            return np.nan
        cumulative = total.cumsum()
        precision = np.divide(positive.cumsum(), cumulative, out=np.zeros_like(cumulative),
                              where=cumulative > 0)
        return float((precision * positive).sum() / npos)
    return apply


def main():
    torch.set_num_threads(4)
    cases, ink, plan = choose_sites()
    ct_paths = np.stack([context[0] for _, site in cases for context in site[2]])
    ct, fetched = read_cubes(ct_paths)
    ct = ct.reshape(len(cases), len(SHIFTS), *ct.shape[-3:])
    queries = [np.stack([case[2][i][1] for _, case in cases]) for i in range(len(SHIFTS))]
    encoder = load_backbone("dino", torch.device("cuda"))
    ref = F.normalize(torch.from_numpy(np.load(REFERENCE, allow_pickle=False)).cuda(), dim=0)
    fields = [scores(ct[:, i], q, encoder, ref, 3) for i, q in enumerate(queries)]
    pred = {f"registered_{u:+.1f}um": fields[0][:, i] for i, u in enumerate(DISPLACE_UM)}
    pred.update({f"lateral_y{y:+d}_x{x:+d}": fields[i][:, 0] for i, (y, x) in enumerate(SHIFTS) if i})
    common = np.stack([case[3] for _, case in cases])
    label = np.stack([ink[case[0] - 8:case[0] + 8, case[1] - 8:case[1] + 8] for _, case in cases])
    y = label[common]
    all_sites = {block: i for i, block in enumerate(sorted({block for block, _ in cases}))}
    blocks = np.broadcast_to(np.asarray([all_sites[block] for block, _ in cases])[:, None, None], common.shape)[common]
    methods = []
    per_block = {str(block): {} for block in all_sites}
    preds = {key: field[common] for key, field in pred.items()}
    for key, p in preds.items():
        methods.append(dict(condition=key, ap=float(average_precision_score(y, p)),
                            auc=float(roc_auc_score(y, p))))
        for block, i in all_sites.items():
            keep = blocks == i
            q = y[keep]
            stats = per_block[str(block)]
            stats["prevalence"] = float(q.mean())
            stats["pixels"] = int(keep.sum())
            if 0 < q.sum() < len(q):
                stats[key] = dict(ap=float(average_precision_score(q, p[keep])),
                                  auc=float(roc_auc_score(q, p[keep])))
    register = "registered_-57.6um"
    shifts = [key for key in preds if key.startswith("lateral")]
    point = next(r["ap"] for r in methods if r["condition"] == register)
    comparison = {key: ap_ranker(preds[key], y) for key in (register, *shifts)}
    rng = np.random.default_rng(585)
    n = len(all_sites)
    reps = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    delta_prevalence, delta_shifted = [], []
    for rep in reps:
        weight = rep[blocks].astype(float)
        actual = comparison[register](weight)
        if np.isfinite(actual):
            delta_prevalence.append(actual - float((weight * y).sum() / weight.sum()))
            delta_shifted.append(actual - np.mean([comparison[k](weight) for k in shifts]))
    pairs = [stats for stats in per_block.values() if register in stats]
    if not pairs:
        raise RuntimeError("No individual block contained both certified classes")
    macro = {key: float(np.mean([s[key]["ap"] for s in pairs])) for key in (register, *shifts)}
    prevalences = float(np.mean([s["prevalence"] for s in pairs]))
    out = dict(segment=ID, windows=len(cases), independent_blocks=n, both_classes_blocks=len(pairs),
               certainty_pixels=int(y.size), prevalence=float(y.mean()), new_chunks=fetched,
               methods=methods, block_details=per_block, macro_ap_across_two_class_blocks=macro,
               macro_prevalence=prevalences,
               delta_vs_prevalence=point-float(y.mean()),
               delta_vs_shifts=point - float(np.mean([r["ap"] for r in methods if r["condition"] in shifts])),
               delta_vs_prevalence_interval=np.quantile(delta_prevalence, [0.025, 0.975]).tolist(),
               delta_vs_shifts_interval=np.quantile(delta_shifted, [0.025, 0.975]).tolist())
    (OUT / "dino_confirm0841.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(OUT / "dino_confirm0841_scores.npz", mask=common, label=label, **pred)
    lines = ["# Fixed native DINOvol prototype confirmation", "",
             "The −57.6 µm setting was selected on w00 and held fixed here. This is an independently annotated "
             f"mesh of the same 2.403 µm acquisition, {ID}. Center geometry and lateral controls are at least "
             f"{MIN_UM} µm from sampled w00 mesh vertices and pilot cube centers. All blocks that passed "
             "geometry and certainty coverage were sampled independently of their ink proportion.", "",
             f"{len(cases)} windows in {n} spatial blocks, {y.size:,} certainty pixels, pooled ink "
             f"prevalence {y.mean():.3f}. {len(pairs)} blocks contain both classes. "
             "Every condition uses the same certainty-mask pixels. Lateral controls reuse the same "
             "normal offset and normalization on the same mesh at a shifted UV position.", "",
             "| Fixed query | AP | AUC |", "| --- | --- | --- |"]
    for row in methods:
        lines.append(f"| {row['condition']} | {row['ap']:.3f} | {row['auc']:.3f} |")
    lines += ["",
              f"Pooled ΔAP vs prevalence {out['delta_vs_prevalence']:+.3f}, paired 95% spatial-block interval "
              f"[{out['delta_vs_prevalence_interval'][0]:+.3f}, {out['delta_vs_prevalence_interval'][1]:+.3f}].",
              f"Pooled ΔAP vs mean lateral-shift AP {out['delta_vs_shifts']:+.3f}, paired 95% spatial-block interval "
              f"[{out['delta_vs_shifts_interval'][0]:+.3f}, {out['delta_vs_shifts_interval'][1]:+.3f}].",
              f"Within the {len(pairs)} two-class blocks, mean AP was {macro[register]:.3f} versus "
              f"mean prevalence {prevalences:.3f} and mean lateral-shift AP {np.mean([macro[k] for k in shifts]):.3f}.",
              "", "[Spatial plan](dino_confirm0841_plan.json) · [Block results](dino_confirm0841.json)", ""]
    (OUT / "dino_confirm0841.md").write_text("\n".join(lines) + "\n")
    print("confirmation", out["windows"], out["certainty_pixels"], out["independent_blocks"],
          out["delta_vs_shifts"], out["delta_vs_shifts_interval"], flush=True)


if __name__ == "__main__":
    main()
