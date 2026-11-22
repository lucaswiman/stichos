"""Fixed Paris 4 prototype at matched PHerc0841 UV points, three CT samplings."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import map_coordinates
from sklearn.metrics import average_precision_score, roc_auc_score
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_surface import CACHE, OUT, ROOT, load_backbone, load_patch, normalization, samples
from dino_world import ds_vol, fetch, keys, local_box, source_geometry
import ds_lib

N_FINE = 128
NATIVE = 2.403
DISPLACE_UM = (-57.6, 0.0, 57.6)
LOCAL_CORE = slice(56, 72)
WORLD_CORE = slice(24, 40)
REFERENCE = ROOT / "models/dinovol_foundation/paris4_ink_ref.npy"


def interpolate_mesh(xyz, grid):
    return np.stack([map_coordinates(xyz[..., i], grid, order=1, mode="constant",
                                     cval=-1, prefilter=False) for i in range(3)], axis=-1)


def fine_plan(items, indices):
    path = ROOT / "data/pherc0841_mesh/w00_fine_t2"
    mesh = np.stack([tifffile.imread(path / f"{axis}.tif") for axis in "zyx"], -1)
    valid = (mesh[..., 2] > 0) & (mesh[..., 0] > 8)
    normals = ds_lib.normals(mesh, valid, sigma=1)
    points, starts, directions = [], [], []
    for i in indices:
        rows = [(items[i][k] + np.arange(56, 72) + 0.5) * 9.6 / 9.366 - 0.5 for k in ("y", "x")]
        grid = 0.05 * np.stack(np.meshgrid(*rows, indexing="ij"))
        xyz = interpolate_mesh(mesh, grid)
        good = map_coordinates(valid.astype(np.float32), grid, order=1, mode="constant",
                               cval=0, prefilter=False) > 0.999
        n = interpolate_mesh(normals, grid)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        lower, upper = xyz[good].min(0), xyz[good].max(0)
        start = np.rint((lower + upper - (N_FINE - 1)) / 2).astype(int)
        xyz[~good] = np.nan
        points.append(xyz - start)
        starts.append(start)
        directions.append(n)
    return np.asarray(starts), np.asarray(points), np.asarray(directions)


def coarse_geometry(items, indices):
    # Derive the sign of the normal from the same UV world derivative convention.
    mesh, valid, sc, _ = source_geometry(items[indices[0]])
    norm = ds_lib.normals(mesh, valid, sigma=1)
    sx, sy = sc
    directions = []
    for i in indices:
        rows = [(items[i][k] + np.arange(56, 72) + 0.5) * 9.6 / 9.366 - 0.5 for k in ("y", "x")]
        grid = np.stack(np.meshgrid(*rows, indexing="ij")) * np.array([sy, sx])[:, None, None]
        n = interpolate_mesh(norm, grid)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        directions.append(n)
    return np.asarray(directions)


def read_cubes(starts):
    volume = ds_vol.Vol(
        ds_vol.BKT + "PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/0/",
        (15121, 30469, 30469), 128, str(ROOT / "data/native1451/PHerc0841/0"))
    needed = [keys(volume, p, p + N_FINE - 1) for p in starts]
    fetch(volume, set().union(*map(set, needed)))
    print(f"Fine scan downloaded {volume.fetched} additional 128³ chunks", flush=True)
    result = []
    for p, use in zip(starts, needed, strict=True):
        box, origin = local_box(volume, use)
        w = box[tuple(slice(a, a + N_FINE) for a in p - origin)]
        if w.shape != (N_FINE,) * 3:
            raise ValueError(f"Truncated native cube at {p}")
        result.append(w.copy())
    return np.stack(result), volume.fetched


@torch.inference_mode()
def scores(cubes, coords, encoder, reference, batch=4):
    outputs = np.empty(coords.shape[:-1], dtype=np.float32)
    n = cubes.shape[-1]
    b = n // 8
    for i in range(0, len(cubes), batch):
        raw = np.stack(list(normalization(cubes[i:i + batch])))
        x = torch.from_numpy(raw).to("cuda", torch.float32)[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = encoder.forward_features(x, view_kind="global")["x_norm_patchtokens"]
        cosine = F.normalize(t.float(), dim=-1) @ reference
        field = cosine.view(len(x), 1, b, b, b)
        at = 2 * (coords[i:i + len(x), ..., ::-1].copy() + 0.5) / n - 1
        sample = F.grid_sample(field, torch.from_numpy(at.astype(np.float32)).cuda(),
                               mode="bilinear", align_corners=False, padding_mode="border")
        outputs[i:i + len(raw)] = sample[:, 0].cpu().numpy()
    return outputs


def main():
    torch.set_num_threads(4)
    manifest = samples()
    items = manifest["eval"]
    labels = load_patch("label", "eval")[:, LOCAL_CORE, LOCAL_CORE]
    possible = [i for i, q in enumerate(items) if q["object"] == "PHerc0841" and (labels[i] > 0).sum() >= 128]
    rng = np.random.default_rng(316841)
    indices = np.sort(rng.choice(possible, min(40, len(possible)), replace=False))
    starts, fine_points, normals = fine_plan(items, indices)
    known_ct, fetched = read_cubes(starts)
    fine_q = fine_points[:, None] + np.asarray(DISPLACE_UM, dtype=np.float32)[None, :, None, None, None] * (
        normals[:, None] / NATIVE
    )
    coarse_q = (fine_q - 1.5) / 4
    measured_coarse_ct = np.load(CACHE / "eval_world_ct.npy", mmap_mode="r")[indices]
    measured_coarse_points = np.load(CACHE / "eval_world_points.npy", mmap_mode="r")[
        indices, WORLD_CORE, WORLD_CORE]
    normals_coarse = coarse_geometry(items, indices)
    measured_coarse_q = measured_coarse_points[:, None] + np.asarray(DISPLACE_UM, dtype=np.float32)[
        None, :, None, None, None] * normals_coarse[:, None] / 9.6
    measured = {"fine_2.403": (known_ct, fine_q),
                "fine_pooled_9.612": (np.rint(known_ct.reshape(len(known_ct), 32, 4, 32, 4, 32, 4)
                                              .mean(axis=(2, 4, 6))).astype(np.uint8), coarse_q),
                "separate_native_9.6": (measured_coarse_ct, measured_coarse_q)}
    hold = labels[indices] != 0
    for vox, coords in measured.values():
        hold &= ((coords >= 3.5) & (coords <= vox.shape[-1] - 4.5)).all(axis=(1, 4))
    if hold.sum() < 2000:
        raise RuntimeError(f"Insufficient valid matched CT points: {hold.sum()}")
    ref = torch.from_numpy(np.load(REFERENCE, allow_pickle=False)).cuda()
    ref = F.normalize(ref, dim=0)
    model = load_backbone("dino", torch.device("cuda"))
    label = labels[indices][hold] == 2
    rows = []
    for condition, (scans, query) in measured.items():
        cosine = scores(scans, np.nan_to_num(query), model, ref, 3)
        for k, shift in enumerate(DISPLACE_UM):
            y = cosine[:, k][hold]
            row = dict(condition=condition, normal_um=shift, ap=float(average_precision_score(label, y)),
                       auc=float(roc_auc_score(label, y)), mean=float(y.mean()))
            rows.append(row)
            print(row, flush=True)
    report = dict(target="PHerc0841 w00", positions=len(indices), common_mask_pixels=int(hold.sum()),
                  prevalence=float(label.mean()), downloaded_chunks=fetched,
                  units=[items[i] for i in indices], rows=rows)
    (OUT / "dino_prototype0841.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Fixed Paris 4 DINOvol prototype on PHerc. 0841", "",
             f"{len(indices)} seeded 16×16 UV windows inside the preregistered evaluation cores. "
             f"Matched conditions share {hold.sum():,} certainty-masked pixels with {label.mean():.3f} ink prevalence. "
             "The cosine reference is the frozen Paris 4 release vector. No target labels fit or tune the score. "
             "[Released embedding](https://huggingface.co/scrollprize/ink_3d_dino_guided/tree/73a79525466037432191284dfa237baf830c49ec)", "",
             "The original 2.403 µm CT uses 128³ cubes. Box pooling 4×4×4 on those exact cubes gives "
             "32³ cubes at 9.612 µm with the same physical field of view. The separate 9.366 µm acquisition "
             "uses the existing 96³ resampled 9.6 µm cubes and therefore has a larger physical field of view. "
             "Local geometry supplies paired normal displacements. These are near-sheet controls, and nearby turns may be present. "
             "Raw cosine scores use robust-normalized CT and trilinear feature-grid sampling. "
             "The published guided detector uses an additional supervised model. This experiment measures the released prototype alone.", "",
             "| Input CT | Normal displacement (µm) | AP | AUC | Mean cosine |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['condition']} | {r['normal_um']:+.1f} | {r['ap']:.3f} | "
                     f"{r['auc']:.3f} | {r['mean']:+.3f} |")
    (OUT / "dino_prototype0841.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
