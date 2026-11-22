"""Native CT comparison of the actual released PS6 and PS8 DINOvol checkpoints."""
import argparse
import json
import sys
import time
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
from dino_surface import CACHE, OUT, ROOT, atomic_save, load_patch, normalization
from dino_prototype0841 import interpolate_mesh
from dino_world import ds_vol, fetch, keys, local_box
import ds_lib

MODELS = ROOT / "models/dinovol_patch"
WORK = ROOT / "data/dinovol_patch"
SIDE = 120
DEPTHS = (-57.6, 0.0, 57.6)
UV_SIZE = 12
BLOCK = 384
PARIS4 = "20230702185753"
CONFIRM = "20260221022814"
VOLUMES = {
    "Paris4": ("PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
               (75784, 32693, 32693), ROOT / "data/s2_ct", 2.400),
    "0841": ("PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr",
             (15121, 30469, 30469), ROOT / "data/native1451/PHerc0841/0", 2.403),
}


def mesh_data(path):
    raw = np.stack([tifffile.imread(path / f"{axis}.tif") for axis in "zyx"], -1)
    valid = (raw[..., 2] > 0) & (raw[..., 0] > 8)
    scale = np.asarray(json.loads((path / "meta.json").read_text())["scale"])[::-1]
    return raw, valid, ds_lib.normals(raw, valid, sigma=1), scale


def query_for_site(y, x, geo, pitch, w00=False):
    xyz, valid, normals, scale = geo
    axes = (np.arange(y - UV_SIZE//2, y + UV_SIZE//2),
            np.arange(x - UV_SIZE//2, x + UV_SIZE//2))
    uv = np.stack(np.meshgrid(*axes, indexing="ij"))
    if w00:
        # w00's cached coarse label registration uses its native-9.366 UV grid.
        uv = ((uv + 0.5) * 9.6 / 9.366 - 0.5) * 0.05
    else:
        uv = (4 * uv + 1.5) * scale[:, None, None]
    ok = map_coordinates(valid.astype(np.float32), uv, order=1, mode="constant",
                         cval=0, prefilter=False) > 0.999
    if not ok.any():
        return None
    xyz = interpolate_mesh(xyz, uv)
    normal = interpolate_mesh(normals, uv)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    lo, hi = xyz[ok].min(0), xyz[ok].max(0)
    start = np.rint((lo + hi - (SIDE - 1)) / 2).astype(int)
    p = xyz - start
    q = p[None] + np.asarray(DEPTHS)[:, None, None, None] * normal[None] / pitch
    keep = ok & ((q >= 3.5) & (q <= SIDE - 4.5)).all(axis=(0, 3))
    return start, q.astype(np.float32), keep


def paris_candidates():
    labels = ROOT / "data/T1_labels"
    geo = mesh_data(ROOT / "data/s2_mesh")
    # The released positive-control extent already used for Paris 4 surface scoring.
    row0, col0, extent = 896, 3584, 3072
    request = np.s_[row0:row0 + extent, col0:col0 + extent]
    cert = zarr.open_array(str(labels / "supervision.zarr/2"), mode="r")[request] > 0
    ink = zarr.open_array(str(labels / "inklabels.zarr/2"), mode="r")[request] > 0
    groups = {}
    radius = UV_SIZE // 2
    for y in range(radius, cert.shape[0] - radius, 32):
        for x in range(radius, cert.shape[1] - radius, 32):
            patch = np.s_[y - radius:y + radius, x - radius:x + radius]
            if cert[patch].sum() < 96:
                continue
            point = (int(y + row0), int(x + col0))
            setup = query_for_site(*point, geo, 2.4)
            if setup is None or (setup[2] & cert[patch]).sum() < 96:
                continue
            block = tuple(v // BLOCK for v in point)
            case = dict(role="paris", object="Paris4", segment=PARIS4, yx=point, block=block)
            groups.setdefault(block, []).append((case, setup, cert[patch] & setup[2], ink[patch]))
    rng = np.random.default_rng(3608)
    donor, holdout = [], []
    for block, windows in sorted(groups.items()):
        if sum(block) % 2 == 0:
            balanced = [(row, setup, keep, label) for row, setup, keep, label in windows
                        if min((keep & label).sum(), (keep & ~label).sum()) >= 12]
            if balanced:
                donor.append(balanced[int(rng.integers(len(balanced)))])
        else:
            holdout.append(windows[int(rng.integers(len(windows)))])
    donor_centers = np.stack([d[1][0] + (SIDE - 1) / 2 for d in donor])
    tree = cKDTree(donor_centers)
    holdout = [q for q in holdout if tree.query(q[1][0] + (SIDE - 1) / 2)[0] * 2.4 >= 600]
    if min(len(donor), len(holdout)) < 6:
        raise ValueError(f"Too few buffered Paris 4 blocks: {len(donor)} donor and {len(holdout)} held out")
    return [(row | {"role": role}, setup, mask, ink)
            for role, cases in (("donor", donor), ("paris_heldout", holdout))
            for row, setup, mask, ink in cases]


def ph841_candidates():
    w00 = json.loads((OUT / "dino_prototype0841.json").read_text())
    manifest = json.loads((OUT / "manifest.json").read_text())["eval"]
    indices = {(r["y"], r["x"]): i for i, r in enumerate(manifest) if r["object"] == "PHerc0841"}
    known = load_patch("label", "eval")
    geo = mesh_data(ROOT / "data/pherc0841_mesh/w00_fine_t2")
    found = []
    z = slice(64 - UV_SIZE//2, 64 + UV_SIZE//2)
    for row in w00["units"]:
        point = (row["y"] + 64, row["x"] + 64)
        label = known[indices[row["y"], row["x"]], z, z]
        setup = query_for_site(*point, geo, 2.403, w00=True)
        if setup is not None and (setup[2] & (label > 0)).sum() >= 64:
            found.append((dict(role="0841_w00_previous", object="0841", segment="w00", yx=point,
                               block=tuple(v // BLOCK for v in point)),
                          setup, setup[2] & (label > 0), label == 2))
    confirm = json.loads((OUT / "dino_confirm0841_plan.json").read_text())
    geo = mesh_data(CACHE / "confirm0841" / CONFIRM / "mesh")
    crop = slice(2, 14)
    with np.load(OUT / "dino_confirm0841_scores.npz", allow_pickle=False) as original:
        for i, row in enumerate(confirm["selected"]):
            point = tuple(row["yx"])
            setup = query_for_site(*point, geo, 2.403)
            if setup is not None:
                common = setup[2] & original["mask"][i, crop, crop]
                if common.sum() >= 64:
                    found.append((dict(role="0841_buffered_mesh", object="0841", segment=CONFIRM,
                                       yx=point, block=tuple(row["block"])),
                                  setup, common, original["label"][i, crop, crop]))
    return found


def read_native(cases):
    volume_ct = np.empty((len(cases), SIDE, SIDE, SIDE), dtype=np.uint8)
    for obj, (subpath, shape, existing, _) in VOLUMES.items():
        cache = WORK / f"ct_{obj}"
        v = ds_vol.Vol(ds_vol.BKT + subpath + "/0/", shape, 128, str(cache))
        todo = [(i, setup[0], keys(v, setup[0], setup[0] + SIDE - 1))
                for i, (row, setup, _, _) in enumerate(cases) if row["object"] == obj]
        all_keys = {key for _, _, needed in todo for key in needed}
        for key in all_keys:
            rel = Path(*map(str, key))
            dest = cache / rel
            source = existing / rel
            if source.exists() and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(source)
        fetch(v, all_keys)
        for i, start, wanted in todo:
            box, origin = local_box(v, wanted)
            region = tuple(slice(a, a + SIDE) for a in start - origin)
            volume_ct[i] = box[region]
        print(obj, len(todo), "cubes", v.fetched, "new chunks", flush=True)
    return volume_ct


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    cases = paris_candidates() + ph841_candidates()
    plan = dict(cube_side=SIDE, depths_um=DEPTHS, uv_size=UV_SIZE,
                rows=[row | {"certainty_pixels": int(mask.sum()), "start_zyx": setup[0].tolist()}
                      for row, setup, mask, _ in cases])
    (OUT / "dinovol_patch_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    ct = read_native(cases)
    atomic_save(WORK / "stacks.npy", ct)
    np.savez_compressed(WORK / "regions.npz",
                        points=np.stack([setup[1] for _, setup, _, _ in cases]),
                        mask=np.stack([mask for _, _, mask, _ in cases]),
                        ink=np.stack([ink for _, _, _, ink in cases]))


def open_backbone(size):
    sys.path.insert(0, str(MODELS / "official_ps6"))
    from dinovol_2.model.model import DinoVitStudentTeacher
    filename = (MODELS / "teacher_ps6.pt") if size == 6 else (ROOT / "models/dinovol_foundation/teacher.pt")
    p = torch.load(filename, map_location="cpu", weights_only=True, mmap=True)
    config = p["config"]["model"]
    model = DinoVitStudentTeacher._build_backbone(config | {"grad_checkpointing": False})
    model.load_state_dict({key.removeprefix("backbone."): v for key, v in p["teacher"].items()}, strict=True)
    sources = [q["volume_path"] for q in p["config"]["dataset"]["datasets"]]
    release = dict(step=p["step"], sources=sources, attention=config.get("attention_mode", "dense"),
                   training_global_cube=config["global_crops_size"])
    return model.requires_grad_(False).eval().cuda(), release


@torch.inference_mode()
def sample_features(model, cubes, queries, patch_size):
    grid_size = SIDE // patch_size
    for j in range(0, len(cubes), 2):
        x = np.stack(list(normalization(cubes[j:j + 2]))).astype(np.float32)
        x = torch.from_numpy(x).cuda()[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = model.forward_features(x, view_kind="global")["x_norm_patchtokens"]
        t = F.normalize(t.float(), dim=-1)
        t = t.reshape(len(x), grid_size, grid_size, grid_size, 864).permute(0, 4, 1, 2, 3).contiguous()
        grid = torch.from_numpy(2 * (queries[j:j + len(x), ..., ::-1].copy() + 0.5) / SIDE - 1).cuda()
        f = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        yield f.permute(0, 2, 3, 4, 1).cpu()


def run():
    torch.set_num_threads(2)
    plan = json.loads((OUT / "dinovol_patch_plan.json").read_text())
    regions = np.load(WORK / "regions.npz", allow_pickle=False)
    coords, mask, label = [regions[k] for k in ("points", "mask", "ink")]
    ct = np.load(WORK / "stacks.npy", mmap_mode="r")
    roles = np.asarray([point["role"] for point in plan["rows"]])
    donor = roles == "donor"
    donor_y = label[donor][mask[donor]]
    records, checkpoints = [], []
    predictions = {}
    for size in (6, 8):
        model, provenance = open_backbone(size)
        start = time.monotonic()
        activations = torch.cat(list(sample_features(model, ct, coords, size)))
        donor_f = activations[donor, 1][mask[donor]]
        direction = F.normalize(F.normalize(donor_f[donor_y].mean(0), dim=0) -
                                F.normalize(donor_f[~donor_y].mean(0), dim=0), dim=0)
        scores = (activations @ direction).numpy()
        predictions[f"ps{size}"] = scores
        elapsed = time.monotonic() - start
        checkpoints.append(provenance | {"patch": size, "seconds": elapsed,
                                          "n": int(sum(x.numel() for x in model.parameters()))})
        for role in np.unique(roles[~donor]):
            test = roles == role
            accepted = mask[test]
            truth = label[test][accepted]
            rows = [r for i, r in enumerate(plan["rows"]) if test[i]]
            for i, shift in enumerate(DEPTHS):
                values = scores[test, i][accepted]
                records.append(dict(patch=size, group=str(role), depth_um=shift, pixels=int(len(truth)),
                                    prevalence=float(truth.mean()), blocks=len({tuple(r["block"]) for r in rows}),
                                    ap=float(average_precision_score(truth, values)),
                                    auc=float(roc_auc_score(truth, values))))
        del model, activations
        print("PS", size, "done", round(elapsed, 1), "s", flush=True)
    np.savez_compressed(OUT / "dinovol_patch_scores.npz", mask=mask, ink=label, **predictions)
    result = dict(checkpoints=checkpoints, source_labelled_pixels=int(len(donor_y)),
                  source_positive_pixels=int(donor_y.sum()), rows=records)
    (OUT / "dinovol_patch_results.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Released DINOvol PS6 and PS8 on physically matched native CT", "",
             "Both backbones processed identical unrotated 120³ native CT cubes and identical mesh points. "
             "Each model got its own signed ink prototype from the same labelled Paris 4 pixels at the exported surface. "
             "A prototype is the normalized difference between the unit ink and background class-mean embeddings. "
             "Trilinear interpolation samples normalized patch features at each UV pixel. No target labels fit the directions.", "",
             f"Paris 4 contributes {len(donor_y):,} donor labels, including {int(donor_y.sum()):,} marked ink pixels. "
             "Paris 4 held-out cubes are at least 600 µm from all donor cube centers. The two PHerc. 0841 groups "
             "are the earlier w00 diagnostic subset and the separate buffered 20260221022814 mesh subset. Their "
             "evaluation pixels are exactly paired across checkpoints. The axial offsets follow the previously fixed −57.6 µm setting "
             "and its 0/+57.6 µm controls. All input cubes use the same percentile-clipped robust normalization.", "",
             "The archived official shifted-window backend at commit 494c6b6 strictly loads both released checkpoints. "
             "PS6 has 5³-token windows with alternating shifts and a 240³ global crop in training. PS8 has dense attention "
             "and a 128³ global crop. Training inventories, steps, and attention differ. Paris 4 is exposed in both self-supervised "
             "pretraining inventories. PHerc. 0841 is absent from both documented inventories. "
             "[Released PS6](https://huggingface.co/scrollprize/dinovol_v2_ps6_step032350) · "
             "[Released PS8](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500) · "
             "[Official archived backend](https://github.com/ScrollPrize/dinovol/tree/494c6b666318b91d0474021ddbee6562059e3a86)", "",
             "| Held-out set | Offset (µm) | Certainty pixels | Blocks | AP prevalence | PS6 AP / AUC | PS8 AP / AUC |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    methods = {(row["group"], row["depth_um"], row["patch"]): row for row in records}
    for name in sorted({row["group"] for row in records}):
        for offset in DEPTHS:
            a, b = (methods[name, offset, k] for k in (6, 8))
            lines.append(f"| {name} | {offset:+.1f} | {a['pixels']:,} | {a['blocks']} | {a['prevalence']:.3f} |"
                         f" {a['ap']:.3f} / {a['auc']:.3f} | {b['ap']:.3f} / {b['auc']:.3f} |")
    lines += ["", "[Geometry and split](dinovol_patch_plan.json) · [Full data and provenance](dinovol_patch_results.json)", ""]
    (OUT / "dinovol_patch_results.md").write_text("\n".join(lines) + "\n")


def paired_summary():
    from dino_confirm0841 import ap_ranker

    plan = json.loads((OUT / "dinovol_patch_plan.json").read_text())
    scores = np.load(OUT / "dinovol_patch_scores.npz", allow_pickle=False)
    rows = plan["rows"]
    roles = np.asarray([row["role"] for row in rows])
    findings = []
    for role in sorted(set(roles) - {"donor"}):
        sel = np.flatnonzero(roles == role)
        mask = scores["mask"][sel]
        y = scores["ink"][sel][mask]
        spatial = {}
        ids = [spatial.setdefault(tuple(rows[i]["block"]), len(spatial)) for i in sel]
        blocks = np.broadcast_to(np.asarray(ids)[:, None, None], mask.shape)[mask]
        n = len(spatial)
        rng = np.random.default_rng(20261120)
        reps = rng.multinomial(n, np.full(n, 1 / n), size=2000)
        for index, depth in enumerate(DEPTHS):
            a, b = (scores[key][sel, index][mask] for key in ("ps6", "ps8"))
            classify6, classify8 = ap_ranker(a, y), ap_ranker(b, y)
            delta = []
            for rep in reps:
                weights = rep[blocks].astype(float)
                v = classify6(weights) - classify8(weights)
                if np.isfinite(v):
                    delta.append(v)
            estimate = float(average_precision_score(y, a) - average_precision_score(y, b))
            findings.append(dict(group=role, depth_um=depth, blocks=n, ap_ps6_minus_ps8=estimate,
                                 interval=np.quantile(delta, [0.025, 0.975]).tolist(), draws=len(delta)))
    (OUT / "dinovol_patch_paired.json").write_text(json.dumps(findings, indent=2) + "\n")
    report = OUT / "dinovol_patch_results.md"
    marker = "\n## Paired AP differences\n"
    headings = ["", "## Paired AP differences", "",
                "The interval uses 2,000 draws of paired 384-pixel spatial blocks within each held-out set. "
                "Only draws containing marked ink contribute to the interval.", "",
                "| Held-out set | Offset (µm) | PS6 − PS8 AP | 95% interval |",
                "| --- | --- | --- | --- |"]
    for rec in findings:
        lo, hi = rec["interval"]
        headings.append(f"| {rec['group']} | {rec['depth_um']:+.1f} | "
                        f"{rec['ap_ps6_minus_ps8']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    headings += ["", "[Paired draws and estimates](dinovol_patch_paired.json)", ""]
    report.write_text(report.read_text().split(marker, 1)[0] + "\n".join(headings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "all", "stats"))
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("run", "all"):
        run()
    if args.stage in ("all", "stats"):
        paired_summary()
