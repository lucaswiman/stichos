"""Scale the passing cubic outpainting recipe in update count and source coverage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cubes import DATA, OUT, atomic, load_transfer, write_json
from train_transformer import Completion, ReconstructionDecoder, VolumeTransformer, pretrain, validate
from transformer_transfer import fit_transfer


CACHE = DATA / "outpaint_slabs"
FAMILIES = {"expanded": (True, 1600), "long": (False, 6400), "expanded_long": (True, 6400)}


def slabs(record, catalog):
    from ct_cubes import Grid, chosen_volume, origin, save_npz
    name, _, volume_id = record
    dest = CACHE / f"{name}.npz"
    if dest.exists():
        return
    volume, level, pitch = chosen_volume(catalog[name])
    if str(volume["id"]) != volume_id:
        raise ValueError(f"Different source acquisition for {name}")
    grid = Grid(DATA / "cache" / origin(volume) / str(level))
    with np.load(DATA / "corpus" / f"{name}.npz") as f:
        keys = list(dict.fromkeys(tuple(v) for v in f["keys"]))
    images, is_val, geometry = [], [], []
    for index, key in enumerate(keys):
        chunk = grid.chunk(key)
        if chunk.shape != (128, 128, 128):
            raise ValueError(f"Unexpected source chunks for {name}")
        # Pick the scanner axis closest to the dominant CT gradient. Slabs remain
        # measured contiguous planes; their in-plane edges can cross papyrus layers.
        crop = ndimage.gaussian_filter(chunk[8:-8, 8:-8, 8:-8].astype(np.float32), 1.5)[::3, ::3, ::3]
        derivatives = np.stack(np.gradient(crop)).reshape(3, -1)
        eigenvalues, vectors = np.linalg.eigh(derivatives @ derivatives.T)
        normal = vectors[:, -1]
        axis = int(np.argmax(abs(normal)))
        aligned = np.moveaxis(chunk, axis, 0)
        for offset in (8, 32, 56, 80, 104):
            x = aligned[offset:offset + 16]
            if (x > 0).mean() < .95 or x.std() < 2:
                continue
            images.append(x.copy())
            is_val.append(index >= len(keys) - 2)
            geometry.append([*key, axis, offset, float(abs(normal[axis])),
                             float(eigenvalues[-1] / max(eigenvalues[-2], 1e-8))])
    if not images:
        raise ValueError(f"No usable native slabs for {name}")
    save_npz(dest, ct=np.stack(images), held=np.asarray(is_val), geometry=np.asarray(geometry), pitch=pitch)


def prepare():
    from ct_cubes import CAT
    from context_checks import unseen
    val_array, val_rows = OUT / "surface_val_ct.npy", OUT / "surface_val_coords.json"
    if not (val_array.exists() and val_rows.exists()):
        x, positions = unseen(json.loads((OUT / "manifest.json").read_text()))
        atomic(val_array, lambda f: np.save(f, x.cpu().numpy()))
        write_json(val_rows, positions)
    catalog = json.loads(CAT.read_text())["samples"]
    rows = json.loads((OUT / "cube_inventory.json").read_text())
    if len(rows) != 32 or any(r[0] in {"PHerc0841", "PHerc1447", "PHerc1451"} for r in rows):
        raise ValueError("Unexpected training inventory")
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda r: slabs(r, catalog), rows))


def run(seeds, root, cache):
    manifest, data = load_transfer(root)
    original = torch.from_numpy(np.load(root / "ssl_ct.npy")).permute(0, 3, 1, 2)[:, None]
    owners = np.array([v["object"] for v in manifest["ssl"]])
    base_groups = [np.flatnonzero(owners == obj) for obj in sorted(set(owners))]
    registered_val = torch.from_numpy(np.load(root / "surface_val_ct.npy")).cuda()[:, None]
    val_owners = np.array([r["object"] for r in json.loads((root / "surface_val_coords.json").read_text())])
    train, native_groups, hold, hold_owners, inventory = [original], [], [], [], []
    offset = len(original)
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as f:
            ct, held = f["ct"], f["held"]
            selected = torch.from_numpy(ct[~held, None])
            if not len(selected):
                raise ValueError(f"No eligible training slabs for {path.stem}")
            train.append(selected)
            native_groups.append(np.arange(offset, offset + len(selected)))
            offset += len(selected)
            # The same-object wrong-context diagnostic needs two different slabs.
            # An unpaired holdout stays excluded from both training and this metric.
            if held.sum() >= 2:
                hold.append(torch.from_numpy(ct[held, None]))
                hold_owners.extend([path.stem] * int(held.sum()))
            inventory.append(dict(object=path.stem, pitch_um=float(f["pitch"]),
                                  train=len(selected), val=int(held.sum()),
                                  scored_val=int(held.sum()) if held.sum() >= 2 else 0))
    if len(native_groups) != 32:
        raise ValueError("Expected all eligible native sources")
    volumes = torch.cat(train).cuda()
    native_val = torch.cat(hold).cuda()
    del train, hold
    for seed in seeds:
        for family, (expand, steps) in FAMILIES.items():
            folder = OUT / f"transformer_scale_{family}"
            folder.mkdir(exist_ok=True)
            protocol = dict(family=family, seeds=[0,1,2], steps=steps, batch=8,
                source_mix=("half registered, half native slabs; uniform object within source" if expand
                            else "registered only, uniform object"), native_inventory=inventory if expand else [],
                registered_training=len(original), registered_holdout=len(registered_val),
                native_training=sum(r["train"] for r in inventory) if expand else 0,
                selection="8-cube outpainting selected using the original rolled-scroll target test",
                ink_steps=400, manifest_sha256=hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest())
            write_json(folder / "protocol.json", protocol)
            torch.manual_seed(seed)
            encoder = VolumeTransformer().cuda()
            # Repetition in this list represents source probabilities, not distinct data.
            groups = base_groups * len(native_groups) + native_groups * len(base_groups) if expand else base_groups
            seconds = pretrain(encoder, "outpaint", seed, folder, volumes, groups, registered_val, val_owners, steps=steps)
            record = folder / f"outpaint_{seed}_ssl.json"
            measured = json.loads(record.read_text())
            measured["training_examples"] = len(original) + protocol["native_training"]
            if "native_validation" not in measured:
                task = Completion("outpaint", encoder.patch_shape, volumes.device)
                decoder = ReconstructionDecoder(task.weight.shape[-1]).cuda()
                saved = torch.load(folder / f"outpaint_{seed}_ssl.pt", weights_only=True)
                decoder.load_state_dict(saved["decoder"])
                measured["native_validation"] = validate(task, encoder, decoder, native_val, np.array(hold_owners))
            write_json(record, measured)
            for low in (True, False):
                fit_transfer(encoder, "outpaint", seed, low, data, manifest, folder)
            if family == "expanded_long":
                torch.manual_seed(seed)
                scratch = VolumeTransformer().cuda()
                for low in (True, False):
                    fit_transfer(scratch, "matched", seed, low, data, manifest, folder, extra_seconds=seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared", action="store_true", help="Use an existing native-slab cache")
    parser.add_argument("--data-root", type=Path, default=OUT)
    parser.add_argument("--slab-cache", type=Path, default=CACHE)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if not args.prepared:
        prepare()
    if not args.prepare_only:
        run(args.seeds, args.data_root, args.slab_cache)
