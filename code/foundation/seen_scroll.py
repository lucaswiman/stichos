"""Pretrain on factorial combinations of unlabelled test-scroll CT, then adapt on donor ink."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import socket
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cubes import OUT, sample_ids, write_json
from train_transformer import BATCH, STEPS, VolumeTransformer, pretrain


ARMS = {
    "neither": ("reference0841", "reference1447"),
    "only0841": ("target0841", "reference1447"),
    "only1447": ("reference0841", "target1447"),
    "both": ("target0841", "target1447"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def locked_json(path, values):
    if path.exists() and json.loads(path.read_text()) != values:
        raise ValueError(f"Existing experiment differs from the requested configuration: {path}")
    write_json(path, values)


def as_stacks(path):
    a = np.load(path, allow_pickle=False)
    if a.ndim != 4 or a.shape[1:] != (128, 128, 16) or a.dtype != np.uint8:
        raise ValueError(f"Expected NHWD byte CT in {path}")
    return torch.from_numpy(a).permute(0, 3, 1, 2).unsqueeze(1)


def fresh(seed):
    torch.manual_seed(seed)
    return VolumeTransformer().cuda()


def train_encoders(args, manifest):
    base = as_stacks(args.data_root / "ssl_ct.npy")
    source = np.array([r["object"] for r in manifest["ssl"]])
    groups = [np.flatnonzero(source == obj) for obj in np.unique(source)]
    if len(groups) != 6 or len(source) != len(base) or set(source) & {"PHerc0841","PHerc1447"}:
        raise ValueError("Unexpected base pretraining inventory")
    variants = {slot: as_stacks(args.slots / (slot + ".npy")) for cols in ARMS.values() for slot in cols}
    validation = torch.from_numpy(np.load(args.data_root / "surface_val_ct.npy")).cuda()[:, None]
    owners = np.array([r["object"] for r in json.loads((args.data_root / "surface_val_coords.json").read_text())])
    for seed in args.seeds:
        for arm in args.arms:
            if arm == "random":
                continue
            slots = ARMS[arm]
            x, y = (variants[k] for k in slots)
            if len(x) != len(variants["target0841"]) or len(y) != len(variants["target1447"]):
                raise ValueError("A target and its replacement must have the same number of patches")
            corpus = torch.cat((base, x, y)).cuda()
            extra = [np.arange(len(base), len(base)+len(x)), np.arange(len(base)+len(x), len(corpus))]
            pools = [*groups, *extra]
            folder = args.run / arm
            # Replay the exact outpainting sampler; its axis flip uses no RNG.
            rng = np.random.default_rng(721 + seed)
            draws = np.asarray([sample_ids(pools, rng, BATCH) for _ in range(STEPS)])
            exposure = {}
            for label, group in zip([*np.unique(source), *slots], pools):
                selected = draws[np.isin(draws, group)]
                exposure[str(label)] = dict(draws=selected.size, eligible=len(group), distinct=len(np.unique(selected)))
            assert sum(v["draws"] for v in exposure.values()) == STEPS * BATCH
            write_json(folder / f"exposure_{seed}.json", dict(slots=exposure,
                       schedule_sha256=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()))
            pretrain(fresh(seed), "outpaint", seed, folder, corpus, pools, validation, owners)
            del corpus


def adapt(args, split):
    from seen_scroll_ink import fit_ink
    train_x = as_stacks(args.data_root / "train_ct.npy").cuda()
    train_y = torch.from_numpy(np.load(args.data_root / "train_label.npy")).cuda()
    test_x = as_stacks(args.data_root / "eval_ct.npy").cuda()
    for seed in args.seeds:
        for arm in args.arms:
            folder = args.run / arm
            encoder = fresh(seed)
            if arm != "random":
                checkpoint = torch.load(folder / f"outpaint_{seed}_ssl.pt", map_location="cpu", weights_only=True)
                encoder.load_state_dict(checkpoint["encoder"])
            for mode in ("head", "last"):
                fit_ink(encoder, mode, seed, train_x, train_y, test_x, split, folder, torch.device("cuda"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pretrain","adapt","all"), default="all")
    parser.add_argument("--data-root", type=Path, default=OUT)
    parser.add_argument("--slots", type=Path, default=OUT / "seen_scroll_data")
    parser.add_argument("--run", type=Path, default=OUT / "seen_scroll_run")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    parser.add_argument("--arms", choices=[*ARMS,"random"], nargs="+", default=[*ARMS,"random"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = json.loads((args.data_root / "manifest.json").read_text())
    split = json.loads((args.slots / "data.json").read_text())
    sets = [set(split[k]) for k in ("adapt_indices","calibration_indices")]
    if sets[0] & sets[1] or set.union(*sets) != set(range(len(manifest["train"]))):
        raise ValueError("Invalid donor split")
    segment_sets = [{manifest["train"][i]["segment"] for i in ix} for ix in sets]
    if segment_sets[0] & segment_sets[1] or {r["object"] for r in manifest["train"]} != {"PHerc0814","PHerc0009B"}:
        raise ValueError("Adaptation and calibration require separate donor regions")
    inputs = ("manifest.json","ssl_ct.npy","surface_val_ct.npy","surface_val_coords.json","train_ct.npy",
              "train_label.npy","eval_ct.npy")
    slot_inputs = ("data.json","reference0841.npy","reference1447.npy","target0841.npy","target1447.npy")
    protocol = dict(patch_shape=[8,8,8], encoder_blocks=6, heads=6, width=192,
        pretraining="surface outpainting; 6 common source groups plus two exchangeable exposure slots",
        slots=ARMS, pretrain_steps=STEPS, pretrain_batch=BATCH, primary="both vs arm excluding only the tested object",
        adaptations=["head","last"], adaptation_steps=1600, seeds=[0,1,2], test_objects=["PHerc0841","PHerc1447"],
        data_sha256={f:digest(args.data_root / f) for f in inputs} | {f"slot/{f}":digest(args.slots / f) for f in slot_inputs})
    # Tuple/list normalization keeps the immutable JSON comparable on restart.
    locked_json(args.run / "protocol.json", json.loads(json.dumps(protocol)))
    for seed in args.seeds:
        write_json(args.run / f"host_{seed}.json", dict(host=socket.gethostname(), arch=platform.machine(),
                   gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))
    if args.phase in ("pretrain","all"):
        train_encoders(args, manifest)
    if args.phase in ("adapt","all"):
        adapt(args, split)


if __name__ == "__main__":
    main()
