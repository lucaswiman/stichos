"""Run frozen Tequila and Ink9um on the three cached PHerc. 1451 slabs.

Run with `.venv/bin/python -I code/depthscan/frozen1451.py`. The manifest
specifies all maps before inference and points to the existing Argus maps.
Each new map is published atomically and can be reused on restart.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/pherc1451_scan"
MAPS = ROOT / "data/frozen1451"
RESULTS = ROOT / "outputs/depthscan/frozen1451"
SURFACES = {
    "w1451_11": (-2.5, 0.5, 3.5),
    "t3h_00": (-3.5, -0.5, 2.5),
    "t3yb_12": (-3.5, -0.5, 2.5),
}
CHECKPOINTS = {
    "tequila": "models/tequila/production/four_scrolls_scan_transfer_seed42.pth",
    "ink9um": "models/ink9um/hybrid_3d2d-seed42/step-075000.pth",
}
TILE = 128
STRIDE = 64
FRAME = 1024
FRAME_STRIDE = 512
FRAME_COVERAGE = 0.90


def manifest():
    """The fixed candidate set, with one source path and optional index per map."""
    surfaces = {}
    for unit, centers in SURFACES.items():
        valid = np.load(CACHE / f"{unit}_valid.npy")
        assert valid.ndim == 2 and valid.dtype == np.bool_
        h, w = valid.shape
        offsets = json.loads((CACHE / f"{unit}_offsets.json").read_text())
        cached_scores = json.loads((RESULTS.parent / f"any_{unit}.json").read_text())
        assert offsets["k_centre"] == cached_scores["k_centre"]
        frames = [
            [y, x]
            for y in range(0, h - FRAME + 1, FRAME_STRIDE)
            for x in range(0, w - FRAME + 1, FRAME_STRIDE)
            if valid[y:y + FRAME, x:x + FRAME].mean() >= FRAME_COVERAGE
        ]
        assert len(frames) == cached_scores["frames"]
        candidates = []
        for center in centers:
            index = offsets["k_centre"].index(center)
            for order in ("up", "down"):
                for model in ("argus", *CHECKPOINTS):
                    is_cached = model == "argus"
                    path = (
                        CACHE / f"{unit}_maps_{order}.npy" if is_cached else
                        MAPS / f"{unit}_{model}_{order}_k{center:+.1f}.npy"
                    )
                    if is_cached and not path.is_file():
                        raise FileNotFoundError(path)
                    row = dict(
                        model=model, order=order, k_centre=center, depth_um=center * 9.6,
                        slab_start=offsets["i0"][index], path=str(path.relative_to(ROOT)),
                        index=index if is_cached else None,
                    )
                    if is_cached:
                        scores = cached_scores["per"][order][index]["lsA_frames"]
                        assert len(scores) == len(frames)
                        row["cached_fold_a_scores"] = scores
                    candidates.append(row)
        surfaces[unit] = dict(
            valid_path=str((CACHE / f"{unit}_valid.npy").relative_to(ROOT)),
            shape=[h, w], valid_pixels=int(valid.sum()), frames_yx=frames, maps=candidates,
        )
    return dict(
        pixel_size_um=9.6, dtype="uint8", probability_divisor=255, frame_size=FRAME,
        frame_stride=FRAME_STRIDE, frame_min_valid_fraction=FRAME_COVERAGE,
        external_tile=TILE, external_stride=STRIDE, cached_argus_tile=256,
        cached_argus_stride=128, checkpoints=CHECKPOINTS, surfaces=surfaces,
    )


class TileGrid:
    def __init__(self, valid, torch):
        self.torch = torch
        padded = np.pad(valid, TILE, mode="reflect")
        h, w = padded.shape
        self.shape = padded.shape
        self.valid = torch.from_numpy(valid).cuda()
        self.positions = [
            (y, x)
            for y in range(0, h - TILE + 1, STRIDE)
            for x in range(0, w - TILE + 1, STRIDE)
            if padded[y:y + TILE, x:x + TILE].any()
        ]
        weight = np.hanning(TILE + 2)[1:-1].astype(np.float32)
        self.weight = torch.from_numpy(np.outer(weight, weight)).cuda()
        self.weight_sum = torch.zeros(self.shape, device="cuda")
        for y, x in self.positions:
            self.weight_sum[y:y + TILE, x:x + TILE] += self.weight
        self.weight_sum.clamp_min_(1e-6)

    def predict(self, slab, order, model, normalize, batch_size):
        torch = self.torch
        depth = torch.from_numpy(np.array(slab)).cuda()
        if order == "down":
            depth = depth.flip(0)
        padded = torch.nn.functional.pad(depth.float(), (TILE,) * 4, mode="reflect").byte()
        padded = torch.cat((padded, padded[-1:]))
        accum = torch.zeros(self.shape, device="cuda")
        for start in range(0, len(self.positions), batch_size):
            positions = self.positions[start:start + batch_size]
            tiles = torch.stack([
                padded[:, y:y + TILE, x:x + TILE] for y, x in positions
            ]).float()
            normalized = normalize(tiles[:, None])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(normalized)
            probs = logits[:, 0].float().sigmoid()
            for (y, x), patch in zip(positions, probs):
                accum[y:y + TILE, x:x + TILE] += patch * self.weight
        h, w = self.valid.shape
        accum /= self.weight_sum
        out = accum[TILE:TILE + h, TILE:TILE + w]
        return ((out * 255).round().byte() * self.valid).cpu().numpy()


def run_maps(plan, batch_size):
    sys.path.insert(0, str(ROOT / "code/llm_labels"))
    import torch
    import teacher_model

    start = time.monotonic()
    MAPS.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        models = {name: teacher_model.load(ROOT / path) for name, path in CHECKPOINTS.items()}
        for unit, surface in plan["surfaces"].items():
            pending = [row for row in surface["maps"] if not (ROOT / row["path"]).exists()]
            if not pending:
                continue
            grid = TileGrid(np.load(ROOT / surface["valid_path"]), torch)
            slab = np.load(CACHE / f"{unit}_slab.npy", mmap_mode="r")
            print(f"{unit}: {len(grid.positions)} tiles per map, {len(pending)} maps", flush=True)
            for row in pending:
                before = time.monotonic()
                index = row["slab_start"]
                assert slab[index:index + 16].shape == (16, *surface["shape"])
                out = grid.predict(
                    slab[index:index + 16], row["order"], models[row["model"]],
                    teacher_model.robust_mad, batch_size,
                )
                path = ROOT / row["path"]
                temp = path.with_suffix(".partial.npy")
                np.save(temp, out)
                temp.replace(path)
                elapsed = time.monotonic() - before
                print(f"{path.name} {elapsed:.1f}s ({len(grid.positions) / elapsed:.0f} tiles/s), "
                      f"total {time.monotonic() - start:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    plan = manifest()
    RESULTS.mkdir(parents=True, exist_ok=True)
    final = RESULTS / "manifest.json"
    temp = final.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(plan, indent=2) + "\n")
    temp.replace(final)
    if not args.manifest_only:
        run_maps(plan, args.batch_size)


if __name__ == "__main__":
    main()
