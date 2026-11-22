"""Mirror-averaged, budget-matched arrangement search. See outputs/depthscan/ocr_search_protocol.md."""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/depthscan"
sys.path.insert(0, str(ROOT / "code/letters_truth"))
import letterseg

SIZES = (1024, 1536)
N_SHUFFLES = 31


def grid(mask, size):
    h, w = mask.shape
    best = []
    for dy in range(0, size, 256):
        for dx in range(0, size, 256):
            positions = [(y, x) for y in range(dy, h - size + 1, size)
                         for x in range(dx, w - size + 1, size)
                         if mask[y:y + size, x:x + size].mean() >= 0.9]
            if len(positions) > len(best):
                best = positions
    return best


def permutations(y, x):
    rng = np.random.default_rng([20261120, y, x])
    positions = np.arange(64).reshape(8, 8)
    left = positions[:, :4].ravel()
    right = positions[:, 4:][:, ::-1].ravel()
    bank = [positions.ravel()]
    for _ in range(N_SHUFFLES):
        pairs = rng.permutation(32)
        swap = rng.integers(2, size=32).astype(bool)
        p = np.empty(64, dtype=int)
        p[left] = np.where(swap, right[pairs], left[pairs])
        p[right] = np.where(swap, left[pairs], right[pairs])
        bank.append(p)
    return np.stack(bank)


def centres(net, frames):
    # The class and ink heads do not feed the centre head.
    def up(x, skip):
        return torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                        align_corners=False), skip), dim=1)

    s = net.stem((frames.repeat(1, 3, 1, 1) - 0.45) / 0.25)
    e1 = net.l1(net.pool(s))
    e2 = net.l2(e1)
    e3 = net.l3(e2)
    e4 = net.l4(e3)
    d = net.d4(up(e4, e3))
    d = net.d3(up(d, e2))
    return net.ctr(net.d2(up(d, e1)))


@torch.inference_mode()
def score_frame(net, array, y, x, size, device, batch, origin=None):
    tile = torch.tensor(array[y:y + size, x:x + size], device=device).float()[None, None]
    if array.dtype == np.uint8:
        tile /= 255
    tile = F.adaptive_avg_pool2d(tile, 1024)
    small = F.adaptive_avg_pool2d(tile, 192)
    ranked = letterseg.pages.soft_rank(small)
    # All 8-by-8 block boundaries coincide at both resolutions. Soft rank
    # commutes with these permutations, so rank once per original frame.
    blocks = ranked.reshape(8, 24, 8, 24).permute(0, 2, 1, 3).reshape(64, 24, 24)
    p = torch.as_tensor(permutations(*(origin or (y, x))), device=device)
    images = blocks[p].reshape(-1, 8, 8, 24, 24).permute(0, 1, 3, 2, 4).reshape(-1, 1, 192, 192)
    images = torch.cat((images, images.flip(-1)))
    strength = []
    for q in images.split(batch):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = centres(net, q.to(memory_format=torch.channels_last))
        strength.append(logits.float().sigmoid().flatten(1).topk(40).values.mean(1))
    return torch.cat(strength).reshape(2, -1).mean(0).cpu().numpy()


def inputs(stage):
    if stage in ("native", "native_control"):
        areas = json.loads((OUT / "native1451_protocol.json").read_text())
        found = {}
        for name, area in areas.items():
            if (name == "pherc0841") != (stage == "native_control"):
                continue
            folder = ROOT / "data/native1451" / name
            maps = []
            for um in area["centers_um"]:
                k = int(round(um / 2.4))
                for order in ("up", "down"):
                    maps.append(dict(model="hecate", order=order, k_centre=k,
                                     origin=(area["y"], area["x"]), index=None,
                                     path=str(folder / f"hecate_{k:+d}_{order}.npy")))
            found[name] = (None, maps)
        return found
    if stage == "1451":
        src = json.loads((OUT / "frozen1451/manifest.json").read_text())["surfaces"]
        return {unit: (ROOT / item["valid_path"], item["maps"]) for unit, item in src.items()}
    scan = ROOT / "data/pherc1447_scan"
    depths = json.loads((scan / "offsets.json").read_text())["k_centre"]
    chosen = (-3.5, -0.5, 2.5, 32.5, 35.5, 38.5)
    maps = [dict(model="argus", order=order, k_centre=k, path=str(scan / f"maps_{order}.npy"),
                 index=depths.index(k)) for order in ("up", "down") for k in chosen]
    return {"w058": (scan / "valid.npy", maps)}


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def run(args):
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    net = letterseg.LetterSeg(load=False).eval()
    net.load_state_dict(torch.load(OUT.parent / "letterseg/foldA.pt", weights_only=True, map_location="cpu"))
    net.to(device=device, memory_format=torch.channels_last)
    for unit, (mask_path, maps) in inputs(args.stage).items():
        if mask_path is None:
            grids = {1024: [(0, 0)]}
            shape = (1024, 1024)
        else:
            mask = np.load(mask_path, mmap_mode="r")
            grids = {size: grid(mask, size) for size in SIZES}
            shape = mask.shape
        for m in maps:
            k, model, order = m["k_centre"], m["model"], m["order"]
            out = OUT / "ocr_search" / args.stage / f"{unit}_{model}_{order}_{k:+.1f}.json"
            if out.is_file() or (args.model and model != args.model):
                continue
            path = ROOT / m["path"]
            if args.ready_only and not path.is_file():
                continue
            deadline = time.monotonic() + args.wait_input
            if not path.is_file() and args.wait_input:
                print(f"Waiting for {path.name}", flush=True)
            while not path.is_file() and time.monotonic() < deadline:
                time.sleep(5)
            raw = np.load(path, mmap_mode="r")
            a = raw if m["index"] is None else raw[m["index"]]
            expected_dtype = np.float32 if mask_path is None else np.uint8
            if a.dtype != expected_dtype or a.shape != shape:
                raise ValueError(f"Unexpected map encoding or size in {m['path']}")
            if mask_path is None and not (0 <= a.min() and a.max() <= 1):
                raise ValueError(f"Native map contains invalid probabilities in {path}")
            rows = []
            for size, positions in grids.items():
                vals = np.stack([score_frame(net, a, y, x, size, device, args.batch, m.get("origin"))
                                 for y, x in positions])
                rows.append(dict(size=size, yx=[m["origin"]] if "origin" in m else positions,
                                 strengths=vals.tolist()))
            atomic_json(out, dict(unit=unit, model=model, order=order, k=k, rows=rows))
            print(out.name, flush=True)


def summarize(stage):
    expected = sum(len(maps) for _, maps in inputs(stage).values())
    paths = sorted((OUT / "ocr_search" / stage).glob("*.json"))
    if len(paths) != expected:
        raise RuntimeError(f"{stage} has {len(paths)} of {expected} map batches")
    rows = []
    plane_um = 2.4 if stage in ("native", "native_control") else 9.6
    for path in paths:
        m = json.loads(path.read_text())
        for item in m.pop("rows"):
            strength = np.asarray(item["strengths"])
            contrasts = (strength - strength.mean(axis=1, keepdims=True)) * strength.shape[1] / (strength.shape[1] - 1)
            best = np.argmax(contrasts[:, 0])
            rows.append(dict(**m, center_um=round(m["k"] * plane_um, 3),
                             size=item["size"], n=len(contrasts), yx=item["yx"][best],
                             mean=contrasts.mean(0).tolist(), peak=contrasts.max(0).tolist()))

    def result(subset, metric):
        scores = np.array([row[metric] for row in subset])
        selected = subset[np.argmax(scores[:, 0])]
        mx = scores.max(axis=0)
        return dict(setting={k:v for k,v in selected.items() if k not in ("mean","peak")},
                    score=float(mx[0]), rearranged_max=float(mx[1:].max()),
                    rearranged_p95=float(np.quantile(mx[1:], 0.95)),
                    rank=1 + int((mx[1:] >= mx[0]).sum()), layouts=len(mx))

    groups = {"all": rows}
    if stage == "controls":
        groups.update(near_correct=[r for r in rows if abs(r["k"]) < 4 and r["order"] == "up"],
                      near_reversed=[r for r in rows if abs(r["k"]) < 4 and r["order"] == "down"],
                      far_both=[r for r in rows if abs(r["k"]) > 30])
    elif stage == "native_control":
        groups.update({d:[r for r in rows if r["order"] == d] for d in ("up","down")})
    else:
        groups.update({model: [r for r in rows if r["model"] == model]
                       for model in sorted({r["model"] for r in rows})})
    for size in sorted({r["size"] for r in rows}):
        groups[f"size_{size}"] = [r for r in rows if r["size"] == size]
    summary = {key:{metric:result(sub, metric) for metric in ("mean", "peak")} for key, sub in groups.items()}
    winner = summary["all"]["mean"]["setting"]
    other = next(r for r in rows if all(r[k] == winner[k] for k in ("unit","model","size","k"))
                 and r["order"] != winner["order"])
    summary["opposite_order_mean_at_winner"] = other["mean"][0]
    setting_table = []
    for row in rows:
        means, peaks = np.asarray(row["mean"]), np.asarray(row["peak"])
        setting_table.append(dict(surface=row["unit"], model=row["model"], center_um=row["center_um"],
                                  order=row["order"], size_px=row["size"], frames=row["n"],
                                  mean=means[0], mean_rearranged_max=means[1:].max(),
                                  peak=peaks[0], peak_rearranged_max=peaks[1:].max(),
                                  peak_row=row["yx"][0], peak_col=row["yx"][1]))
    with (OUT / "ocr_search" / f"{stage}_settings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=setting_table[0])
        writer.writeheader()
        writer.writerows(setting_table)
    atomic_json(OUT / "ocr_search" / f"{stage}_summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("controls", "1451", "native", "native_control"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--wait-input", type=int, default=0, help="Seconds to wait for each atomically published map")
    parser.add_argument("--ready-only", action="store_true", help="Score currently available inputs and exit")
    parser.add_argument("--model", choices=("argus", "ink9um", "tequila"))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.stage)
    else:
        run(args)
