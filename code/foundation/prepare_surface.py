"""Build a deterministic patch manifest and compact NHWD uint8 CT cache."""
import json
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/foundation"
DONOR = ROOT / "data/studio-training-data/donor-studio-resunet-scratch-20260926"
SIZE = 128
TARGETS = {"PHerc0841": ["pherc0841_w00"],
           "PHerc1447": ["pherc1447_ymn_w058", "pherc1447_ymn_w060"]}
UNLABELED = {"PHerc0139": "pherc0139_w034", "PHerc0172": "pherc0172_seg4",
             "PHerc0211": "pherc0211_lines123", "PHerc0343": "pherc0343_w047",
             "PHercMAN5": "man5_MAN5_025901", "PHercMANBp": "manbp_w0_010446"}


def mapped(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r")


def main():
    rng = np.random.default_rng(71932)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"size": SIZE, "eval_core": [32, 96], "train": [], "eval": [], "ssl": []}
    arrays = {key: [] for key in ("train_ct", "train_label", "eval_ct", "eval_label", "ssl_ct")}
    rows = json.loads((DONOR / "data.json").read_text())["segments"]
    for obj, prefix in [("PHerc0814", "full-814-native-acw"), ("PHerc0009B", "full-9b-")]:
        candidates = sorted(r["id"] for r in rows if r["scroll"] == obj and r["role"] == "train"
                            and r["id"].startswith(prefix) and r["tiles"] >= 4)
        rng.shuffle(candidates)
        accepted = 0
        for seg in candidates:
            path = DONOR / "prepared" / seg
            tile_xy, labels, ct = [mapped(path, k) for k in ("tiles", "labels", "ct-tiles")]
            options = []
            for tile in rng.permutation(len(ct))[:48]:
                y0, x0 = map(int, tile_xy[tile])
                for dy in range(0, 512, SIZE):
                    for dx in range(0, 512, SIZE):
                        y, x = y0 + dy, x0 + dx
                        lab = labels[y:y+SIZE, x:x+SIZE]
                        if lab.shape == (SIZE, SIZE) and np.count_nonzero(lab) >= 128:
                            options.append((int(tile), dy, dx, y, x))
            if len(options) < 12:
                continue
            for i in rng.permutation(len(options))[:32]:
                tile, dy, dx, y, x = options[i]
                manifest["train"].append(dict(object=obj, segment=seg, tile=tile, dy=dy, dx=dx,
                                              y=y, x=x, size=SIZE, low=(accepted == 0)))
                arrays["train_ct"].append(np.array(ct[tile, dy:dy+SIZE, dx:dx+SIZE]))
                arrays["train_label"].append(np.array(labels[y:y+SIZE, x:x+SIZE]))
            accepted += 1
            if accepted == 10:
                break
        assert accepted == 10, (obj, accepted)
    for obj, segments in TARGETS.items():
        for seg in segments:
            path = ROOT / "data" / seg
            ct, mask, valid, labels = [mapped(path, k) for k in ("ct96","mask96","valid96","lab96")]
            h, w = ct.shape[:2]
            options = []
            for y in range(0, h-SIZE+1, SIZE):
                for x in range(0, w-SIZE+1, SIZE):
                    s = np.s_[y+32:y+96,x+32:x+96]
                    if np.count_nonzero(mask[s].astype(bool) & valid[s].astype(bool)) >= 64:
                        options.append((y,x))
            for i in sorted(rng.permutation(len(options))[:96]):
                y,x = options[i]
                s = np.s_[y:y+SIZE,x:x+SIZE]
                lab = np.where(mask[s].astype(bool) & valid[s].astype(bool),
                               1 + (labels[s] > .5).astype(np.uint8), 0)
                manifest["eval"].append(dict(object=obj,segment=seg,y=y,x=x,size=SIZE))
                arrays["eval_ct"].append(np.array(ct[s]))
                arrays["eval_label"].append(lab)
    for obj, seg in UNLABELED.items():
        path = ROOT / "data" / seg
        ct, valid = mapped(path, "ct96"), mapped(path, "valid96")
        h,w=ct.shape[:2]
        positions=set()
        for _ in range(50000):
            y,x = int(rng.integers(h//SIZE))*SIZE,int(rng.integers(w//SIZE))*SIZE
            if (y,x) in positions or np.mean(valid[y:y+SIZE:8,x:x+SIZE:8] > 0) < .99:
                continue
            positions.add((y,x))
            manifest["ssl"].append(dict(object=obj,segment=seg,y=y,x=x,size=SIZE))
            arrays["ssl_ct"].append(np.array(ct[y:y+SIZE,x:x+SIZE]))
            if len(positions) == 192:
                break
        print(obj, len(positions), flush=True)
    with tempfile.TemporaryDirectory(dir=OUT) as staging:
        staging=Path(staging)
        for key, values in arrays.items():
            np.save(staging/(key+".npy"),np.stack(values))
        (staging/"manifest.json").write_text(json.dumps(manifest,indent=1))
        for key in arrays:
            (staging/(key+".npy")).replace(OUT/(key+".npy"))
        (staging/"manifest.json").replace(OUT/"manifest.json")
    print({k:len(v) for k,v in arrays.items()}, flush=True)

if __name__=="__main__":
    main()
