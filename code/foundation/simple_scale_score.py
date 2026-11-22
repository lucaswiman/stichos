"""Score independently selected continuations on the original registered CT benchmarks."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from original_crackle_data import OUT as ORIGINAL, readcase
from original_crackle_model import features, scan
from original_crackle_raw import original, warp
from raw_sheet_ink import OFFSETS, PRIOR
from raw_sheet_model import DATA, OUT, ROOT, normalize
from simple_scale import ARMS, RUN, make_model
from train_cubes import write_json

SEEDS = {"crackle": (0, 1), "face": (38, 81)}
ALL = ("original", *ARMS)


def lock():
    records, preferred = {}, {}
    for task, seeds in SEEDS.items():
        by_arm = {}
        for arm in ARMS:
            entries = []
            for seed in seeds:
                tag = f"{task}_{arm}_{seed}"
                run = json.loads((RUN / (tag + ".json")).read_text())
                assert run["history"][-1]["step"] == run["steps"]
                selected = max(run["history"], key=lambda h: h["validation_ap"])
                assert selected["step"] == run["selected"]
                digest = hashlib.sha256((RUN / (tag + ".pt")).read_bytes()).hexdigest()
                entries.append(dict(seed=seed, step=selected["step"], ap=selected["validation_ap"], sha256=digest))
            by_arm[arm] = entries
        preferred[task] = max(ARMS, key=lambda arm: np.mean([e["ap"] for e in by_arm[arm]]))
        records[task] = by_arm
    write_json(RUN / "selection.json", dict(preferred=preferred, runs=records))
    return preferred


def ensemble(task, arm):
    models = []
    for seed in SEEDS[task]:
        m = make_model(task, seed, arm)
        if arm != "original":
            m.load_state_dict(torch.load(RUN / f"{task}_{arm}_{seed}.pt", weights_only=True))
        models.append(m.eval())
    return models


def differences(scores):
    """Inputs are aligned group estimates; bootstrap complete units."""
    rng = np.random.default_rng(11893)
    n = len(scores["original"])
    draws = rng.integers(n, size=(8000, n))
    def stat(v):
        return [float(v.mean()), *np.quantile(v[draws].mean(1), [.025, .975]).tolist()]
    out = {}
    for arm, values in scores.items():
        v = np.array(values)
        out[arm] = {"mean":stat(v), "groups":v.tolist(),
                    "vs_original":stat(v - scores["original"]), "vs_longer":stat(v - scores["longer"])}
    return out


def regional(values, names):
    return np.array([values[names == n].mean() for n in np.unique(names)])


def pair_scores(raw):
    scores = raw.reshape(-1, 3)
    diff = scores[:, 0] - scores[:, 2]
    return (diff > 0) + .5 * (diff == 0)


def rolled_features():
    rows = json.loads((ROOT / "data/crackle/transformer/test.json").read_text())
    regions, patches, offsets = [], [], []
    for name in sorted({r["name"] for r in rows if r["name"].startswith("pilot")}):
        centers = np.array([r["yx"] for r in rows if r["name"] == name])
        regions.extend([name] * len(centers))
        coords = np.rint((centers.reshape(-1, 2) + .5) * 1.2 - .5).astype(int)
        src = np.load(ROOT / "outputs/scorer_loss" / name / "s1_ds4_16pl.npy", mmap_mode="r")
        image = cv2.resize(src[:, :, 7], None, fx=1.2, fy=1.2, interpolation=cv2.INTER_CUBIC)
        x = np.pad(features(image), ((0, 0), (16,48), (16,48)), mode="reflect")
        unique, ids = np.unique(coords // 32 * 32, return_inverse=True, axis=0)
        offsets.extend(np.column_stack((ids + len(patches), coords % 32 + 16)))
        patches.extend([x[:, y:y+64, z:z+64].copy() for y,z in unique])
    return np.stack(patches), np.array(offsets), np.array(regions)


@torch.inference_mode()
def sparse_scan(models, x, index):
    outputs = []
    for start in range(0, len(x), 48):
        v = torch.from_numpy(x[start:start+48]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = sum(m(v.rot90(k, (-2, -1))).float().sigmoid().rot90(-k, (-2, -1))
                    for k in range(4) for m in models) / (4 * len(models))
        outputs.append(p.cpu().numpy())
    return np.concatenate(outputs)[tuple(index.T)]


def crackle(preferred):
    x, index, names = rolled_features()
    result = {"regions":np.unique(names).tolist(), "pairs":len(names)}
    scores, groups, history, reserved = {}, {}, {}, {}
    raw = original()
    registration = json.loads((ORIGINAL / "native_registration.json").read_text())
    refs = {k:dict(np.load(ORIGINAL / f"{k}_native_map.npz")) for k in ("pi", "sigma")}
    inv = json.loads((ORIGINAL / "inventory.json").read_text())
    test = {k:readcase(k) for k in sorted(inv) if k.startswith("s5")}
    for arm in ALL:
        models = ensemble("crackle", arm)
        scores[arm] = sparse_scan(models, x, index)
        if arm == "original":
            archived = np.load(DATA / "crackle_sites.npz")["crackle"]
            result["original_max_score_difference"] = float(np.max(np.abs(scores[arm]-archived)))
            assert np.array_equal(pair_scores(scores[arm]), pair_scores(archived))
        groups[arm] = regional(pair_scores(scores[arm]), names)
        full = np.mean([scan(m, raw) for m in models], axis=0)
        history[arm] = {}
        for name, ref in refs.items():
            p = warp(full, registration[name]["affine"], ref["reference"].shape)
            mask = ref["eligible"]
            history[arm][name] = float(roc_auc_score(ref["reference"][mask], p[mask]))
            if arm == preferred:
                np.savez_compressed(RUN / f"{name}_preferred.npz", score=p, image=ref["image"],
                                    reference=ref["reference"], eligible=mask)
        ap = []
        for im, y in test.values():
            pred = np.mean([scan(m, im) for m in models], axis=0)
            ap.append(float(average_precision_score(y[12:-12, 12:-12].ravel()>0,
                                                    pred[12:-12, 12:-12].ravel())))
        reserved[arm] = np.array(ap)
        print("crackle", arm, groups[arm].mean(), history[arm], np.mean(ap), flush=True)
    result.update(pairs_by_region=differences(groups), historical_auroc=history,
                  reserved_images=list(test), reserved_ap=differences(reserved))
    write_json(RUN / "texture_results.json", result)
    return scores, names


@torch.inference_mode()
def writing_face(raw_crackle, names):
    split = json.loads((OUT / "adapt_recto_split.json").read_text())
    geom = json.loads((OUT / "usable.json").read_text())
    x = np.load(DATA / "crackle_sites.npz")
    assert x["ok"].reshape(-1,3)[:,[0,2]].all()
    raw, normals = x["x"], x["n"]
    off = OFFSETS[None,:,None] * normals[:,None,:] / 8
    grid = torch.tensor(2*off[:,:,::-1].copy()/36, device="cuda", dtype=torch.float32)[:,:,None,None,:]
    scores, gaps, gated = {}, {}, {}
    for arm in ALL:
        models = ensemble("face", arm)
        for is_face, files, output in [(True, split["test"], scores), (False, geom["test"], gaps)]:
            metric = average_precision_score if is_face else roc_auc_score
            row = []
            for name in files:
                folder, label = ("recto", "recto") if is_face else ("cubes", "labels")
                with np.load(DATA / folder / (name + ".npz")) as d:
                    ct, y = d["ct"], d[label]
                pred = []
                for start in range(0,len(ct),8):
                    v = normalize(torch.from_numpy(ct[start:start+8]).cuda().float()[:,None])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        fields = []
                        for m in models:
                            g, f, _ = m(v)
                            gap = g.float().softmax(1)[:,0]
                            fields.append((1-gap)*f[:,0].float().sigmoid() if is_face else gap)
                    pred.append(torch.stack(fields).mean(0).cpu().numpy())
                ix = np.s_[:,4:-4:3,4:-4:3,4:-4:3]
                ok = ct[ix]>0 if is_face else (ct[ix]>0)&(y[ix]>0)
                target = y[ix][ok] if is_face else y[ix][ok]==1
                row.append(float(metric(target,np.concatenate(pred)[ix][ok])))
            output[arm] = np.array(row)
        supports = []
        for start in range(0,len(raw),16):
            v = normalize(torch.from_numpy(raw[start:start+16]).cuda().float()[:,None])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = []
                for m in models:
                    g, f, _ = m(v)
                    surface = (1-g.float().softmax(1)[:,:1])*f.float().sigmoid()
                    p.append(F.grid_sample(surface,grid[start:start+len(v)],align_corners=False)[:,0,:,0,0])
            supports.extend(torch.stack(p).mean(0).cpu().numpy() @ PRIOR)
        gated[arm] = regional(pair_scores(raw_crackle * np.array(supports)), names)
        print("face", arm, scores[arm].mean(), gaps[arm].mean(), gated[arm].mean(), flush=True)
    write_json(RUN / "face_results.json", dict(test_cubes=split["test"], gap_cubes=geom["test"],
               ap=differences(scores), gap_auc=differences(gaps), gated_crackle=differences(gated)))


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    selected = lock()
    print("validation selection", selected, flush=True)
    raw_scores, names = crackle(selected["crackle"])
    writing_face(raw_scores["original"], names)

