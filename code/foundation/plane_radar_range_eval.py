"""Estimate signed range to an ink mark from an intentionally displaced scan origin."""

import json

import numpy as np
from plane_radar_evaluate import summary
from plane_radar_range import RANGE
from plane_radar_scan import DATA, OUT, generator
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

POS = RANGE[4:-4]


def input_fields(v, dirs):
    groups = np.minimum((abs(dirs[:, 0, 0]) * 3).astype(int), 2)
    values = []
    for offset in (-4, -2, -1, 0, 1, 2, 4):
        idx = np.arange(4, len(RANGE) - 4) + offset
        for f in (v, v - gaussian_filter1d(v, 2, axis=1, mode="nearest")):
            for k in range(3):
                signal = f[:, idx][:, :, groups == k]
                values.extend([signal.mean(2), signal.std(2)])
    return np.stack(values, -1)


def train(x, t, rows, alpha):
    inp = x[rows].reshape(-1, x.shape[-1])
    mean = inp.mean(0)
    std = inp.std(0).clip(1e-6)
    model = Ridge(alpha=alpha * len(inp))
    model.fit((inp - mean) / std, t[rows].ravel())
    return ((x - mean) / std) @ model.coef_ + model.intercept_


def measure(z, true, regions):
    estimated = POS[z.argmax(2)]
    error = abs(estimated - true)
    move = np.sign(z[:, :, 9] - z[:, :, 7])
    start = abs(true)
    out = {}
    for i, cls in enumerate(("ink", "bare")):
        ok = start[:, i] > 19.2
        out[cls] = {
            "mae_um": summary(error[:, i], regions),
            "start_mae_um": summary(start[:, i], regions),
            "within_19p2": summary(error[:, i] <= 19.2, regions),
            "mae_change": summary(error[:, i] - start[:, i], regions),
            "first_step_toward": summary(move[ok, i] * true[ok, i] > 0, regions[ok]),
            "starts_for_direction": int(ok.sum()),
        }
    peaks = z.max(2)
    out["ink_over_bare_peak"] = summary(
        (peaks[:, 0] > peaks[:, 1]) + 0.5 * (peaks[:, 0] == peaks[:, 1]), regions
    )
    return out


def main(prefix=""):
    rows = json.loads((OUT / "windows.json").read_text())
    if prefix:
        rows = [r for r in rows if r["split"] == "calibration"] + json.loads(
            (OUT / (prefix + "windows.json")).read_text()
        )
        frozen = json.loads((OUT / "range.json").read_text())["fits"]
    fields = {k: [] for k in ("medium", "shuffled", "ct", "direct_model", "direct_ct")}
    truth, used = [], []
    for r in rows:
        with np.load(DATA / f"{r['name']}_range.npz") as z:
            if not z["valid"].all():
                continue
            used.append(r)
            truth.append(-z["jitter"])
            d, v = z["dirs"], z["medium"]
            offsets = generator("scramble-range:" + r["name"]).integers(
                3, len(RANGE) - 2, size=(2, 1, len(d))
            )
            wrong = np.take_along_axis(
                v, (np.arange(len(RANGE))[None, :, None] + offsets) % len(RANGE), axis=1
            )
            fields["medium"].append(input_fields(v, d))
            fields["shuffled"].append(input_fields(wrong, d))
            fields["ct"].append(
                np.concatenate(
                    [input_fields(z[k], d) for k in ("ct", "density")], axis=-1
                )
            )
            fields["direct_model"].append(v[:, 4:-4, 0])
            fields["direct_ct"].append(z["density"][:, 4:-4, 0])
    f = {k: np.stack(v) for k, v in fields.items()}
    true = np.stack(truth)
    regions = np.array([r["region"] for r in used])
    fit = np.array([i for i, r in enumerate(used) if r["split"] == "calibration"])
    test = np.array([i for i, r in enumerate(used) if r["split"] != "calibration"])
    base = np.exp(-0.5 * ((POS - true[:, :, None]) / 14.4) ** 2)
    predictions = {k: f[k] for k in ("direct_model", "direct_ct")}
    specs = {}
    for k in ("medium", "shuffled", "ct", "combined"):
        x = np.concatenate([f["medium"], f["ct"]], axis=-1) if k == "combined" else f[k]
        for task in ("sheet", "ink"):
            target = base.copy()
            if task == "ink":
                target[:, 1] = 0
            tag = k + "_" + task
            if prefix:
                specs[tag] = frozen[tag]
                predictions[tag] = train(x, target, fit, frozen[tag]["alpha"])
                continue
            cv = {}
            for alpha in (0.003, 0.03, 0.3, 3.0):
                scores = []
                for a, b in GroupKFold(6).split(fit, groups=regions[fit]):
                    z = train(x, target, fit[a], alpha)[fit[b]]
                    err = abs(POS[z[:, 0].argmax(1)] - true[fit[b], 0])
                    for g in np.unique(regions[fit[b]]):
                        scores.append(err[regions[fit[b]] == g].mean())
                cv[alpha] = float(np.mean(scores))
            best = min(cv, key=cv.get)
            predictions[tag] = train(x, target, fit, best)
            specs[tag] = {"alpha": best, "cv_ink_mae_um": cv}
    report = {
        "fits": specs,
        "test_windows": len(test),
        "train_windows": len(fit),
        "heldout": {},
    }
    for k, z in predictions.items():
        report["heldout"][k] = measure(z[test], true[test], regions[test])
    for k in ("medium_ink", "medium_sheet", "ct_sheet", "combined_ink"):
        err = abs(POS[predictions[k][test, 0].argmax(1)] - true[test, 0])
        other = (
            "shuffled_ink"
            if k == "medium_ink"
            else "ct_sheet"
            if k == "combined_ink"
            else "direct_model"
        )
        ref = abs(POS[predictions[other][test, 0].argmax(1)] - true[test, 0])
        report["heldout"][k]["error_minus_" + other] = summary(err - ref, regions[test])
    (OUT / (prefix + "range.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(
        OUT / (prefix + "heldout_range.npz"),
        ids=[used[i]["name"] for i in test],
        true=true[test],
        **{k: v[test] for k, v in predictions.items()},
    )
    for k in ("medium_sheet", "medium_ink", "ct_sheet", "combined_ink", "shuffled_ink"):
        r = report["heldout"][k]
        print(
            k,
            round(r["ink"]["mae_um"]["mean"], 2),
            round(r["ink"]["start_mae_um"]["mean"], 2),
            round(r["bare"]["mae_um"]["mean"], 2),
            round(r["ink_over_bare_peak"]["mean"], 3),
        )


if __name__ == "__main__":
    from plane_radar_scan import cohort_prefix

    main(cohort_prefix())
