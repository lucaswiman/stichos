"""CPU-only matched arrangement test on archived PHerc. 1447 adaptation maps."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ds_ocr_search import OUT, ROOT, SIZES, atomic_json, grid, letterseg, score_frame
from frozen1451_agreement import Bandpass, measure, reduce


ARCHIVE = OUT / "adaptation_stress"
BASE = "argus"
REVERSED = "argus_rev"
SHARED = (BASE, REVERSED, "extend1_050", "null0_050")
HELDOUT = (*SHARED, "extend1_150", "extend1_150_rev")
CHOICE = {"w058": SHARED, "w060": SHARED, "w062": HELDOUT}
NOTES = {
    BASE: "Raw Argus, normal input",
    REVERSED: "Raw Argus, reversed input",
    "extend1_050": "High-LR extend, step 50, normal input",
    "null0_050": "High-LR null-trained, step 50, normal input",
    "extend1_150": "High-LR extend, step 150, normal input",
    "extend1_150_rev": "High-LR extend, step 150, reversed input",
}


def crop_to_map(raw, start, shape):
    y, x = start
    h, w = shape
    cut = raw[y:y + h, x:x + w]
    aligned = np.zeros(shape, dtype=cut.dtype)
    aligned[:cut.shape[0], :cut.shape[1]] = cut
    return aligned


def open_winding(name):
    labelled = name != "w062"
    d = ROOT / "data" / f"pherc1447_{'ymn_' if labelled else ''}{name}"
    start = json.loads((d / "maps/crop.json").read_text())["origin"]
    maps = {m: np.load(d / f"maps/{m}.npy", mmap_mode="r") for m in (*CHOICE[name], "tequila")}
    shape = maps[BASE].shape
    if any(a.shape != shape or a.dtype != np.float16 for a in maps.values()):
        raise ValueError(f"Unexpected cached map grid or encoding for {name}")
    if labelled:
        valid, lab, mask = (crop_to_map(np.load(d / f"{key}96.npy", mmap_mode="r"), start, shape)
                            for key in ("valid", "lab", "mask"))
        return maps, valid.astype(bool), (lab > 0.5, mask.astype(bool))
    ct = np.load(d / "ct96.npy", mmap_mode="r")
    valid = crop_to_map(ct[:, :, 7], start, shape) > 0
    return maps, valid, None


def cached_score(net, unit, name, image, grids, batch):
    path = ARCHIVE / "layouts" / f"{unit}_{name}.json"
    if path.is_file():
        return json.loads(path.read_text())
    device = torch.device("cpu")
    rows = [dict(size=size, yx=pos, strengths=np.stack([
        score_frame(net, image, y, x, size, device, batch) for y, x in pos
    ]).tolist()) for size, pos in grids.items()]
    atomic_json(path, rows)
    print(f"Scored {unit} {name}", flush=True)
    return rows


def contrasts(rows):
    result = {}
    for row in rows:
        strengths = np.array(row["strengths"])
        count = strengths.shape[1]
        all_contrasts = (strengths - strengths.mean(1, keepdims=True)) * count / (count - 1)
        result[row["size"]] = dict(yx=row["yx"], values=all_contrasts)
    return result


def ranked_search(settings):
    """Select across each rearranged search with the same budget as the intact one."""
    values = np.asarray([item["values"] for item in settings])
    mx = values.max(axis=0)
    idx = int(values[:, 0].argmax())
    return dict(
        setting={k: v for k, v in settings[idx].items() if k != "values"},
        score=float(mx[0]), rank=1 + int(np.sum(mx[1:] >= mx[0])), layouts=len(mx),
        shuffled_p95=float(np.quantile(mx[1:], 0.95)),
        shuffled_max=float(mx[1:].max()), settings=len(settings),
    )


def accuracy(y, p):
    return dict(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)))


def labelled_accuracy(labels, inputs):
    out = {}
    for m in SHARED:
        yy, pp = [], []
        res = {}
        for unit, (label, mask) in labels.items():
            yy.append(label[mask])
            pp.append(inputs[unit][m][mask].astype(np.float32))
            res[unit] = accuracy(yy[-1], pp[-1])
        res["pooled"] = accuracy(np.concatenate(yy), np.concatenate(pp))
        out[m] = res
    return out


def stroke_agreement(maps, valid, sizes, arms):
    band = Bandpass(valid)
    features = {m: band.transform(maps[m]) for m in (*arms, "tequila")}
    pairs = {}
    for m in arms:
        pairs[m] = {}
        for ref in (BASE, "tequila"):
            if ref == m:
                continue
            frames = measure(features[m], features[ref], None, valid, sizes)
            pairs[m][ref] = [reduce(frames, size) for size in sizes]
    return pairs


def results_for_units(units, cards, raw):
    arms = CHOICE[units[0]]
    by_arm = {m: ranked_search([row for row in cards if row["unit"] in units and row["model"] == m])
              for m in arms}
    gain_by_arm = {}
    for arm in arms[1:]:
        gains = []
        reference = REVERSED if arm == "extend1_150_rev" else BASE
        for unit in units:
            for size in SIZES:
                one = raw[unit, arm][size]
                two = raw[unit, reference][size]
                assert one["yx"] == two["yx"]
                delta = one["values"] - two["values"]
                gains.append(dict(unit=unit, size=size, model=arm, reference=reference,
                                  values=delta.mean(0), frames=len(delta)))
        gain_by_arm[arm] = ranked_search(gains)
    if units == ("w062",):
        # The two physically reversed-input rows are the held-out no-signal test.
        selected = {REVERSED, "extend1_150_rev"}
    else:
        selected = set(SHARED[1:])
    joint = [row for row in cards if row["unit"] in units and row["model"] in selected]
    return dict(arms=by_arm, gain=gain_by_arm, joint_negative=ranked_search(joint))


def format_result(r):
    s = r["setting"]
    return f"{r['score']:+.3f} ({r['rank']}/{r['layouts']}, {s['unit']} at {s['size']} px)"


def report(results):
    text = ["# Archived adaptation stress test", "",
            "The checkpoint selection, layout search and held-out input-order comparison follow the "
            "[fixed stress-test protocol](adaptation_stress_protocol.md). "
            "The rank of 1 identifies an intact result above all 31 rearranged searches."]
    for name in ("labelled", "heldout"):
        hold = name == "heldout"
        text.extend(["", "## Held-out w062" if hold else "## Labelled w058 and w060", "",
                     "| Cached map | Maximum mean letter contrast (rank, setting) | Matched contrast gain (rank, setting) |"
                     + ("" if hold else " Certainty-mask AUC / AP |"),
                     "|---|---|---|" + ("" if hold else "---|"),])
        summary = results[name]
        for m, rank in summary["arms"].items():
            gain = format_result(summary["gain"][m]) if m in summary["gain"] else "Reference"
            l = f"| {NOTES[m]} | {format_result(rank)} | {gain} |"
            if not hold:
                a = results["accuracy"][m]["pooled"]
                l += f" {a['auc']:.3f} / {a['ap']:.3f} |"
            text.append(l)
        negative = summary["joint_negative"]
        text.extend(["", f"The joint negative-control search reached {format_result(negative)}. "
                     f"Its rearranged 95th percentile was {negative['shuffled_p95']:+.3f}."])
    text.extend(["", "## Interpretation", ""])
    baseline = results["accuracy"][BASE]["pooled"]
    for arm in ("extend1_050", "null0_050"):
        arrangement = results["labelled"]["arms"][arm]
        gain = results["labelled"]["gain"][arm]
        ap = results["accuracy"][arm]["pooled"]["ap"]
        text.append(f"{NOTES[arm]} reached arrangement rank {arrangement['rank']}/{arrangement['layouts']} "
                    f"and matched gain rank {gain['rank']}/{gain['layouts']}. "
                    f"Its average precision changed from {baseline['ap']:.3f} to {ap:.3f}.")
    reversed_adapted = results["heldout"]["arms"]["extend1_150_rev"]
    text.extend(["", f"The archived adapted run on physically reversed inputs had an intact rank of "
                 f"{reversed_adapted['rank']}/{reversed_adapted['layouts']} on w062. The fold A scorer also supplied the "
                 "training signal in the archived adaptation. These tests measure spatial organization relative to "
                 "tile rearrangements. Evidence of reconstruction improvement requires support from CT controls and "
                 "evaluation data independent of the letter score. The certainty mask evaluates only its labelled pixels. "
                 "w062 was held out from training and informed the historical choice of checkpoints."])
    text.extend(["", "## Registered stroke agreement", "",
                 "Each estimate averages the 1024-pixel frames. The value in parentheses averages the same comparisons after four 128-pixel shifts.", "",
                 "| Winding | Cached map | With raw normal-order Argus | With Tequila |", "|---|---|---:|---:|"])
    for unit, estimates in results["agreement"].items():
        for m, references in estimates.items():
            def show(ref):
                if ref not in references:
                    return "Reference"
                r = references[ref][0]
                return f"{r['aligned']:.3f} ({r['shifted']:.3f})"
            text.append(f"| {unit} | {NOTES[m]} | {show(BASE)} | {show('tequila')} |")
    (OUT / "adaptation_stress.md").write_text("\n".join(text) + "\n")


def run(threads, batch):
    torch.set_num_threads(threads)
    cv2.setNumThreads(min(threads, 2))
    net = letterseg.LetterSeg(load=False).eval()
    net.load_state_dict(torch.load(OUT.parent / "letterseg/foldA.pt", weights_only=True, map_location="cpu"))
    net.to(memory_format=torch.channels_last)
    certainty, inputs, agreements, means, raw = {}, {}, {}, [], {}
    for unit, arms in CHOICE.items():
        maps, valid, labels = open_winding(unit)
        grids = {size: grid(valid, size) for size in SIZES}
        if labels is not None:
            certainty[unit], inputs[unit] = labels, maps
        for arm in arms:
            rows = cached_score(net, unit, arm, maps[arm], grids, batch)
            raw[unit, arm] = contrasts(rows)
            for size, r in raw[unit, arm].items():
                means.append(dict(unit=unit, model=arm, size=size,
                                  frames=len(r["yx"]), values=r["values"].mean(0)))
        agreements[unit] = stroke_agreement(maps, valid, grids, arms)
    results = dict(
        labelled=results_for_units(("w058", "w060"), means, raw),
        heldout=results_for_units(("w062",), means, raw),
        accuracy=labelled_accuracy(certainty, inputs), agreement=agreements,
        label_pixels={unit: int(mask.sum()) for unit, (_, mask) in certainty.items()},
    )
    atomic_json(OUT / "adaptation_stress.json", results)
    report(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    run(args.threads, args.batch)
