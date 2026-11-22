"""Evaluate sealed Paris 4 labels against locked frozen-probe scores."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paris_transfer import ROOT, sha256
from train_cubes import atomic, write_json

DRAWS = 500
SIGN = ("left", "right")
COHORTS = ("Paris4_w01", "Paris4_w00", "pooled")
PRIMARY = 1


def block_weights(groups):
    rng = np.random.default_rng(11843)
    order = np.unique(groups)
    weights = np.zeros((DRAWS, len(groups)), np.int32)
    for name in order:
        positions = np.flatnonzero(groups == name)
        n = len(positions)
        weights[:, positions] = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    return weights


def bootstrap(scores, truth, mask, weights):
    """Exact AP including tied scores under paired whole-block resampling."""
    site = np.broadcast_to(np.arange(len(mask))[:, None, None], mask.shape)[mask]
    y = truth[mask]
    values = scores[mask]
    order = np.argsort(-values, kind="stable")
    jumps = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ap = []
        for draw in np.array_split(weights, 10):
            pixels = draw[:, site[order]]
            pos = np.add.reduceat(pixels * y[order], jumps, axis=1)
            tot = np.add.reduceat(pixels, jumps, axis=1).cumsum(axis=1)
            prec = pos.cumsum(axis=1) / np.maximum(tot, 1)
            n = pos.sum(axis=1)
            ap.append(np.divide((prec * pos).sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0))
    return np.concatenate(ap)


def delta(value, ref):
    point = value["ap"] - ref["ap"]
    sample = np.asarray(value["draws"]) - np.asarray(ref["draws"])
    return {"ap_delta": point, "interval": np.nanquantile(sample, [.025, .975]).tolist()}


def stats(scores, truth, mask, weights):
    y, p = truth[mask], scores[mask]
    within = [average_precision_score(lab[region], conf[region])
              for lab, conf, region in zip(truth, scores, mask)
              if 0 < lab[region].sum() < region.sum()]
    return dict(ap=float(average_precision_score(y, p)), auc=float(roc_auc_score(y, p)),
                mean_two_class_block_ap=float(np.mean(within)) if len(within) else None,
                draws=bootstrap(scores, truth, mask, weights).tolist())


def contrast(x):
    lo, hi = x["interval"]
    return f"{x['ap_delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def report(result):
    info = result["provenance"]
    docs = [
        "# Native-resolution DINOvol transfer to Paris 4", "",
        "A frozen released DINOvol PS8 encoder and an identically configured seeded random encoder received "
        "120³ native CT cubes. A fixed L2 logistic probe fit marked pixels from PHerc0841, PHerc0814 and "
        "PHerc1667 on their exported surfaces, with equal total weight per donor scroll. Paris 4 ink classes "
        "were opened after all scores were written. The publicly released certainty mask set evaluation "
        "eligibility within a fixed lattice. Thirty-one w01 and forty w00 spatial blocks contributed an "
        "aligned window and both lateral controls. The w01 sampling extent is the previously studied "
        "Paris 4 positive-control region. The w00 winding contributes distinct registered regions. "
        "All contrasts use the same certainty and geometry masks.", "",
        "The matched-resolution control box-averages each exact physical CT cube to 30³ (about 9.6 µm) and "
        "resamples to 120³ before applying the same normalization and PS8 encoder. This preserves the field "
        "of view, patch lattice and 3D query locations. Effective CT signal resolution differs. Every model "
        "fits its own readout with the same donors and parameters. The lateral controls shift 64 level-2 chart "
        "pixels left and right, about 614 µm nominal. Each control uses a disjoint CT box from its aligned "
        "pair. The primary endpoint is the zero-depth exported surface. The ±57.6 µm sensitivity runs reuse "
        "the same fitted readout. Signed depth follows the existing row-tangent × column-tangent normal convention.", "",
        "Paris 4 and PHerc0814 CT were included in PS8 self-supervised training. PHerc0841 and PHerc1667 are "
        "absent from its archived data list. The release is step 352500 and was run on the RTX 4060 Ti. "
        "[PS8 release](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500) · "
        "[Archived model code](https://github.com/ScrollPrize/dinovol/tree/494c6b666318b91d0474021ddbee6562059e3a86) · "
        "[Public ink and geometry releases](https://scrollprize.org/open_problems/ink_detection)", "",
        "| Donor | Native pitch (µm) | Windows | Marked pixels | Ink pixels |",
        "|---|---:|---:|---:|---:|",
    ]
    for donor, rec in result["donors"].items():
        docs.append(f"| {donor} | {rec['pitch']:.3f} | {rec['sites']} | {rec['pixels']:,} | {rec['ink']:,} |")
    docs.extend(["", "## Exported surface", "",
                 "Columns list AP with 95% paired spatial-block intervals on the differences. Pooled intervals "
                 "retain each winding’s block count. Left and right APs are averaged after scoring each arm.", "",
                 "| Winding | Pixels / blocks | Prevalence | PS8 native AP / AUROC | PS8 coarse AP | Random native AP | Random coarse AP | PS8 native − coarse | PS8 native − random native | PS8 native − lateral shifts |",
                 "|---|---:|---:|---:|---:|---:|---:|---|---|---|"])
    for cohort, entry in result["cohorts"].items():
        primary = entry["depths"]["0.0"]
        m = primary["models"]
        n = m["ps8_native"]["aligned"]
        compare = primary["primary_contrasts"]
        docs.append(f"| {cohort} | {entry['pixels']:,} / {entry['blocks']} | {entry['prevalence']:.4f} | "
                    f"{n['ap']:.4f} / {n['auc']:.4f} | {m['ps8_coarse']['aligned']['ap']:.4f} | "
                    f"{m['random417_native']['aligned']['ap']:.4f} | {m['random417_coarse']['aligned']['ap']:.4f} | "
                    f"{contrast(compare['native_minus_coarse'])} | {contrast(compare['native_minus_random'])} | "
                    f"{contrast(m['ps8_native']['vs_lateral'])} |")
    docs.extend(["", "## Signed-depth sensitivity", "",
                 "| Winding | Depth (µm) | PS8 native AP | PS8 coarse AP | Random native AP | Native left / right AP | Native − mean lateral [95%] |",
                 "|---|---:|---:|---:|---:|---:|---|"])
    for cohort, record in result["cohorts"].items():
        for depth, row in record["depths"].items():
            m = row["models"]
            n = m["ps8_native"]
            docs.append(f"| {cohort} | {float(depth):+.1f} | {n['aligned']['ap']:.4f} | "
                        f"{m['ps8_coarse']['aligned']['ap']:.4f} | {m['random417_native']['aligned']['ap']:.4f} | "
                        f"{n['left']['ap']:.4f} / {n['right']['ap']:.4f} | {contrast(n['vs_lateral'])} |")
    docs.extend(["", f"Actual paired CT-cube center distances spanned "
                 f"{result['lateral_center_distance_um']['min']:.0f}–"
                 f"{result['lateral_center_distance_um']['max']:.0f} µm "
                 f"(median {result['lateral_center_distance_um']['median']:.0f} µm) across the two displaced sources. "
                 "The random control has one fixed seed. This is a single target scroll with two sampled windings.", "",
                 "[Region and registration plan](plan.json) · [Masked metrics and block resamples](results.json) · "
                 "[Inference provenance](inference.json)", ""])
    return "\n".join(docs)


def score(args):
    data, out = args.data, args.output
    plan = json.loads((data / "plan.json").read_text())
    inference = json.loads((out / "inference.json").read_text())
    for file, wanted in inference["data_sha256"].items():
        if sha256(data / file) != wanted:
            raise ValueError(f"Inference lock broken for {file}")
    if inference["target_labels_opened"] is not False:
        raise ValueError("Inference protocol needs a sealed target label file")
    rows = plan["rows"]
    with np.load(data / "target_truth.npz", allow_pickle=False) as label:
        ids, known, ink = (label[key] for key in ("index", "known", "ink"))
    if list(ids) != [i for i,r in enumerate(rows) if r["role"] == "target"] or known.shape != ink.shape:
        raise ValueError("Target labels do not match locked positions")
    signs = {}
    for i, r in enumerate(rows):
        if r["role"] == "shifted":
            sign = "left" if r["shift_yx"][1] < 0 else "right"
            signs[(r["pair"], sign)] = i
    shift = {name: np.asarray([signs[i, name] for i in ids]) for name in SIGN}
    distances = []
    for name in SIGN:
        for pair in zip(ids, shift[name]):
            origin1, origin2 = [np.asarray(rows[j]["start_zyx"]) for j in pair]
            if np.all(np.abs(origin1 - origin2) < plan["cube_side"]):
                raise ValueError(f"Lateral CT overlap at {pair}")
            distances.append(float(np.linalg.norm(origin1 - origin2) * rows[pair[0]]["pitch_um"]))
    # Verify separately hashed inference cases and aggregate scores agree exactly.
    with np.load(out / "scores.npz", allow_pickle=False) as blob:
        scores = dict(blob)
    for key, array in scores.items():
        part = out / f"{key}.npz"
        if sha256(part) != inference["arms"][key]["score_file_sha256"]:
            raise ValueError(f"Sub-artifact {key} changed")
        with np.load(part, allow_pickle=False) as saved:
            if not np.array_equal(array, saved["scores"]):
                raise ValueError(f"Sub-artifact {key} differs from aggregate frozen scores")
    grouping = np.asarray([rows[i]["cohort"] for i in ids])
    cohorts = {}
    for name in COHORTS:
        sub = grouping == name if name != "pooled" else np.ones(len(ids), dtype=bool)
        y, mask = ink[sub], known[sub]
        truth = y[mask]
        if not (truth.any() and not truth.all()):
            raise ValueError(f"Both certainty classes required in evaluation cohort {name}")
        weights = block_weights(grouping[sub])
        positive_by_block = (y & mask).sum(axis=(1, 2))
        weights = weights[(weights @ positive_by_block) > 0]
        entry = dict(bootstrap_defined_draws=len(weights), pixels=int(len(truth)), prevalence=float(truth.mean()), blocks=int(sub.sum()),
                     two_class_blocks=int(sum(0 < l[m].sum() < m.sum() for l, m in zip(y, mask))), depths={})
        for j, depth in enumerate(plan["depths_um"]):
            models = {}
            for kind, source in scores.items():
                pred = {"aligned": ids[sub]} | {sign: shift[sign][sub] for sign in SIGN}
                views = {key: stats(source[ix, j], y, mask, weights) for key, ix in pred.items()}
                shift_mean = np.mean([views[k]["draws"] for k in SIGN], axis=0)
                avg = {"ap": float(np.mean([views[k]["ap"] for k in SIGN])), "draws": shift_mean.tolist()}
                models[kind] = views | {"lateral_mean": avg, "vs_lateral": delta(views["aligned"], avg)}
            native = models["ps8_native"]["aligned"]
            entry["depths"][str(depth)] = {"models": models, "primary_contrasts": {
                "native_minus_coarse": delta(native, models["ps8_coarse"]["aligned"]),
                "native_minus_random": delta(native, models["random417_native"]["aligned"]),
            }}
        cohorts[name] = entry
    sources = {}
    for donor, rec in inference["arms"]["ps8_native"]["donor_support"].items():
        group = [r for r in rows if r["role"] == "donor" and r["object"] == donor]
        sources[donor] = rec | {"sites": len(group), "pitch": group[0]["pitch_um"]}
    result = dict(primary_depth_um=plan["depths_um"][PRIMARY], cohorts=cohorts, donors=sources, provenance=inference,
                  lateral_center_distance_um={"min": min(distances), "median": float(np.median(distances)),
                                              "max": max(distances)})
    write_json(out / "results.json", result)
    atomic(out / "results.md", lambda f: f.write(report(result).encode()))
    print((out / "results.md").read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/paris_transfer")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/foundation/paris_transfer")
    score(p.parse_args())
