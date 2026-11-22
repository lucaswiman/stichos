"""Summarize certainty-mask transfer AP with paired spatial-block intervals."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_surface import MODELS, OUT, load_patch, samples


OBJECTS = ("PHerc0841", "PHerc1447")
BINS = 4096
REPEATS = 2000
BLOCK = 512


def load_values(variant, context, method, budget, y, patches, mask):
    family = f"dino_surface_prob_{method}_{budget}" if variant == "surface" else         f"dino_world_prob_{context}_{method}_{budget}"
    p = np.load(OUT / (family + ".npy"), mmap_mode="r")[patches][mask]
    if len(p) != len(y) or not np.isfinite(p).all():
        raise ValueError(f"Inconsistent certified eval pixel support for {family}")
    return p


def spatial_ap(p, y, ids, draws, nblocks):
    # Use narrow rank bins to share each spatial draw across all classifiers.
    edges = np.quantile(p, np.arange(1, BINS) / BINS)
    ranks = BINS - 1 - np.searchsorted(edges, p, side="right")
    ii = ids * BINS + ranks
    counts = np.bincount(ii, minlength=nblocks * BINS).reshape(nblocks, BINS)
    true = np.bincount(ii, weights=y, minlength=nblocks * BINS).reshape(nblocks, BINS)
    obs = draws @ counts
    pos = draws @ true
    cumulative = np.cumsum(obs, axis=1)
    positives = pos.sum(axis=1)
    precision = np.divide(np.cumsum(pos, axis=1), cumulative,
                          out=np.zeros_like(cumulative), where=cumulative > 0)
    return np.divide(np.sum(pos * precision, axis=1), positives,
                     out=np.full(len(draws), np.nan), where=positives > 0)


def block_summary(variant, manifest, method_input):
    out = {}
    lo, hi = manifest["eval_core"]
    truth = load_patch("label", "eval")[:, lo:hi, lo:hi]
    keep = (np.load(OUT / "dino_world_eval_keep.npy", mmap_mode="r")
            if variant == "world" else np.ones(truth.shape, dtype=bool))
    for obj in OBJECTS:
        selected = np.flatnonzero([q["object"] == obj for q in manifest["eval"]])
        y = truth[selected]
        mask = (y != 0) & keep[selected]
        patch_to_block = {}
        per_patch = []
        for i in selected:
            q = manifest["eval"][i]
            key = (q["segment"], (q["y"] + 64) // BLOCK, (q["x"] + 64) // BLOCK)
            per_patch.append(patch_to_block.setdefault(key, len(patch_to_block)))
        ids = np.broadcast_to(np.asarray(per_patch)[:, None, None], mask.shape)[mask]
        _, ids = np.unique(ids, return_inverse=True)
        y = y[mask] == 2
        nblocks = int(ids.max()) + 1
        rng = np.random.default_rng(20261120)
        draws = rng.multinomial(nblocks, np.full(nblocks, 1 / nblocks), size=REPEATS).astype(float)
        draws = np.vstack([np.ones(nblocks), draws])
        values = {}
        errors = []
        for context, method, budget in method_input:
            p = load_values(variant, context, method, budget, y, selected, mask)
            exact = float(average_precision_score(y, p))
            approx = spatial_ap(p, y, ids, draws, nblocks)
            errors.append(abs(exact - approx[0]))
            values[context, method, budget] = (exact, approx[1:])
        result = []
        for budget in (10, 100):
            raw = values["shared" if variant == "world" else "surface", "raw", budget]
            for ctx in (("world", "surface") if variant == "world" else ("surface",)):
                point, bstrap = values[ctx, "dino", budget]
                seed_vals = [values[ctx, method, budget] for method in MODELS[1:]]
                random = (float(np.mean([v[0] for v in seed_vals])),
                          np.mean([v[1] for v in seed_vals], axis=0))
                skip = values[ctx, "dino+raw", budget]
                comparisons = [
                    ("raw CT profiles", raw, (point, bstrap)),
                    ("same random backbone, mean across seeds", random, (point, bstrap)),
                    ("DINOvol alone", (point, bstrap), skip),
                ]
                if ctx == "world":
                    comparisons.append(("matched surface DINOvol", values["surface", "dino", budget],
                                        (point, bstrap)))
                for comparator, baseline, release in comparisons:
                    diff = release[1] - baseline[1]
                    finite = diff[np.isfinite(diff)]
                    result.append(dict(
                        context=ctx, budget=budget, comparator=comparator,
                        difference=release[0] - baseline[0],
                        interval=np.quantile(finite, [0.025, 0.975]).tolist(),
                        successful_draws=len(finite),
                    ))
        out[obj] = dict(pixels=int(len(y)), prevalence=float(y.mean()), blocks=nblocks,
                        max_rank_binning_error=max(errors), comparisons=result)
    return out


def aggregate(index, context, methods, budget):
    rows = [index[context, method, budget] for method in methods]
    return [f"{np.mean([r[obj]['ap'] for r in rows]):.3f} / "
            f"{np.mean([r[obj]['auc'] for r in rows]):.3f}" for obj in OBJECTS]


def render_surface(lines, prefix, index, budgets):
    for context in prefix:
        for budget in budgets:
            for name, methods in [
                ("Raw CT profiles", ("raw",)),
                ("Random backbone", MODELS[1:]),
                ("DINOvol", ("dino",)),
                ("Random backbone + raw", tuple(name + "+raw" for name in MODELS[1:])),
                ("DINOvol + raw", ("dino+raw",)),
            ]:
                key = "shared" if "shared" in prefix and methods == ("raw",) else context
                if (key, methods[0], budget) not in index:
                    continue
                if context == "shared" and key != "shared":
                    continue
                if context != "shared" and methods == ("raw",) and "shared" in prefix:
                    continue
                values = aggregate(index, key, methods, budget)
                lines.append("| " + " | ".join([context, str(budget), name, *values]) + " |")


def main():
    manifest = samples()
    sfile = OUT / "dino_surface_results.json"
    wfile = OUT / "dino_world_results.json"
    surface = json.loads(sfile.read_text())
    world = json.loads(wfile.read_text()) if wfile.exists() else None
    lines = ["# Frozen DINOvol ink transfer", "",
             "This is a donor-only shallow-probe comparison. The labelled objects used for fitting were "
             "PHerc. 0814 and PHerc. 0009B. The held-out labels came from PHerc. 0841 w00 and PHerc. 1447 "
             "w058/w060. Certainty mask pixels with readable annotations were scored on the shared central "
             "64 × 64 points of each evaluation crop. The checkpoint was pretrained on fine acquisitions from "
             "both donor objects. The published inventory excludes the two evaluation objects. "
             "[Released teacher and scan inventory](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500)", "",
             "The 10% budget is one selected region per donor object and the 100% budget is ten. "
             "Each probe uses up to 512 marked pixels per selected crop, identical pixels within each comparison, "
             "and logistic regression on standardized features with the same fixed L2 coefficient. "
             "Random backbone rows show mean metrics across seeds 417, 812 and 1997. The raw path uses the 16 "
             "ordered attenuation samples at each pixel. The additive raw ablation lets the frozen representation "
             "access those profiles per pixel.", "",
             "## Shared surface contexts", "",
             "The released 215.9M-parameter 8³-token model saw the complete measured 16 × 128 × 128 slab. "
             "Its final two token-depth planes were averaged and sampled bilinearly at ink-pixel centers. "
             "Donor renders use native 9.362 µm on PHerc. 0814 and 8.640 µm on PHerc. 0009B. "
             "Evaluation uses 9.6 µm. Slabs were clipped at 200 and then normalized per crop with percentiles "
             "1 and 99, median and MAD. The official context was cubic and its source scans were 2.215–2.401 µm.", "",
             "| Context | Donor regions % | Features | PHerc. 0841 AP / AUC | PHerc. 1447 AP / AUC |",
             "| --- | --- | --- | --- | --- |"]
    si = {("surface", r["method"], r["donor_budget_pct"]): r for r in surface["rows"]}
    render_surface(lines, ("surface",), si, (10, 100))
    surface_inputs = [("surface", method, budget)
                      for method in ("raw", "dino", "dino+raw", *MODELS[1:]) for budget in (10, 100)]
    results = {"surface": block_summary("surface", manifest, surface_inputs)}
    if world:
        lines += ["", "## Registered CT cubes", "",
                  "World-axis cubes were each 96³ at 9.6 µm per axis, sampled from the original scan. "
                  "DINOvol features were interpolated trilinearly at the mesh position of each labelled "
                  "UV pixel. We refit each surface and raw baseline on precisely the same central donor pixels "
                  "as the world-feature probes. The cube condition uses independently normalized original CT. "
                  "The surface condition uses the clipped surface render.", "",
                  f"{world['world_eval_ct_positions']:,} of {world['full_eval_ct_positions']:,} registered "
                  "evaluation pixels had valid cube projection. Original-scan CT sampled at four UV "
                  "locations per segment agreed with the central rendered attenuation layer.", "",
                  "| Context | Donor regions % | Features | PHerc. 0841 AP / AUC | PHerc. 1447 AP / AUC |",
                  "| --- | --- | --- | --- | --- |"]
        wi = {(r["context"], r["method"], r["donor_budget_pct"]): r for r in world["rows"]}
        render_surface(lines, ("shared", "surface", "world"), wi, (10, 100))
        world_inputs = [(ctx, m, budget) for ctx, m, budget in wi
                        if m in ("raw", "dino", "dino+raw", *MODELS[1:])]
        results["world"] = block_summary("world", manifest, world_inputs)
    lines += ["", "## Paired AP differences", "",
              "Each interval uses 2,000 paired resamples of 512-pixel spatial blocks within each scroll. "
              "PHerc. 1447 block identifiers include segment identity. Exact AP supplies the "
              "point estimate. For the bootstrap, each model uses 4,096 rank bins. The small number of "
              "independent physical objects limits generalization from these intervals.", "",
              "| Input data | Held-out scroll | Blocks | Donor regions % | Context | Baseline | ΔAP | 95% interval |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for family, obj_stats in results.items():
        for obj, stats in obj_stats.items():
            for row in stats["comparisons"]:
                lo, hi = row["interval"]
                lines.append(f"| {family} | {obj} | {stats['blocks']} | {row['budget']} | {row['context']} | "
                             f"{row['comparator']} | {row['difference']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ["", "The row with DINOvol alone as baseline measures the change from adding the raw skip.",
              "Raw block results and sample sizes are in [the interval data](dino_intervals.json).",
              "",
              "[Per-seed surface results](dino_surface_results.json)"
              + (" · [Per-seed cube results](dino_world_results.json) · "
                 "[UV registration audit](dino_world_registration.json)" if world else ""), ""]
    lines += ["## Reproduction", "",
              "The teacher-only file is `models/dinovol_foundation/teacher.pt`, "
              "SHA-256 `e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59`. "
              "The implementation uses the local official Villa checkout at "
              "`8be8ae6124b7b91ab801414e50417541085db9dd`.", "",
              "Run the scripts below from the repository root after creating the shared `manifest.json` and CT/label cache.", "",
              "```sh",
              ".venv/bin/python -I code/foundation/dino_surface.py all",
              ".venv/bin/python -I code/foundation/dino_world.py audit",
              ".venv/bin/python -I code/foundation/dino_world.py cubes",
              ".venv/bin/python -I code/foundation/dino_world_probe.py",
              ".venv/bin/python -I code/foundation/dino_report.py",
              "```", ""]
    if (OUT / "dino_confirm0841.md").exists():
        lines += ["[Separate finest-scan prototype check](dino_prototype0841.md) · "
                  "[Buffered fine-mesh confirmation](dino_confirm0841.md)", ""]
    results["manifest_sha256"] = hashlib.sha256((OUT / "manifest.json").read_bytes()).hexdigest()
    (OUT / "dino_intervals.json").write_text(json.dumps(results, indent=2) + "\n")
    (OUT / "dino_results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
