"""Evaluate ablations of the signed-depth ink readout on the locked target pixels."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_transformer import BUDGETS, OBJECTS, OUT, evaluate, read


def main():
    run = OUT / "transformer_depth_run"
    protocol = read(run / "protocol.json")
    manifest = read(OUT / "manifest.json")
    lo, hi = manifest["eval_core"]
    labels = np.load(OUT / "eval_label.npy", mmap_mode="r")[:, lo:hi, lo:hi]
    branches, support, _, boots = evaluate(run, protocol["arms"], labels, manifest["eval"], comparators=())
    comparisons = [
        ("outpaint_skip", "scratch_skip"), ("outpaint_skip", "raw"),
        ("outpaint_skip", "outpaint_attention"), ("outpaint_attention", "outpaint_uniform"),
        ("outpaint_attention", "scratch_attention"), ("outpaint_uniform", "scratch_uniform"),
        ("scratch_skip", "raw"),
    ]
    deltas = {}
    for arm, ref in comparisons:
        pair = deltas[f"{arm} minus {ref}"] = {}
        for budget in BUDGETS:
            a, b = (f"{name}_{budget}_tune" for name in (arm, ref))
            pair[budget] = {}
            for obj in OBJECTS:
                changes = np.asarray(branches[a][obj]["seed_ap"]) - branches[b][obj]["seed_ap"]
                pair[budget][obj] = dict(delta=float(changes.mean()), per_seed=changes.tolist(),
                    ci95=np.quantile(boots[a][obj] - boots[b][obj], [.025, .975]).tolist())
    primary = deltas["outpaint_skip minus scratch_skip"]
    seed_d = np.array([primary["low"][obj]["per_seed"] for obj in OBJECTS])
    gain = seed_d.mean()
    gate = dict(macro_low_gain=float(gain), joint_seed_wins=int((seed_d > 0).all(0).sum()),
                worst_full_change=min(primary["full"][obj]["delta"] for obj in OBJECTS))
    gate["pass"] = bool(gain >= .02 and (seed_d.mean(1) > 0).all() and
                        gate["joint_seed_wins"] >= 2 and gate["worst_full_change"] >= -.01)
    (run / "summary.json").write_text(json.dumps(dict(protocol=protocol, support=support,
        branches=branches, comparisons=deltas, gate=gate), indent=2, allow_nan=False) + "\n")
    lines = ["# How the transformer reads through the sheet", "",
        "The 4 × 8 × 8 tokenizer preserves four positions through the 16-voxel sheet stack. "
        "We tested a uniform average of four per-depth ink logits, learned softmax weights "
        "for those logits at each output pixel, and a residual function of the sixteen original "
        "CT samples at that pixel. The raw-only row fits that same per-pixel function. "
        "All settings use donor-only supervision, three paired seeds and 400 ink updates.", "",
        "| Model | Low-label AP, PHerc0841 / PHerc1447 | Full-label AP, PHerc0841 / PHerc1447 |",
        "|---|---:|---:|"]
    for arm in protocol["arms"]:
        cells = [" / ".join(f"{branches[f'{arm}_{budget}_tune'][obj]['ap']:.3f}" for obj in OBJECTS)
                 for budget in BUDGETS]
        lines.append(f"| {arm.replace('_', ' ')} | {cells[0]} | {cells[1]} |")
    lines.extend(["", "## Paired AP changes", "",
                  "| Comparison | Budget | PHerc0841, change [95%] | PHerc1447, change [95%] |",
                  "|---|---|---:|---:|"])
    for name, budgets in deltas.items():
        for budget, results in budgets.items():
            cells = [f"{r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
                     for r in (results[obj] for obj in OBJECTS)]
            lines.append(f"| {name.replace('_', ' ')} | {budget} | {cells[0]} | {cells[1]} |")
    lines.extend(["", f"The primary outpaint-plus-raw comparison gained {gain:+.3f} mean AP "
                  f"at the low label budget, with gains on both scrolls in {gate['joint_seed_wins']}/3 seeds. "
                  f"The worst full-budget change was {gate['worst_full_change']:+.3f}. "
                  "Intervals use 500 paired spatial resamples within each scroll. "
                  "[Per-seed results and scale-up criteria](transformer_depth_run/summary.json)"])
    (OUT / "transformer_depth.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
