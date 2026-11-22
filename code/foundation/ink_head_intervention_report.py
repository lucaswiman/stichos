"""Pair spatial blocks, seeds and layer-matched controls for the intervention summary."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ink_head_intervene import FOLDER
from train_cubes import write_json


def summarize():
    results = {}
    for arm in ("both", "random"):
        tests = [json.loads((FOLDER / f"intervention_test_{arm}_{s}.json").read_text()) for s in range(3)]
        locks = [json.loads((FOLDER / f"intervention_ids_{arm}_{s}.json").read_text()) for s in range(3)]
        boots = [dict(np.load(FOLDER / f"intervention_boot_{arm}_{s}.npz")) for s in range(3)]
        results[arm] = dict(max_replay_error=max(t["archived_logits_max_abs_error"] for t in tests),
                            heads=[{k:v["heads"] for k,v in lock["selections"].items()} for lock in locks],
                            objects={})
        for obj in tests[0]["metrics"]["baseline"]:
            baselines = [t["metrics"]["baseline"][obj] for t in tests]
            base_ap = np.array([v["ap"] for v in baselines])
            base_draws = np.array([b["baseline_" + obj] for b in boots])
            summary = dict(ap=float(base_ap.mean()), auc=float(np.mean([v["auc"] for v in baselines])),
                           prevalence=baselines[0]["prevalence"], blocks=baselines[0]["blocks"], conditions={})
            results[arm]["objects"][obj] = summary
            for selection in ("probe", "causal"):
                for mode in ("one", "mean", "shift"):
                    key = selection + "_" + mode
                    name = key if mode == "one" else key + "_three"
                    rows = [t["metrics"][name][obj] for t in tests]
                    drop = base_ap - [r["ap"] for r in rows]
                    draws = np.mean(base_draws - [b[name + "_" + obj] for b in boots], axis=0)
                    entry = dict(drop=float(drop.mean()), by_seed=drop.tolist(),
                                 ci=np.nanquantile(draws, [.025,.975]).tolist(),
                                 mean_abs_logit_change=float(np.mean([r["mean_abs_logit_change"] for r in rows])),
                                 contrast_loss=float(np.mean([r["contrast_loss"] for r in rows])))
                    summary["conditions"][key] = entry
                    if mode == "one":
                        continue
                    control_ap, control_boot = [], []
                    for test, boot in zip(tests, boots):
                        keys = [k for k in test["metrics"] if k.startswith(key + "_control")]
                        control_ap.append(np.mean([test["metrics"][k][obj]["ap"] for k in keys]))
                        control_boot.append(np.mean([boot[k + "_" + obj] for k in keys], axis=0))
                    specificity = drop - (base_ap - control_ap)
                    comparison = draws - np.mean(base_draws - control_boot, axis=0)
                    entry.update(control_drop=float(np.mean(base_ap - control_ap)),
                                 excess_drop=float(specificity.mean()), excess_by_seed=specificity.tolist(),
                                 excess_ci=np.nanquantile(comparison,[.025,.975]).tolist())
    write_json(FOLDER / "intervention_summary.json", results)


if __name__ == "__main__":
    summarize()
