"""Aggregate all three paired seeds of the native-volume pretraining experiment."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_surface import OBJECTS, block_summary, bootstrap_ap
from train_cubes import ARMS, OUT, write_json


def load(path):
    return json.loads(path.read_text())


def main():
    folder=OUT/"volume_5000_400"
    manifest=load(OUT/"manifest.json")
    labs=np.load(OUT/"eval_label.npy",mmap_mode="r")[:,32:96,32:96]
    rows=manifest["eval"]
    seeds=range(3)
    branches={}
    for budget in ("low","full"):
        for kind in ("tune","probe"):
            ref={}
            for arm in ARMS:
                entry={}
                for obj in OBJECTS:
                    metrics=[]; boot=[]
                    for seed in seeds:
                        name=f"{arm}_{seed}_{budget}_{kind}"
                        metrics.append(load(folder/(name+".json"))["metrics"][obj])
                        s=np.load(folder/(name+"_scores.npy"),mmap_mode="r")
                        h=block_summary(s,labs,rows,obj)
                        w=np.random.default_rng(1804).multinomial(len(h),np.full(len(h),1/len(h)),size=500)
                        boot.append(bootstrap_ap(h,w))
                    meanboot=np.mean(boot,axis=0)
                    aps=np.array([x["ap"] for x in metrics])
                    if arm=="scratch":
                        ref[obj]=(meanboot,aps)
                    base_boot,base_ap=ref[obj]
                    entry[obj]=dict(ap=float(aps.mean()),auc=float(np.mean([x["auc"] for x in metrics])),
                                    delta=float(np.mean(aps-base_ap)),per_seed_delta=(aps-base_ap).tolist(),
                                    interval=np.nanquantile(meanboot-base_boot,[.025,.975]).tolist())
                branches[f"{arm}_{budget}_{kind}"]=entry
    gates={}
    for arm in ARMS[1:]:
        lo=branches[f"{arm}_low_tune"];full=branches[f"{arm}_full_tune"]
        d=np.array([lo[obj]["per_seed_delta"] for obj in OBJECTS])
        gates[arm]=dict(mean_low_gain=float(d.mean()),mean_low_positive_on_both=bool((d.mean(1)>0).all()),
                        seed_joint_wins=int((d>0).all(0).sum()),worst_full_change=min(full[o]["delta"] for o in OBJECTS))
        g=gates[arm]
        g["clears_initial_gate"]=bool(g["mean_low_gain"]>=.02 and g["mean_low_positive_on_both"]
                                    and g["seed_joint_wins"]>=2 and g["worst_full_change"]>=-.01)
    world={}
    for arm in (a for a in ARMS if a!="shuffle"):
        data=[load(folder/"world"/f"{arm}_{s}.json") for s in seeds]
        for j,budget in enumerate((10,100)):
            world[f"{arm}_{budget}"]={o:float(np.mean([s[j]["metrics"][o]["ap"] for s in data])) for o in OBJECTS}
    pre={arm:[load(folder/f"{arm}_{seed}_ssl.json") for seed in seeds] for arm in ARMS if arm!="scratch"}
    write_json(OUT/"volume_summary.json",dict(branches=branches,gates=gates,world_probe_ap=world,pretraining=pre))
    lines=["# Native CT completion and deposit transfer", "",
           "The native-coordinate pretraining inventory covers 32 training scroll records and 2,921 tissue-rich cubes at nominal 9.6 µm. Each object contributed up to 12 original CT chunks. Two chunks per object were reserved for pretext evaluation. PHerc0841, PHerc1447 and PHerc1451 were excluded from sampling. This is sparse sampling across the training corpus. Each run used 5,000 batches of eight cubes, the same compact 3D encoder, and three random seeds.",
           "", "## Transfer on registered surface stacks","",
           "Each cell is mean certainty-masked average precision over the three seeds. Both donor budgets measure labelled regions from PHerc0814 and PHerc0009B. Each model had 400 supervised updates. All comparisons use the same target pixels. Mean AP describes these labelled regions, whose prevalence is 0.238 and 0.269 respectively.",
           "", "| Pretraining | 10% labels, 0841 / 1447 | 100% labels, 0841 / 1447 | 10% mean change from scratch |",
           "|---|---:|---:|---:|"]
    for arm in ARMS:
        lo,hi=(branches[f"{arm}_{b}_tune"] for b in ("low","full"))
        pair=lambda a:" / ".join(f'{a[o]["ap"]:.3f}' for o in OBJECTS)
        lines.append(f"| {arm} | {pair(lo)} | {pair(hi)} | {np.mean([lo[o]['delta'] for o in OBJECTS]):+.3f} |")
    lines+=["", "## What the pretext learned","",
            "The centre task removes a 16³ cube from 48³ measured voxels. The displaced task moves the hole. The multihole variant removes eight 8³ holes with the same total target volume. Models predict measured voxel intensities and deviations from their local 4³ token means. Every prediction used for ink scoring receives the complete measured input.",
            "", "For the fixed centre, held-out loss averaged **%.3f** for real context, **%.3f** for unrelated context from the same acquisition, and **%.3f** for unrelated context across the training mixture. All three losses evaluate intact validation context with the same hole. The analytic local tangent interpolation gave **%.3f** on the same cubes." % (
                *(np.mean([s["validation_loss"] for s in pre[a]]) for a in ("cube","same_scan_shuffle","shuffle")),
                load(OUT/"cube_interpolation.json")["tangent_linear"]["loss"]),
            "", "The deposit arm regresses soft 3D occupancy from a published Paris 4 model on 240 geometrically nonoverlapping cubes. The negative control exchanges targets between examples in a batch. Its teacher used ink labels from PHerc0841, so that object's result permits indirect exposure. Selection enriched tissue with some predicted ink. The selected cubes provide no independent 3D ink truth. [Published teacher](https://huggingface.co/scrollprize/ink_3d_dino_guided)",
            "", "## Features in original 3D space","",
            "A separate frozen probe applies each encoder directly to 96³ world-coordinate CT cubes and trilinearly reads its features at the registered mesh. This matches the native-coordinate DINOvol probe and uses the same sampled donor pixels, fixed logistic regression and valid target mask. These rows use a linear mesh readout. The table above instead fine-tunes using the observed surface stack.",
            "", "| Encoder | 10% labels, 0841 / 1447 | 100% labels, 0841 / 1447 |","|---|---:|---:|"]
    for arm in (a for a in ARMS if a!="shuffle"):
        fmt=lambda b:" / ".join(f'{world[f"{arm}_{b}"][o]:.3f}' for o in OBJECTS)
        lines.append(f"| {arm} | {fmt(10)} | {fmt(100)} |")
    passed=[k for k,v in gates.items() if v["clears_initial_gate"]]
    lines+=["","## Decision","",
            ("Arms passing the initial fine-tuning gate: "+", ".join(passed)+".") if passed else
            "No volumetric arm met the predeclared low-label gain and full-label retention criteria. This pilot does not support increasing the training budget on its evidence.",
            "", "The machine-readable summary includes frozen surface readouts, each seed's change, and paired 95% spatial block intervals using 500 paired resamples of 1,024-pixel regions within each scroll. Only two evaluation objects were available. [All metrics](volume_summary.json) · [Training inventory](cube_inventory.json) · [Analytic controls](cube_interpolation.json)",
            "", "## Reproduce","", "```bash",
            "for task in corpus deposits; do .venv/bin/python -I code/foundation/ct_cubes.py \"$task\"; done",
            ".venv/bin/python -I code/foundation/train_cubes.py",
            ".venv/bin/python -I code/foundation/world_cubes.py",
            ".venv/bin/python -I code/foundation/cube_interpolation.py",
            ".venv/bin/python -I code/foundation/deposit_check.py",
            ".venv/bin/python -I code/foundation/report_cubes.py","```",
            "", "The shared surface dataset and the DINO world coordinates must be prepared first. [Surface experiment](surface_results.md) · [DINOvol experiment](dino_results.md)"]
    (OUT/"volume_results.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
