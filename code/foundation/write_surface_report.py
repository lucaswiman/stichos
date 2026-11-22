"""Render a compact research note from completed transfer and diagnostic outputs."""
import json
from pathlib import Path

import numpy as np


OUT=Path(__file__).resolve().parents[2]/"outputs/foundation"
RUN=OUT/"surface_5000_400"
OBJECTS=("PHerc0841","PHerc1447")
ARMS=("scratch","coarse","centre","outpaint","matched")
DISPLAY={"scratch":"Scratch","coarse":"Four means","centre":"Depth-resolved centre",
         "outpaint":"Rectangular outpainting","matched":"Longer scratch"}


def read(p):
    return json.loads(p.read_text())


def make():
    summary=read(RUN/"summary.json")
    b=summary["branches"]
    order=read(RUN/"wrong_order.json")
    donors=read(RUN/"donor_check.json")["results"]
    context=read(RUN/"context_check.json")
    calibration=read(RUN/"calibration.json")
    seed_count=len(summary["seeds"])
    assert seed_count==3 and len(order)==15 and len(donors)==15
    lines=["# Surface pretraining and ink transfer","",
           "Three paired seeds compared pretraining on measured papyrus CT with training from scratch. "
           "A 5,000-update pretraining run saw 80,000 crop presentations sampled from 1,152 distinct crops. "
           "The table reports mean average precision (AP) across seeds on previously unseen scrolls. "
           "Each cell gives PHerc0841 / PHerc1447, in that order.","",
           "| Initialization | Fine-tune, 10% labels | Fine-tune, 100% | Frozen probe, 10% | Frozen probe, 100% |",
           "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        fields=[]
        for mode,level in (("tune","low"),("tune","full"),("probe","low"),("probe","full")):
            vals=b[f"{arm}_{level}_{mode}"]
            fields.append(" / ".join(f"{vals[o]['ap']:.3f}" for o in OBJECTS))
        lines.append("| "+DISPLAY[arm]+" | "+" | ".join(fields)+" |")
    lines+=["","Argus on the same scored pixels reached AP 0.851 / 0.674 and AUROC 0.936 / 0.789. "
            "The ink-positive fractions were 0.238 / 0.269 across 330,733 / 720,701 covered pixels. "
            "Argus serves as an operational reference, with separate training provenance.","",
            "### Scale-up gate","","The proposed gate requires a mean 10%-label gain of at least 0.02 AP, "
            "positive gain on both objects, gains on at least two paired seeds, and at most 0.01 AP loss per object at full labels. "
            "Values below compare fine-tuning with ordinary scratch. Brackets show approximate paired 95% spatial-block intervals "
            "of the seed-averaged AP change. PHerc0841 contributed seven 1,024-pixel blocks and PHerc1447 contributed seventeen, "
            "so the intervals describe uncertainty over these labelled locations.","",
            "| Pretraining | ΔAP 0841 at 10% | ΔAP 1447 at 10% | Δ macro-AP at 10% | Seeds with gains on both | ΔAP at 100%, 0841 / 1447 | Gate |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for arm in ARMS[1:4]:
        diffs={};fields=[]
        for obj in OBJECTS:
            v=b[f"{arm}_low_tune"][obj];base=b["scratch_low_tune"][obj]
            ds=np.array(v["seed_ap"])-base["seed_ap"]
            diffs[obj]=ds
            lo,hi=v["bootstrap_delta_interval"]
            fields.append(f"{ds.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        macro=np.mean([v.mean() for v in diffs.values()])
        both=int(((diffs[OBJECTS[0]]>0)&(diffs[OBJECTS[1]]>0)).sum())
        full=[b[f"{arm}_full_tune"][o]["ap"]-b["scratch_full_tune"][o]["ap"] for o in OBJECTS]
        gate=macro>=.02 and all(v.mean()>0 for v in diffs.values()) and both>=2 and min(full)>=-.01
        lines.append(f"| {DISPLAY[arm]} | "+" | ".join(fields)+f" | {macro:+.3f} | {both}/3 | "
                     +" / ".join(f"{v:+.3f}" for v in full)+f" | {'Pass' if gate else 'Fail'} |")
    lines+=["","### What the representations learned","",
            "On 57 unseen, non-adjacent crops from five pretraining objects, a fresh linear head on the seed-0 frozen centre encoder "
            "predicted hidden depth profiles with mean absolute error 0.618 in normalized intensity units. "
            "The visible-region mean depth profile scored 0.728 and nearest visible boundary copying scored 0.731. "
            "Outpainting scored 0.700 against 0.771 and 0.760 for its controls. The coarse-target encoder scored 0.731. "
            "Each object had equal weight. PHercMANBp had no valid fresh crop after buffering. This is a reconstruction diagnostic with "
            "a newly fitted head trained for 600 updates on the original unlabeled patches. "
            "[Patch coordinates and errors](surface_5000_400/context_check.json)","",
            "A secondary check on four additional segment IDs per donor measured source-domain transfer. "
            "Physical overlap between alternate donor meshes remains unverified. The reversed-order column tests every "
            "full-data checkpoint after physically reversing its 16 input planes. A reversal need not remove all information.","",
            "| Fine-tuned model | Additional donor segments, AUROC 9B / 814 | Reversed-order target AP, 0841 / 1447 |",
            "|---|---:|---:|"]
    for arm in ARMS:
        keys=[f"{arm}_{s}_full_tune" for s in summary["seeds"]]
        dd=[np.mean([donors[k][o]["auc"] for k in keys]) for o in ("PHerc0009B","PHerc0814")]
        oo=[np.mean([order[k][o] for k in keys]) for o in OBJECTS]
        lines.append(f"| {DISPLAY[arm]} | "+" / ".join(f"{v:.3f}" for v in dd)+" | "
                     +" / ".join(f"{v:.3f}" for v in oo)+" |")
    lines+=["","### Methods and limits","",
            "- The unlabeled stream comprised 192 measured, disjoint 128 × 128 × 16 patches from each of PHerc0139, "
            "0172, 0211, 0343, MAN5 and MANBp. The compact 2D encoder received the 16 physical depth planes as input channels. "
            "A shared 4 × 4 stride-4 stem and four dilated residual blocks preserved a 32 × 32 feature grid. "
            "This tests a surface-stack representation at roughly 38 µm feature spacing.",
            "- For centre prediction, the model saw pixels outside a 72 × 72 square and predicted a 64 × 64 centre. "
            "For rectangular outpainting, it saw 48 × 48 central pixels and predicted 4,096 samples from the exterior ring beyond a four-pixel guard. "
            "The tasks matched scored area and differed in visible area. Each crop used normalization statistics from visible pixels. "
            "The dense loss included raw and locally detrended 4 × 4 pooled targets. The coarse arm predicted four pooled depth means.",
            "- Donor ink training used 617 eligible crops across 10 PHerc0814 and 10 PHerc0009B segments. "
            "Low budget kept one segment per donor, yielding 64 crops. Every method used the same split, supervised patch streams and head "
            "initialization for each seed. Unmarked pixels carried zero loss. Training for 400 ink updates either optimized the shallow head alone or "
            "all weights. The longer scratch controls added the observed wall time of the slowest pretraining arm per seed, with synchronization "
            "every 50 updates. Other concurrent GPU work makes these approximate compute matches.",
            "- Each target segment contributed 96 randomly selected, nonoverlapping eligible patches from a regular grid "
            "without using ink class to choose them. Evaluation used only the central 64 × 64 pixels with both valid CT and a certainty label. "
            "The two PHerc1447 windings were pooled by pixel. No target scroll contributed CT, labels or checkpoint choices to training. "
            "The model used cached surface stacks, with no learned geometric registration.",
            "- Limited crop diversity, two test objects, coarse features and the small donor training budget constrain generalization of this result. "
            "The published Argus positive control establishes readable information on these test locations. "
            "All target and donor measurements use released labels with their original provenance.","",
            f"A warmed 200-step centre-pretraining calibration at batch size 16 on the {calibration['device']} took "
            f"{calibration['seconds']:.2f} s ({calibration['presentations_per_second']:.0f} crop presentations/s). "
            f"Peak framework allocation was {calibration['peak_allocated_mib']:.0f} MiB including GPU-resident patch arrays. "
            "The 288 MiB unlabeled uint8 cache was reused throughout. These timings exclude collecting the source renders. "
            "[Measured calibration](surface_5000_400/calibration.json)","",
            "### Reproduction","",
            "Run these commands at the repository root on a CUDA host with the project data and environment. "
            "The full run saves checkpoint weights, per-seed AP and AUROC, input-order checks and core logits. "
            "[Shared patch manifest](manifest.json) · [All paired intervals and seed metrics](surface_5000_400/summary.json) · "
            "[Training log](surface_full.log)","","```bash",
            ".venv/bin/python -I code/foundation/prepare_surface.py",
            ".venv/bin/python -I code/foundation/train_surface.py",
            ".venv/bin/python -I code/foundation/context_checks.py",
            ".venv/bin/python -I code/foundation/report_surface.py",
            ".venv/bin/python -I code/foundation/order_surface.py",
            ".venv/bin/python -I code/foundation/donor_surface_check.py",
            ".venv/bin/python -I code/foundation/calibrate_surface.py",
            ".venv/bin/python -I code/foundation/write_surface_report.py","```",""]
    (OUT/"surface_results.md").write_text("\n".join(lines))

if __name__=="__main__":
    make()
