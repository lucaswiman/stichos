"""Paired held-out ink rankings and displacement controls for transformer depth."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_depth import ARMS, FOLDER, encoder_for
from ink_head_intervene import objects
from paris_transfer import ROOT, sha256
from paris_transfer_report import block_weights, stats
from seen_scroll import as_stacks
from train_cubes import OUT, write_json
from transformer_alignment import SHIFTS
from transformer_transfer import BATCH, CORE, InkHead, ink_logits


def contrast(point, draws):
    return dict(delta=float(point), ci95=np.nanquantile(draws, [.025,.975]).tolist())


def summarize_views(all_aps, all_boot, auc, reference):
    # Dimensions are initialization, placement, and (for the bootstrap) spatial draw.
    aps = np.asarray(all_aps).mean(0)
    boot = np.asarray(all_boot).mean(0)
    gap = aps[0] - aps[1:].mean()
    gap_boot = boot[0] - boot[1:].mean(0)
    result = dict(ap=float(aps[0]), auc=float(np.mean(auc)), shifted_ap=float(aps[1:].mean()),
                  alignment=contrast(gap, gap_boot), seed_view_aps=all_aps)
    if reference is not None:
        base_ap, base_boot, base_gap, base_gap_boot = reference
        result.update(vs_baseline=contrast(aps[0]-base_ap, boot[0]-base_boot),
                      alignment_vs_baseline=contrast(gap-base_gap, gap_boot-base_gap_boot))
    return result, (aps[0], boot[0], gap, gap_boot)


@torch.inference_mode()
def compact():
    torch.set_num_threads(2)
    manifest = json.loads((OUT / "manifest.json").read_text())
    x = as_stacks(OUT / "eval_ct.npy").cuda()
    labels = np.load(OUT / "eval_label.npy")[:, CORE, CORE]
    groups = objects(manifest["eval"], labels)
    references, summaries = {}, {}
    for arm in ARMS:
        folder = FOLDER / arm
        summaries[arm] = summary = {"seeds": [], "targets": {}}
        by_object = {obj: ([], [], []) for obj in groups}
        for seed in range(3):
            pt = folder / f"head_{seed}.pt"
            info = json.loads(pt.with_suffix(".json").read_text())
            if info["artifact_sha256"][pt.name] != sha256(pt) or not info["frozen_bytes_unchanged"]:
                raise ValueError("Unexpected checkpoint or modified frozen encoder")
            reference = json.loads((FOLDER / "six" / f"head_{seed}.json").read_text())
            for field in ("head_initial_sha256", "donor_sequence_sha256", "inputs_sha256"):
                if info[field] != reference[field]:
                    raise ValueError(f"Unpaired {field} for {arm} seed {seed}")
            arch = json.loads((folder / f"architecture_{seed}.json").read_text())
            ssl = json.loads((folder / f"outpaint_{seed}_ssl.json").read_text())
            state = torch.load(pt, map_location="cpu", weights_only=True)
            model, head = encoder_for(arm, seed).cuda().eval(), InkHead().cuda().eval()
            model.load_state_dict(state["encoder"])
            head.load_state_dict(state["head"])
            predictions = torch.cat([ink_logits(model, head, ct).cpu() for ct in x.split(BATCH)]).numpy()
            archived = np.load(folder / f"head_{seed}_logits.npy")
            np.testing.assert_array_equal(predictions[:, CORE, CORE], archived)
            summary["seeds"].append(dict(seed=seed, validation_loss=ssl["validation_loss"],
                pretrain_seconds=ssl["seconds"], parameters=arch["encoder_parameters"],
                block_applications=arch["block_evaluations"], unique_blocks=arch["distinct_blocks"],
                pretrain_steps=ssl["steps"]))
            for obj, spatial in groups.items():
                ap, boot, auc = by_object[obj]
                m, draws = [], []
                for dy, dx in SHIFTS:
                    p = predictions[:, 32+dy:96+dy, 32+dx:96+dx]
                    stat, draw = spatial.measure(p, p, True)
                    m.append(stat)
                    draws.append(draw)
                ap.append([v["ap"] for v in m])
                auc.append(m[0]["auc"])
                boot.append(draws)
        for obj, (aps, boot, auc) in by_object.items():
            result, data = summarize_views(aps, boot, auc, references.get(("six", obj)))
            references[arm,obj] = data
            result.update(blocks=groups[obj].n_blocks, marked=len(groups[obj].truth),
                          prevalence=float(groups[obj].truth.mean()))
            summary["targets"][obj] = result
        print("evaluated", arm, flush=True)
    for a, b in (("twelve","loop"), ("twelve","six_long"), ("loop","six_long")):
        for obj in groups:
            ap, draw, _, _ = references[a,obj]
            ap_ref, draw_ref, _, _ = references[b,obj]
            summaries[a]["targets"][obj]["vs_" + b] = contrast(ap-ap_ref, draw-draw_ref)
    write_json(FOLDER / "compact_results.json", summaries)


def paris():
    data = ROOT / "data/paris_transfer"
    plan = json.loads((data / "plan.json").read_text())
    rows = plan["rows"]
    labels = np.load(data / "target_truth.npz")
    ids, known, ink = (labels[k] for k in ("index", "known", "ink"))
    assert ids.tolist() == [i for i,r in enumerate(rows) if r["role"] == "target"]
    shifts = {(r["pair"],int(np.sign(r["shift_yx"][1]))):i for i,r in enumerate(rows) if r["role"]=="shifted"}
    views = np.asarray([ids, *[[shifts[int(i),sign] for i in ids] for sign in (-1,1)]])
    cohort = np.array([rows[i]["cohort"] for i in ids])
    baseline_path = OUT / "paris_transfer/ps8_native.npz"
    scores = {"24": np.load(baseline_path)["scores"]}
    for n in (32,40):
        path = FOLDER / f"dino_{n}.npz"
        audit = json.loads(path.with_suffix(".json").read_text())
        if audit["scores_sha256"] != sha256(path) or audit["identity"]["reference_sha256"] != sha256(baseline_path):
            raise ValueError("Prediction or reference archive changed")
        with np.load(path) as rec:
            for key in ("refit","fixed"):
                scores[f"{n}_{key}"] = rec[key]
    results = {}
    for subset in ["pooled", *np.unique(cohort)]:
        take = np.ones(len(ids), bool) if subset=="pooled" else cohort == subset
        mask, y = known[take], ink[take]
        w = block_weights(cohort[take])
        w = w[(w @ (mask & y).sum((1,2))) > 0]
        mixed = [i for i,(target, good) in enumerate(zip(y, mask)) if len(np.unique(target[good])) == 2]
        ref = None
        for name, score in scores.items():
            placements = [score[indices[take],1] for indices in views]
            measures = [stats(p,y,mask,w) for p in placements]
            summary, current = summarize_views([[m["ap"] for m in measures]], [[m["draws"] for m in measures]],
                                                [measures[0]["auc"]], ref)
            if name == "24":
                ref = current
            summary.update(blocks=int(take.sum()), prevalence=float(y[mask].mean()), marked=int(mask.sum()),
                mixed_blocks=len(mixed), mean_within_mixed_auc=float(np.mean([
                    roc_auc_score(y[i][mask[i]], placements[0][i][mask[i]]) for i in mixed])))
            results.setdefault(subset, {})[name] = summary
    archived = json.loads((OUT / "paris_transfer/results.json").read_text())
    for subset, arms in results.items():
        previous = archived["cohorts"][subset]["depths"]["0.0"]["models"]["ps8_native"]
        np.testing.assert_allclose([arms["24"]["ap"], arms["24"]["shifted_ap"]],
                                   [previous["aligned"]["ap"],previous["lateral_mean"]["ap"]], atol=1e-10)
    write_json(FOLDER / "paris_results.json", results)


def interval(metric):
    low, high = metric["ci95"]
    return f"{metric['delta']:+.4f} [{low:+.4f}, {high:+.4f}]"


def write_report():
    small = json.loads((FOLDER / "compact_results.json").read_text())
    native = json.loads((FOLDER / "paris_results.json").read_text())
    labels = {"six":"6 blocks", "loop":"6 shared blocks × 2", "twelve":"12 distinct, copied start",
              "six_long":"6 blocks, double updates", "twelve_fresh":"12 distinct, fresh upper layers"}
    lines = ["# Do extra transformer blocks help locate ink?", "",
        "The released DINOvol PS8 encoder has 24 transformer blocks, each with 16 parallel attention heads. "
        "It uses 8³-voxel tokens, width 864 and 215.9M encoder parameters. Our original outpainting encoder "
        "uses the same token shape, six blocks, six heads per block, width 192 and 2.77M encoder parameters. "
        "Its two-block reconstruction decoder is used during self-supervised training. "
        "[DINOvol model card](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500) · "
        "[Compact model](../../../code/foundation/transformer_model.py)", "",
        "Repeating DINOvol’s middle stack gave nearly the same pooled ink AP on Paris 4 and opposite changes on "
        "its two windings. The three twelve-application compact designs all scored below the six-block baseline on "
        "both test scrolls. Doubling the six-block model’s training updates improved CT reconstruction considerably "
        "and left ink transfer close to baseline. These results favor keeping the existing depths for the next "
        "stroke-localization experiment. The DINOvol comparison tests a single placement of an inference-time loop.", "",
        "## DINOvol with extra passes at inference", "",
        "On the RTX 4060 Ti we ran the middle eight blocks (9–16, one-based) one or two additional times "
        "before the final eight blocks. The encoder stayed frozen. The primary comparison refits the logistic "
        "ink reader separately for each depth with identical regularization and weighting on 11,113 marks "
        "from PHerc0814, PHerc0841 and PHerc1667. We also applied the unchanged original reader. Paris 4 was "
        "in the encoder’s unlabeled pretraining inventory. Ink labels from Paris 4 were used only for evaluation. "
        "The same windings have featured in previous analyses.", "",
        "| Block applications | Logistic reader | Paris 4 w00 AP | Paris 4 w01 AP | Pooled AP | Pooled AP gain vs 24 [95%] | Gain in aligned-minus-shifted AP vs 24 [95%] |",
        "|---:|---|---:|---:|---:|---|---|"]
    for name in ("24", "32_refit", "40_refit", "32_fixed", "40_fixed"):
        e = native["pooled"][name]
        depth = name.split("_")[0]
        classifier = "Original" if name=="24" or "fixed" in name else "Refitted"
        effect = interval(e["vs_baseline"]) if name!="24" else "Reference"
        change = interval(e["alignment_vs_baseline"]) if name!="24" else "Reference"
        lines.append(f"| {depth} | {classifier} | {native['Paris4_w00'][name]['ap']:.4f} | "
                     f"{native['Paris4_w01'][name]['ap']:.4f} | {e['ap']:.4f} | {effect} | {change} |")
    lines += ["", "Pooled evaluation covers 9,760 marked sites in 71 regions at the nominal registered surface. "
        "Intervals use 500 paired spatial block resamples stratified by winding. The lateral controls use CT "
        "about 614 µm away. Only seven regions contain both marked ink and marked background. Within those "
        "seven regions, average AUROC was "+", ".join(f"{native['pooled'][k]['mean_within_mixed_auc']:.3f}"
             for k in ("24","32_refit","40_refit"))+" at 24, 32 and 40 applications, respectively. "
        "An unmodified forward with the extra-pass hook disabled reproduced the native features exactly "
        "on the verification batch. [Full results](paris_results.json)", "",
        "## Compact models with depth trained from the start", "",
        "All configurations were pretrained on eight scrolls, including unlabeled CT from PHerc0841 and PHerc1447. "
        "Only PHerc0814 and PHerc0009B supplied ink labels for fitting and calibrating the dense reader. "
        "We reran the baseline and all depth variants on the DGX for three paired seeds. The main runs shared "
        "1,600 outpainting updates and 1,600 frozen-encoder ink-head updates per seed. The shared and untied "
        "twelve-application models had identical outputs at initialization. The fresh-upper-layer comparison "
        "was added after the primary experiment. The 3,200-update six-block model matches the deeper models’ "
        "total number of encoder block applications in pretraining, with more decoder and optimizer updates.", "",
        "| Encoder | Parameters | Outpainting validation loss ↓ | PHerc0841 AP | AP gain vs six [95%] | PHerc1447 AP | AP gain vs six [95%] |",
        "|---|---:|---:|---:|---|---:|---|"]
    for name in ("six","loop","twelve","twelve_fresh","six_long"):
        s = small[name]
        val = np.mean([r["validation_loss"] for r in s["seeds"]])
        line = f"| {labels[name]} | {s['seeds'][0]['parameters']/1e6:.2f}M | {val:.4f} |"
        for obj in ("PHerc0841","PHerc1447"):
            m = s["targets"][obj]
            diff = interval(m["vs_baseline"]) if name!="six" else "Reference"
            line += f" {m['ap']:.4f} | {diff} |"
        lines.append(line)
    lines += ["", "The spatial control displaced the predictions by 16 pixels in each of four cardinal directions "
        "and scored the original central 64 × 64 labeled pixels. Each displacement preserved position within the "
        "output token. We averaged the four APs. Intervals use 500 paired resamples of seven spatial blocks "
        "on PHerc0841 and 17 on PHerc1447, averaging over the three fixed seeds in every draw.", "",
        "| Encoder | PHerc0841 aligned − displaced AP | PHerc1447 aligned − displaced AP |",
        "|---|---:|---:|"]
    for name in labels:
        m = small[name]["targets"]
        lines.append(f"| {labels[name]} | {interval(m['PHerc0841']['alignment'])} | "
                     f"{interval(m['PHerc1447']['alignment'])} |")
    lines += ["", "[Per-seed APs, AUROCs and paired contrasts](compact_results.json) · [Experiment protocol](protocol.md)", "",
        "## Reproduce", "", "From the repository root, the following commands use the staged CT and the original frozen Paris 4 readout.", "",
        "```sh", ".venv/bin/python -IB code/foundation/block_depth.py", ".venv/bin/python -IB code/foundation/dino_block_depth.py",
        ".venv/bin/python -IB code/foundation/report_block_depth.py compact",
        ".venv/bin/python -IB code/foundation/report_block_depth.py paris",
        ".venv/bin/python -IB code/foundation/report_block_depth.py write", "```", "",
        "The remote DINOvol runner accepts explicit paths for the data, official model source, weights and dependencies. "
        "Each compact run saves its encoder, ink reader and calibration under its architecture directory. "
        "Use `encoder_for(arm, seed)` from the training script to restore the correct block sharing.", ""]
    (FOLDER / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("compact","paris","write"))
    study = p.parse_args().study
    {"compact": compact, "paris": paris, "write": write_report}[study]()
