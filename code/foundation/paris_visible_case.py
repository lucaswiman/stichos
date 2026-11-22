"""Score the single concordant Paris 4 visual case with locked detector choices."""

import json
from pathlib import Path

import numpy as np
import torch

from paris_visible_compare import (
    DATA,
    OUT,
    SEEDS,
    descriptors,
    fit_local,
    fixed3_input,
    frozen_encodings,
    match_pairs,
    select_depths,
    sha256,
)


def main():
    torch.set_num_threads(4)
    reference_path = DATA / "published_sites.json"
    patches_path = DATA / "registered_patches.npz"
    reader_paths = [OUT / f"reader_{name}.json" for name in ("primary", "sol")]
    reference = json.loads(reference_path.read_text())
    readers = [json.loads(path.read_text()) for path in reader_paths]
    fine_align_path = OUT / "reader_fine_align.json"
    fine_sol_path = OUT / "reader_sol_fine.json"
    fine_align = json.loads(fine_align_path.read_text())["labels"]
    fine_sol = json.loads(fine_sol_path.read_text())
    with np.load(patches_path, allow_pickle=False) as data:
        ids, eligible, acquisitions = (data[k] for k in ("site_ids", "valid", "acquisitions"))
        depth = data["native_depth_coarse_um"]
        binned = [select_depths(data["ct24"][:, dst], depth) for dst in range(2)]
        native = [
            select_depths(data["native_coarse"], depth),
            select_depths(data["native_fine"], data["native_depth_fine_um"]),
        ]
    for raw in (*native, *binned):
        eligible &= np.isfinite(raw).all(axis=(1, 2, 3))
    indices = {site: i for i, site in enumerate(ids)}
    consensus = {
        grade: [row for row in reference if all(r[row["site_id"]]["label"] == grade for r in readers)]
        for grade in ("ink", "bare")
    }
    positive, = consensus["ink"]
    held = positive["region"]
    p = indices[positive["site_id"]]
    near = []
    for row in consensus["bare"]:
        q = indices[row["site_id"]]
        if row["region"] == held and eligible[q]:
            distance = float(np.linalg.norm(np.subtract(positive["yx"], row["yx"])) * 2.4)
            if distance <= 1000:
                near.append((distance, str(row["site_id"]), q))

    output = OUT / "visual_case"
    output.mkdir(parents=True, exist_ok=True)
    case = {
        "positive": positive["site_id"], "region": held, "acquisitions": acquisitions.tolist(),
        "consensus_before_registration": {label: len(rows) for label, rows in consensus.items()},
        "eligible_negative_rule": "Closest registered concordant bare site in the same region within 1 mm of chart distance, regardless of the published label.",
        "inputs_sha256": {path.name: sha256(path) for path in (reference_path, patches_path, *reader_paths, fine_align_path, fine_sol_path)},
    }
    lines = ["# Paris 4 coarse-scan visual candidate", ""]
    if not eligible[p] or not near:
        status = "The concordant deposit failed registration." if not eligible[p] else "No concordant bare site passed the same-region, 1 mm matching rule."
        case["status"] = status
        lines.append(status)
    else:
        distance, negative, q = min(near)
        case.update(
            status="scored",
            negative=negative,
            chart_distance_um=distance,
            fine_scan_grades={
                site: {"align_reader": fine_align[site], **fine_sol[site]}
                for site in (positive["site_id"], negative)
            },
        )
        pairs, blocks, _ = match_pairs(reference, ids.tolist(), eligible)
        # The archived-label cohort outside the case region stays identical.
        # The last pair is scored only in its own fold, so it never enters any fit.
        pairs = np.concatenate([pairs, [[p, q]]])
        case["archived_training_pairs"] = int((blocks != held).sum())
        case["archived_training_regions"] = np.unique(blocks[blocks != held]).tolist()
        blocks = np.append(blocks, held)
        keep, inverse = np.unique(pairs, return_inverse=True)
        pairs = inverse.reshape(-1, 2)
        p, q = pairs[-1]
        native = [raw[keep] for raw in native]
        binned = [raw[keep] for raw in binned]

        def local(features, svm=False):
            directions = fit_local(features, pairs, blocks, use_svm=svm, held_regions=[held])
            return np.array([[directions[src, dst][-1] for dst in range(2)] for src in range(2)])

        margins = {}
        for name, arrays in (("native", native), ("binned", binned)):
            texture, spatial = zip(*(descriptors(raw, 192.0 / raw.shape[-1]) for raw in arrays), strict=True)
            margins[f"texture_{name}"] = local(texture).tolist()
            margins[f"supervised_{name}"] = local(spatial, svm=True).tolist()
        grids = {
            "binned": [fixed3_input(raw) for raw in binned],
            "native_sampled": [fixed3_input(raw, True) for raw in native],
        }
        frozen, pretrained, random, assets = frozen_encodings(grids, "cpu")
        for name in grids:
            margins[f"frozen_{name}"] = {
                str(seed): (frozen[seed][name][:, p] - frozen[seed][name][:, q]).tolist()
                for seed in SEEDS
            }
            for kind, by_seed in (("pretrained", pretrained), ("random", random)):
                margins[f"{kind}_{name}"] = {str(seed): local(by_seed[seed][name]).tolist() for seed in SEEDS}
        donors = sorted({path.stem.split("_")[0] for path in (DATA.parent / "plane_depth/rolled_donors").glob("PHerc*.npy")})
        audit_path = DATA.parent / "plane_depth_corpus/audit.json"
        pretraining = json.loads(audit_path.read_text())["scrolls"]["PHercParis4"]["volume"]
        case.update(
            encoder_paris4_unlabeled_pretraining_volume=pretraining,
            corpus_audit_sha256=sha256(audit_path),
            comparison_program_sha256=sha256(Path(__file__).with_name("paris_visible_compare.py")),
            margins=margins, checkpoint_sha256=assets, locked_head_supervised_donors=donors,
            case_program_sha256=sha256(Path(__file__)),
        )
        lines.extend([
            f"Both readers of the 2.400 µm acquisition graded {positive['site_id']} as a candidate visible "
            f"deposit. {negative} is the nearest registered concordant bare site in the same region, "
            f"approximately {distance:.0f} µm away by chart distance. The match used coarse-scan reader grades "
            "and distance.",
            "",
            f"Both readers of the 1.129 µm acquisition marked {positive['site_id']} uncertain. The bright "
            "feature recurs, but the finer sections show a broad bright plate split by cracks without a "
            f"separable thin surface layer. It remains a coarse-scan candidate. Both readers in each acquisition "
            f"graded {negative} bare.",
            "",
            f"The local fits use {case['archived_training_pairs']} archived-label pairs in the "
            f"{len(case['archived_training_regions'])} other chart regions. The frozen rolled heads use published "
            f"supervision from {', '.join(donors)}. The donor readouts used different scrolls. "
            "The encoder's unlabeled pretraining included a separate Paris 4 reconstruction "
            "(20260323153942, 137 keV).",
            "",
            "Every entry gives the candidate's decision margin over the bare site. Positive values place "
            "the candidate higher. Margin scales vary by model and grid. This single case supports a descriptive "
            "comparison only.",
            "",
            "| Detector | Seed | 2.400 µm source → 1.129 µm source | 1.129 µm source → 2.400 µm source |",
            "|---|---:|---:|---:|",
        ])
        for method, values in margins.items():
            per_seed = values if isinstance(values, dict) else {"—": values}
            for seed, margin in per_seed.items():
                if method.startswith("frozen"):
                    target_a, target_b = margin
                else:
                    target_b, target_a = margin[0][1], margin[1][0]
                lines.append(f"| {method.replace('_', ' ')} | {seed} | {target_b:+.4f} | {target_a:+.4f} |")
        lines.extend(["", "Frozen entries show the archived head on each destination acquisition."])
    (output / "case.json").write_text(json.dumps(case, indent=2, allow_nan=False) + "\n")
    (output / "case.md").write_text("\n".join(lines) + "\n")
    print(output / "case.md")


if __name__ == "__main__":
    main()
