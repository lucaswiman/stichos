"""What the overnight viewer shows: overlay names and descriptions, and the LetterSeg runs whose letters it draws.

Pure data, no heavy imports. export_overnight_viewer.py computes one map per OVERLAYS id (it asserts the two match);
export_overnight_letters.py runs LetterSeg for each LETTER_RUNS id; build_overnight_viewer.py copies both into the page.
To add a model: add its entry here, compute its map under the same id in export_overnight_viewer.py, then run
    .venv/bin/python -I code/viz/overnight_viewer.py
"""

# id: file stem m_{id}.jpg; group: heading in menus and the table; null: True for reversed-depth controls (grey bars)
OVERLAYS = [
    {"id": "argus", "group": "CT ink models", "label": "argus-v3, one pass", "desc": "Published argus-v3, 128 px tiles, no test-time augmentation."},
    {"id": "argus_tta", "group": "CT ink models", "label": "argus-v3, 256 px + 8× TTA", "desc": "argus-v3 on 256 px tiles averaged over 4 rotations × flip. The strongest single model here."},
    {"id": "wide_soup3", "group": "CT ink models", "label": "wide_full3d 17.8M (384px YaRN soup3)", "desc": "Our 17.84M full-3D-stem ResUNetHybridLooped pretrained on 319k live-streamed S3 slabs + 384px 2D-YaRN cal_hardneg Stage-2 soup (0.7012 Macro AP zero-shot)."},
    {"id": "ens_wide_base", "group": "CT ink models", "label": "50/50 wide_full3d + base_fast (384px YaRN)", "desc": "Cross-backbone blend of wide_full3d (17.8M) and base_fast (10.4M) 384px 2D-YaRN soups (0.7044 Macro AP / 0.8336 AUC zero-shot; beats argus-v3 on w060)."},
    {"id": "hf9", "group": "CT ink models", "label": "Studio hf-epoch-9", "desc": "Studio's 223M DeepResidualUNet after 74,250 updates on PHerc0814, 0841 and 0009B sparse labels. Seamless tiling."},
    {"id": "rn128", "group": "CT ink models", "label": "ResUNet128, 2 donor scrolls", "desc": "Neon's 3D→2D ResUNet (scratch, 100% labels) trained on PHerc0814 and PHerc0009B."},
    {"id": "rn384", "group": "CT ink models", "label": "ResUNet384, 2 donor scrolls", "desc": "Neon's 5-stage whole-letter ResUNet on 384 px tiles, trained from scratch on the same two donors."},
    {"id": "rn128_blur8", "group": "Greek prior on ResUNet128", "label": "Gaussian blur σ = 8 (control)", "desc": "Generic smoothing control: the ResUNet128 map blurred with σ = 8 px."},
    {"id": "rn128_up", "group": "Greek prior on ResUNet128", "label": "LetterSeg upright", "desc": "LetterSeg v1 (trained on Greek papyri and Scroll 1 noise) run on the ResUNet128 map in reading orientation. Output is LetterSeg's ink channel alone."},
    {"id": "rn128_side", "group": "Greek prior on ResUNet128", "label": "LetterSeg sideways 90° (control)", "desc": "The same LetterSeg run on the map turned 90°, then turned back."},
    {"id": "rn128_mirror", "group": "Greek prior on ResUNet128", "label": "LetterSeg mirrored (control)", "desc": "The same LetterSeg run on the mirrored map, then mirrored back."},
    {"id": "rn384_up", "group": "Greek prior on ResUNet384", "label": "LetterSeg upright", "desc": "LetterSeg v1 upright on the ResUNet384 map."},
    {"id": "tta_up_b50", "group": "Blends with argus TTA", "label": "½ argus TTA + ½ LetterSeg upright", "desc": "Average of argus-v3 TTA and LetterSeg upright run on it."},
    {"id": "tta_side_b50", "group": "Blends with argus TTA", "label": "½ argus TTA + ½ LetterSeg sideways", "desc": "Average of argus-v3 TTA and LetterSeg run sideways on it."},
    {"id": "tta_hf_ens", "group": "Blends with argus TTA", "label": "0.7 argus TTA + 0.3 hf-epoch-9", "desc": "Pixel-wise weighted average of the two strongest CT models."},
    {"id": "rn128_v5_up", "group": "LetterSeg v5 (noisy-CT prior)", "label": "ResUNet128 + LetterSeg v5 upright (pure)", "desc": "LetterSeg v5 (ResNet-34 + 2D-RoPE @ 192px, 85% HomerComp + noisy-CT clutter) run upright on ResUNet128."},
    {"id": "rn128_v5_b50", "group": "LetterSeg v5 (noisy-CT prior)", "label": "½ ResUNet128 + ½ LetterSeg v5 upright", "desc": "50/50 blend of ResUNet128 and upright LetterSeg v5 (lifts w060 0.572 -> 0.587 AP / 0.766 AUC)."},
    {"id": "rn128_v5_side", "group": "LetterSeg v5 (noisy-CT prior)", "label": "ResUNet128 + LetterSeg v5 sideways 90° (control)", "desc": "LetterSeg v5 run on ResUNet128 turned 90°, then turned back."},
    {"id": "hf9_v5_b50", "group": "LetterSeg v5 (noisy-CT prior)", "label": "½ hf-epoch-9 + ½ LetterSeg v5 upright", "desc": "50/50 blend of Studio hf-epoch-9 and upright LetterSeg v5 (lifts w060 0.578 -> 0.605 AP / 0.724 AUC)."},
    {"id": "tta_v5_up", "group": "LetterSeg v5 (noisy-CT prior)", "label": "argus TTA + LetterSeg v5 upright (pure)", "desc": "Pure upright LetterSeg v5 on argus-v3 TTA (lifts w058 0.763/0.872 -> 0.771 AP / 0.884 AUC)."},
    {"id": "tta_v5_b50", "group": "LetterSeg v5 (noisy-CT prior)", "label": "½ argus TTA + ½ LetterSeg v5 upright", "desc": "50/50 blend of argus-v3 TTA and upright LetterSeg v5."},
    {"id": "st_raw", "group": "Cross-winding self-training (ResUNet384)", "label": "Raw-confidence pseudo-labels", "desc": "ResUNet384 adapted for 300 steps on unlabelled CT of the other winding (50% donor replay), pseudo-labels from its own confident pixels."},
    {"id": "st_greek", "group": "Cross-winding self-training (ResUNet384)", "label": "Greek-prior pseudo-labels", "desc": "As above, with pseudo-labels from LetterSeg run on the map."},
    {"id": "argus_rev", "group": "Reversed-depth nulls", "label": "argus-v3, reversed depth", "desc": "argus-v3 (one pass) on the CT layers in reverse order. Should find nothing.", "null": True},
    {"id": "hf9_rev", "group": "Reversed-depth nulls", "label": "hf-epoch-9, reversed depth", "desc": "Studio hf-epoch-9 on reversed layers.", "null": True},
    {"id": "rn384_rev", "group": "Reversed-depth nulls", "label": "ResUNet384, reversed depth", "desc": "ResUNet384 on reversed layers.", "null": True},
    {"id": "rn384_rev_up", "group": "Reversed-depth nulls", "label": "ResUNet384 reversed + LetterSeg v1 upright", "desc": "LetterSeg v1 upright on the reversed-depth ResUNet384 map: does the Greek prior invent letters from nothing?", "null": True},
    {"id": "rn384_rev_v5_up", "group": "Reversed-depth nulls", "label": "ResUNet384 reversed + LetterSeg v5 upright", "desc": "LetterSeg v5 upright on the reversed-depth ResUNet384 map (null control).", "null": True},
    {"id": "st_rev", "group": "Reversed-depth nulls", "label": "Self-training on reversed depth", "desc": "Neon's cross-winding self-training pipeline run on reversed-depth CT.", "null": True},
]

# LetterSeg runs whose letters (class map, centres) the viewer draws.
# input: a base map computed in export_overnight_letters.py; k: dihedral view (0 upright, 1 turned 90° CCW, 4 mirrored);
# suite: "v1" (default) or "v5"; ink: overlay id whose map is this run's ink output, or None to write m_ls_{id}.jpg
LETTER_RUNS = [
    {"id": "rn128_up", "input": "rn128", "k": 0, "suite": "v1", "ink": "rn128_up", "label": "v1 on ResUNet128, upright"},
    {"id": "rn128_side", "input": "rn128", "k": 1, "suite": "v1", "ink": "rn128_side", "label": "v1 on ResUNet128, turned 90° (control)"},
    {"id": "rn128_mirror", "input": "rn128", "k": 4, "suite": "v1", "ink": "rn128_mirror", "label": "v1 on ResUNet128, mirrored (control)"},
    {"id": "rn384_up", "input": "rn384", "k": 0, "suite": "v1", "ink": "rn384_up", "label": "v1 on ResUNet384, upright"},
    {"id": "tta_up", "input": "argus_tta", "k": 0, "suite": "v1", "ink": None, "label": "v1 on argus-v3 TTA, upright"},
    {"id": "rn384_rev_up", "input": "rn384_rev", "k": 0, "suite": "v1", "ink": "rn384_rev_up", "label": "v1 on reversed-depth ResUNet384 (null)"},
    {"id": "gt_up", "input": "gt", "k": 0, "suite": "v1", "ink": None, "label": "v1 on the ground-truth ink (reference)"},
    {"id": "rn128_v5_up", "input": "rn128", "k": 0, "suite": "v5", "ink": "rn128_v5_up", "label": "v5 on ResUNet128, upright"},
    {"id": "rn128_v5_side", "input": "rn128", "k": 1, "suite": "v5", "ink": "rn128_v5_side", "label": "v5 on ResUNet128, turned 90° (control)"},
    {"id": "rn128_v5_mirror", "input": "rn128", "k": 4, "suite": "v5", "ink": None, "label": "v5 on ResUNet128, mirrored (control)"},
    {"id": "tta_v5_up", "input": "argus_tta", "k": 0, "suite": "v5", "ink": "tta_v5_up", "label": "v5 on argus-v3 TTA, upright"},
    {"id": "tta_v5_side", "input": "argus_tta", "k": 1, "suite": "v5", "ink": None, "label": "v5 on argus-v3 TTA, turned 90° (control)"},
    {"id": "tta_v5_mirror", "input": "argus_tta", "k": 4, "suite": "v5", "ink": None, "label": "v5 on argus-v3 TTA, mirrored (control)"},
    {"id": "rn384_rev_v5_up", "input": "rn384_rev", "k": 0, "suite": "v5", "ink": "rn384_rev_v5_up", "label": "v5 on reversed-depth ResUNet384 (null)"},
    {"id": "gt_v5_up", "input": "gt", "k": 0, "suite": "v5", "ink": None, "label": "v5 on the ground-truth ink (reference)"},
]
