"""Evaluate v1 vs v2 pretrained and random encoders on z*(y,x)-aligned Paris 4 mapping & navigation."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paris_visible_align import COARSE, ROOT
from paris_visible_compare import fixed3_input
from plane_angles import NativeSampler
from plane_depth_probe import donor_sites
from plane_radar_controls import ALIGN_Z, OUT as CTRL_OUT, TRAIN as V1_DIR, estimate_sheet_interface, load_rows
from plane_radar_evaluate import learn, metrics as map_metrics, summary, walking_setup
from plane_radar_scan import DATA, PITCH, SIDE
from plane_scale_probe import load_net as load_v1_net
from plane_scale_train import model_for, write_json
from plane_v2_adapter import (
    SEVEN_IDX_11,
    THIN,
    calibrate_7plane,
    extract_features,
    fit_loso_logistic,
    score_scroll_standardized,
    fit_scroll_standardized_logistic,
)
from plane_v2_train import OUT as V2_DIR, build_arm

OUT = ROOT / "outputs/foundation/plane_v2_eval"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2-steps", type=int, default=12000)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    rows = load_rows()
    n = len(rows)
    region = np.array([r["region"] for r in rows])
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "calibration"])
    test = np.array([i for i, r in enumerate(rows) if r["split"] != "calibration"])

    # Load ground truth masks and walking setups
    ys, knowns, xyzs = [], [], []
    for r in rows:
        with np.load(DATA / f"{r['name']}_geometry.npz") as g:
            ys.append(g["ink"].ravel())
            knowns.append(g["known"].ravel())
            xyzs.append(g["centers"])
    y = np.stack(ys)
    known = np.stack(knowns)
    walks_test = [walking_setup(y[i], known[i], xyzs[i]) for i in test]

    # Fit donor heads (zero-shot transfer to Paris 4) for each encoder
    (x_don11, _, y_don, own_don), _, _ = donor_sites()
    inp_don3 = fixed3_input(x_don11[:, THIN])
    inp_don7 = calibrate_7plane(x_don11[:, SEVEN_IDX_11])

    encoders = {
        "v1_med_100800": (load_v1_net("medium", V1_DIR / "medium_decay_100800.pt", "cuda"), False),
        "v1_med_random31": (model_for("medium", 31).cuda().eval(), False),
    }
    for arm, is_3d in (("v1_matched", False), ("v2_3plane", False), ("v2_7plane", True)):
        ck = V2_DIR / f"{arm}_{args.v2_steps}.pt"
        if ck.exists():
            net = build_arm(arm, 31).cuda()
            net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
            net.eval()
            encoders[f"{arm}_{args.v2_steps}"] = (net, is_3d)
            if arm != "v1_matched":
                encoders[f"{arm}_random31"] = (build_arm(arm, 31).cuda().eval(), is_3d)

    donor_heads = {}
    for tag, (net, is_3d) in encoders.items():
        f_d = extract_features(net, inp_don7 if is_3d else inp_don3, pool_mode="rich", is_3d=is_3d)
        head_raw, _, _ = fit_loso_logistic(f_d, y_don, own_don)
        head_std, _, _ = fit_scroll_standardized_logistic(f_d, y_don, own_don)
        donor_heads[tag] = (head_raw, head_std)
        print(f"Fitted zero-shot donor heads for {tag} (dim={f_d.shape[1]})", flush=True)

    # Sample dense 17-plane surface-parallel stacks on all 179 windows and extract z*-aligned features
    sampler = NativeSampler(COARSE, 80)
    sampler.volume.fetch = False
    center_ks = [2, 3, 8, 9, 14, 15]
    plane_source = {}
    for ci, kc in enumerate(center_ks):
        for pi, dk in enumerate((-2, 0, 2)):
            k = kc + dk
            if 0 <= k < len(ALIGN_Z) and k not in plane_source:
                plane_source[k] = (ci, pi)

    feats_aln0 = {tag: [] for tag in encoders}
    feats_aln_diff = {tag: [] for tag in encoders}
    zs_raw_logits = {tag: [] for tag in encoders}
    zs_std_logits = {tag: [] for tag in encoders}
    ct_aln_m, ct_aln_s, z_stars = [], [], []

    t0 = time.monotonic()
    for wi, r in enumerate(rows):
        with np.load(DATA / f"{r['name']}_geometry.npz") as g:
            centers, axes = g["centers"], g["axes"]
        dense_c = np.concatenate([centers + (ALIGN_Z[kc] / PITCH) * axes[:, 0] for kc in center_ks], axis=0)
        dense_f = np.tile(axes, (len(center_ks), 1, 1))
        raw_d, ok_d = sampler.sample(dense_c, np.eye(3) / PITCH, dense_f)
        assert ok_d.all()
        raw_d = raw_d.reshape(len(center_ks), len(centers), 3, 24, 24)
        stack17 = np.empty((len(centers), len(ALIGN_Z), 24, 24), dtype=np.float32)
        for k, (ci, pi) in plane_source.items():
            stack17[:, k] = raw_d[ci, :, pi]

        ct_m17 = stack17.mean((2, 3))
        ct_s17 = stack17.std((2, 3))
        _, z_sm = estimate_sheet_interface(ct_m17.reshape(SIDE, SIDE, len(ALIGN_Z)))
        z_stars.append(z_sm.astype(np.float32))

        # Robust window-level CT anchor for 7-plane calibration
        q10, q90 = np.quantile(stack17.ravel()[::16], [0.10, 0.90])
        iqr = max(float(q90 - q10), 15.0)
        idx_n = np.arange(len(centers))

        def interp_planes(z_centers, offsets):
            out = np.empty((len(centers), len(offsets), 24, 24), dtype=np.float32)
            for oi, dz in enumerate(offsets):
                pos = np.clip((z_centers + dz - ALIGN_Z[0]) / 9.6, 0.0, len(ALIGN_Z) - 1.0001)
                j = np.floor(pos).astype(int)
                frac = (pos - j)[:, None, None]
                out[:, oi] = (1.0 - frac) * stack17[idx_n, j] + frac * stack17[idx_n, j + 1]
            return out

        # Aligned CT profile (11 planes)
        aln_off11 = np.arange(-5, 6) * 9.6
        cm_a = np.empty((len(centers), 11), dtype=np.float32)
        cs_a = np.empty((len(centers), 11), dtype=np.float32)
        for zi, off in enumerate(aln_off11):
            pos = np.clip((z_sm + off - ALIGN_Z[0]) / 9.6, 0.0, len(ALIGN_Z) - 1.0001)
            j = np.floor(pos).astype(int)
            frac = pos - j
            cm_a[:, zi] = (1.0 - frac) * ct_m17[idx_n, j] + frac * ct_m17[idx_n, j + 1]
            cs_a[:, zi] = (1.0 - frac) * ct_s17[idx_n, j] + frac * ct_s17[idx_n, j + 1]
        ct_aln_m.append(cm_a)
        ct_aln_s.append(cs_a)

        # Extract z*-aligned 3-plane & 7-plane inputs at z* - 19.2, z*, z* + 19.2
        s3_m = fixed3_input(interp_planes(z_sm - 19.2, (-19.2, 0.0, 19.2)))
        s3_0 = fixed3_input(interp_planes(z_sm, (-19.2, 0.0, 19.2)))
        s3_p = fixed3_input(interp_planes(z_sm + 19.2, (-19.2, 0.0, 19.2)))

        d7 = (-28.8, -19.2, -9.6, 0.0, 9.6, 19.2, 28.8)
        s7_m = calibrate_7plane(interp_planes(z_sm - 19.2, d7), q10, iqr)
        s7_0 = calibrate_7plane(interp_planes(z_sm, d7), q10, iqr)
        s7_p = calibrate_7plane(interp_planes(z_sm + 19.2, d7), q10, iqr)

        for tag, (net, is_3d) in encoders.items():
            inp_m, inp_0, inp_p = (s7_m, s7_0, s7_p) if is_3d else (s3_m, s3_0, s3_p)
            fm = extract_features(net, inp_m, pool_mode="rich", is_3d=is_3d, batch_size=169)
            f0 = extract_features(net, inp_0, pool_mode="rich", is_3d=is_3d, batch_size=169)
            fp = extract_features(net, inp_p, pool_mode="rich", is_3d=is_3d, batch_size=169)
            feats_aln0[tag].append(f0.astype(np.float32))
            feats_aln_diff[tag].append((fp - fm).astype(np.float32))
            (sc, clf), clf_std = donor_heads[tag]
            zs_raw_logits[tag].append(clf.decision_function(sc.transform(f0)).astype(np.float32))
            zs_std_logits[tag].append(score_scroll_standardized(clf_std, f0).astype(np.float32))

        if (wi + 1) % 45 == 0 or wi == n - 1:
            print(f"  Aligned extraction {wi + 1}/{n} ({time.monotonic() - t0:.1f}s)", flush=True)

    ct_aln_m = np.stack(ct_aln_m)
    ct_aln_s = np.stack(ct_aln_s)
    z_stars = np.stack(z_stars)[..., None]

    # Evaluate zero-shot donor logits AND locally calibrated z*-aligned maps + 3-step uphill navigation!
    results = {}
    ct_only_z, _ = learn([ct_aln_m, ct_aln_s, z_stars], y, known, region, train)
    ct_metrics = [map_metrics(ct_only_z[i], y[i], known[i], w) for i, w in zip(test, walks_test, strict=True)]
    ct_aucs = np.array([m["auc"] for m in ct_metrics])
    results["ct_aligned_only"] = {
        "auc": summary(ct_aucs, region[test]),
        "walk_hit": summary([m["walk_hit"] for m in ct_metrics], region[test]),
        "chance_walk": summary([m["chance_walk"] for m in ct_metrics], region[test]),
    }
    print(
        f"\n[ct_aligned_only] test59 AUROC={results['ct_aligned_only']['auc']['mean']:.3f} {results['ct_aligned_only']['auc']['ci']}, "
        f"3-step walk={results['ct_aligned_only']['walk_hit']['mean']:.3f} (chance={results['ct_aligned_only']['chance_walk']['mean']:.3f})",
        flush=True,
    )

    per_model_aucs = {}
    for tag in encoders:
        f0 = np.stack(feats_aln0[tag])
        fd = np.stack(feats_aln_diff[tag])
        lr = np.stack(zs_raw_logits[tag])
        ls = np.stack(zs_std_logits[tag])

        # Zero-shot donor transfer AUROC on z*-aligned Paris 4
        zs_raw_auc = summary([roc_auc_score(y[i, known[i]], lr[i, known[i]]) for i in test], region[test])
        zs_std_auc = summary([roc_auc_score(y[i, known[i]], ls[i, known[i]]) for i in test], region[test])

        # Locally calibrated map (encoder features alone vs encoder + CT + z*)
        z_enc, info_enc = learn([f0, fd], y, known, region, train)
        z_comb, info_comb = learn([f0, fd, ct_aln_m, ct_aln_s, z_stars], y, known, region, train)
        m_enc = [map_metrics(z_enc[i], y[i], known[i], w) for i, w in zip(test, walks_test, strict=True)]
        m_comb = [map_metrics(z_comb[i], y[i], known[i], w) for i, w in zip(test, walks_test, strict=True)]
        a_enc = np.array([m["auc"] for m in m_enc])
        a_comb = np.array([m["auc"] for m in m_comb])
        per_model_aucs[tag] = (a_enc, a_comb)

        results[tag] = {
            "zeroshot_donor_raw_auc": zs_raw_auc,
            "zeroshot_donor_std_auc": zs_std_auc,
            "local_enc_only_auc": summary(a_enc, region[test]),
            "local_enc_only_walk": summary([m["walk_hit"] for m in m_enc], region[test]),
            "local_comb_auc": summary(a_comb, region[test]),
            "local_comb_walk": summary([m["walk_hit"] for m in m_comb], region[test]),
            "comb_minus_ct_auc": summary(a_comb - ct_aucs, region[test]),
        }
        print(
            f"[{tag:18s}] zero-shot(raw/std)={zs_raw_auc['mean']:.3f}/{zs_std_auc['mean']:.3f} | "
            f"local_enc={results[tag]['local_enc_only_auc']['mean']:.3f} (walk={results[tag]['local_enc_only_walk']['mean']:.3f}) | "
            f"local+CT={results[tag]['local_comb_auc']['mean']:.3f} (walk={results[tag]['local_comb_walk']['mean']:.3f}, "
            f"+CT gain={results[tag]['comb_minus_ct_auc']['mean']:+.3f} {results[tag]['comb_minus_ct_auc']['ci']})",
            flush=True,
        )

    # Paired pretrained vs random contrasts on z*-aligned local maps!
    contrasts = {}
    for pre, rnd in [
        ("v1_med_100800", "v1_med_random31"),
        (f"v2_3plane_{args.v2_steps}", "v2_3plane_random31"),
        (f"v2_7plane_{args.v2_steps}", "v2_7plane_random31"),
        (f"v2_3plane_{args.v2_steps}", "v1_med_100800"),
        (f"v2_7plane_{args.v2_steps}", "v1_med_100800"),
    ]:
        if pre in per_model_aucs and rnd in per_model_aucs:
            contrasts[f"{pre}_minus_{rnd}_enc"] = summary(per_model_aucs[pre][0] - per_model_aucs[rnd][0], region[test])
            contrasts[f"{pre}_minus_{rnd}_comb"] = summary(per_model_aucs[pre][1] - per_model_aucs[rnd][1], region[test])
            print(
                f"  CONTRAST {pre} - {rnd}: enc={contrasts[f'{pre}_minus_{rnd}_enc']['mean']:+.3f} {contrasts[f'{pre}_minus_{rnd}_enc']['ci']}, "
                f"comb={contrasts[f'{pre}_minus_{rnd}_comb']['mean']:+.3f} {contrasts[f'{pre}_minus_{rnd}_comb']['ci']}",
                flush=True,
            )

    write_json(OUT / "aligned_paris_results.json", {"models": results, "contrasts": contrasts})
    print(f"\nSaved aligned Paris 4 v1-vs-v2 results to {OUT / 'aligned_paris_results.json'}", flush=True)


if __name__ == "__main__":
    main()
