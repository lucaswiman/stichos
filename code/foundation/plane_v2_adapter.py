"""Front 3: Comprehensive adapter/readout evaluation for v1 and v2 pretrained CT encoders."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit as sp_logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paris_empty import OUT as EMPTY_OUT
from paris_empty import reference as paris_reg_reference
from paris_visible_align import DATA as PARIS_VIS_DATA
from paris_visible_compare import fixed3_input, match_pairs
from plane_depth_probe import OBJECTS, cohort, features as v1_features
from plane_depth_train import THIN, normalize_depth
from plane_joint_report import grouped, tile_layout
from plane_probe import CACHE as INK_CACHE
from plane_probe import probe as baseline_probe
from plane_probe import score as linear_score
from plane_scale_probe import GAPS as GAP_NPZ
from plane_scale_probe import load_net as load_v1_net
from plane_scale_train import model_for, write_json
from plane_ssl import ROOT, init
from plane_v2_train import PlaneV2Encoder, build_arm

OUT = ROOT / "outputs/foundation/plane_v2_eval"
V1_DIR = ROOT / "outputs/foundation/plane_convergence/patient"
V2_DIR = ROOT / "outputs/foundation/plane_v2"
SEVEN_IDX_11 = (2, 3, 4, 5, 6, 7, 8)  # [-28.8, -19.2, -9.6, 0, +9.6, +19.2, +28.8] in 11-plane cache
SEVEN_IDX_17 = (5, 6, 7, 8, 9, 10, 11)  # same physical depths in 17-plane registered Paris cache
THREE_IDX_17 = (6, 8, 10)  # [-19.2, 0, +19.2] in 17-plane cache


def calibrate_7plane(raw7, q10=None, iqr=None):
    """Build 2-channel 7-plane tensor: [patch-normalized texture, robust-anchored intensity]."""
    raw7 = np.asarray(raw7, dtype=np.float32)
    thin = raw7[:, (1, 3, 5)]
    mu = thin.mean((1, 2, 3), keepdims=True)
    sd = np.maximum(thin.std((1, 2, 3), keepdims=True), 1.0)
    clean = np.clip((raw7 - mu) / sd, -6.0, 6.0)
    if q10 is None or iqr is None:
        sub = raw7[:: max(1, len(raw7) // 5000)].ravel()
        q10, q90 = np.quantile(sub, [0.10, 0.90])
        iqr = max(float(q90 - q10), 15.0)
    cal = np.clip((raw7 - float(q10)) / float(iqr), -3.0, 5.0)
    return np.stack((clean, cal), axis=1).astype(np.float32)


def pool_features_map(f, mode="rich"):
    """Pool (B, C, 12, 12) feature map into compact descriptor vector."""
    c_mean = f[:, :, 5:7, 5:7].mean((2, 3))
    m_mean = f[:, :, 3:9, 3:9].mean((2, 3))
    g_mean = f.mean((2, 3))
    if mode == "mean3":
        return torch.cat([c_mean, m_mean, g_mean], dim=1)
    if mode == "rich":
        c_minus_g = c_mean - g_mean
        m_minus_g = m_mean - g_mean
        m_std = f[:, :, 3:9, 3:9].std((2, 3), unbiased=False)
        g_std = f.std((2, 3), unbiased=False)
        c_max = f[:, :, 5:7, 5:7].amax((2, 3))
        return torch.cat(
            [c_mean, m_mean, g_mean, c_minus_g, m_minus_g, m_std, g_std, c_max], dim=1
        )
    raise ValueError(mode)


@torch.inference_mode()
def extract_features(net, x, pool_mode="rich", is_3d=False, device="cuda", batch_size=128):
    out = []
    for i in range(0, len(x), batch_size):
        p = torch.from_numpy(np.ascontiguousarray(x[i : i + batch_size], dtype=np.float32)).to(device)
        views = []
        for rot in range(4):
            xr = p.rot90(rot, (-2, -1))
            f = net.features(xr)
            views.append(pool_features_map(f, pool_mode))
        out.append(torch.stack(views).mean(0).float().cpu().numpy())
    return np.concatenate(out)


def sample_weights_balanced(groups):
    w = np.zeros(len(groups), dtype=np.float64)
    for g in np.unique(groups):
        m = groups == g
        w[m] = 1.0 / m.sum()
    w *= len(w) / w.sum()
    return w


def fit_loso_logistic(X, y, groups, cs=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0)):
    """Select L2 regularization C via leave-one-scroll-out AP, then refit on all donors."""
    uniq = np.unique(groups)
    cv = {}
    for c in cs:
        aps = []
        for g in uniq:
            te = groups == g
            tr = ~te
            w_tr = sample_weights_balanced(groups[tr])
            sc = StandardScaler().fit(X[tr], sample_weight=w_tr)
            clf = LogisticRegression(C=c, max_iter=800).fit(sc.transform(X[tr]), y[tr], sample_weight=w_tr)
            aps.append(average_precision_score(y[te], clf.decision_function(sc.transform(X[te]))))
        cv[c] = float(np.mean(aps))
    best_c = max(cv, key=cv.get)
    w_all = sample_weights_balanced(groups)
    sc = StandardScaler().fit(X, sample_weight=w_all)
    clf = LogisticRegression(C=best_c, max_iter=800).fit(sc.transform(X), y, sample_weight=w_all)
    return (sc, clf), best_c, cv[best_c]


def fit_scroll_standardized_logistic(X, y, groups, cs=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)):
    """Standardize features WITHIN each scroll/domain before fitting to remove scroll-level mean/scale shift."""
    X_norm = np.empty_like(X, dtype=np.float32)
    for g in np.unique(groups):
        m = groups == g
        mu = X[m].mean(0, keepdims=True)
        sd = np.maximum(X[m].std(0, keepdims=True), 1e-5)
        X_norm[m] = (X[m] - mu) / sd
    uniq = np.unique(groups)
    cv = {}
    for c in cs:
        aps = []
        for g in uniq:
            te = groups == g
            tr = ~te
            w_tr = sample_weights_balanced(groups[tr])
            clf = LogisticRegression(C=c, max_iter=800).fit(X_norm[tr], y[tr], sample_weight=w_tr)
            aps.append(average_precision_score(y[te], clf.decision_function(X_norm[te])))
        cv[c] = float(np.mean(aps))
    best_c = max(cv, key=cv.get)
    w_all = sample_weights_balanced(groups)
    clf = LogisticRegression(C=best_c, max_iter=800).fit(X_norm, y, sample_weight=w_all)
    return clf, best_c, cv[best_c]


def score_scroll_standardized(clf, X, groups=None):
    """Standardize features within each evaluation domain/tile before applying domain-invariant weights."""
    if groups is None:
        mu = X.mean(0, keepdims=True)
        sd = np.maximum(X.std(0, keepdims=True), 1e-5)
        return clf.decision_function((X - mu) / sd)
    out = np.empty(len(X), dtype=np.float64)
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= 8:
            mu = X[m].mean(0, keepdims=True)
            sd = np.maximum(X[m].std(0, keepdims=True), 1e-5)
            out[m] = clf.decision_function((X[m] - mu) / sd)
        else:
            mu = X.mean(0, keepdims=True)
            sd = np.maximum(X.std(0, keepdims=True), 1e-5)
            out[m] = clf.decision_function((X[m] - mu) / sd)
    return out


def ct_material_stats(raw3):
    """Compact raw-CT material descriptors for the dedicated P(sheet_material) gate."""
    raw3 = np.asarray(raw3, dtype=np.float32)
    mean = raw3.mean((1, 2, 3))
    std = raw3.std((1, 2, 3))
    log_std = np.log1p(std)
    q10 = np.quantile(raw3.reshape(len(raw3), -1), 0.10, axis=1)
    q90 = np.quantile(raw3.reshape(len(raw3), -1), 0.90, axis=1)
    occ = (raw3 > 20.0).mean((1, 2, 3))
    return np.column_stack([mean, std, log_std, q10, q90, occ])


def fit_material_gate(donor_raw3, gap_raw3_train):
    """Train dedicated P(sheet_material) classifier on donor sheets vs empty/near-empty gaps."""
    X_pos = ct_material_stats(donor_raw3)
    X_neg = ct_material_stats(gap_raw3_train)
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.r_[np.ones(len(X_pos)), np.zeros(len(X_neg))]
    w = np.r_[np.full(len(X_pos), 0.5 / len(X_pos)), np.full(len(X_neg), 0.5 / len(X_neg))] * len(y)
    sc = StandardScaler().fit(X, sample_weight=w)
    clf = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X), y, sample_weight=w)
    return sc, clf


def eval_specimen_pairs(scores, pairs, tiles, historical=False):
    delta = scores[..., pairs[:, 0]] - scores[..., pairs[:, 1]]
    wins = (delta > 0) + 0.5 * (delta == 0)
    uniq = np.unique(tiles)
    means = np.array([wins[..., tiles == t].mean() for t in uniq])
    return float(grouped(means, tile_layout(uniq)) if historical else means.mean())


def load_registered_paris():
    """Load 39 registered Paris pairs (17-plane ct24), keeping only valid matched sites."""
    with np.load(PARIS_VIS_DATA / "registered_patches.npz", allow_pickle=False) as pack:
        sites, ct24, valid, depth_um = (
            pack["site_ids"],
            pack["ct24"],
            pack["valid"],
            pack["depth_um"],
        )
    idx3 = tuple(int(np.abs(depth_um - t).argmin()) for t in (-19.2, 0.0, 19.2))
    idx7 = tuple(
        int(np.abs(depth_um - t).argmin())
        for t in (-28.8, -19.2, -9.6, 0.0, 9.6, 19.2, 28.8)
    )
    valid = valid & np.isfinite(ct24[:, :, idx7]).all(axis=(1, 2, 3, 4))
    rows = json.loads((PARIS_VIS_DATA / "published_sites.json").read_text())
    rows = rows["sites"] if isinstance(rows, dict) else rows
    pairs, regions, _ = match_pairs(rows, sites.tolist(), valid)
    keep, inverse = np.unique(pairs, return_inverse=True)
    pairs = inverse.reshape(-1, 2)
    return ct24[keep], pairs, regions, idx3, idx7


def evaluate_encoder(tag, net, is_3d, data_bundle, reg_paris, optical_bundle, gap_bundle, do_finetune=False):
    """Evaluate an encoder across all benchmarks with multiple adapter recipes."""
    standard, strict, tests, paris, _ = data_bundle
    x_don11, _, y_don, own_don = standard
    x_par11, _, par_tiles = paris
    ct24_reg, reg_pairs, reg_regions, reg_idx3, reg_idx7 = reg_paris

    # Prepare encoder inputs for each dataset
    def prep(arr11_or_17, is_17=False):
        if is_3d:
            idx = reg_idx7 if is_17 else SEVEN_IDX_11
            return calibrate_7plane(arr11_or_17[:, idx])
        idx = reg_idx3 if is_17 else THIN
        return fixed3_input(arr11_or_17[:, idx])

    inp_don = prep(x_don11)
    inp_par = prep(x_par11)
    inp_reg = [prep(ct24_reg[:, dst], is_17=True) for dst in range(2)]
    inp_specs = {obj: prep(tests[obj][0]) for obj in OBJECTS}

    # Z-flip sensitivity check on 512 donor samples
    rng = np.random.default_rng(0)
    sub = rng.choice(len(y_don), min(512, len(y_don)), replace=False)
    x_sub = inp_don[sub]
    x_sub_flip = np.flip(x_sub, axis=2 if is_3d else 1).copy()

    res = {"tag": tag, "is_3d": is_3d, "recipes": {}}

    for pool_mode in ("mean3", "rich"):
        f_don = extract_features(net, inp_don, pool_mode=pool_mode, is_3d=is_3d)
        f_par = extract_features(net, inp_par, pool_mode=pool_mode, is_3d=is_3d)
        f_reg = [extract_features(net, r, pool_mode=pool_mode, is_3d=is_3d) for r in inp_reg]
        f_specs = {obj: extract_features(net, inp_specs[obj], pool_mode=pool_mode, is_3d=is_3d) for obj in OBJECTS}

        # Recipe 1: Standard baseline C=0.01 (for mean3) or LOSO-CV C (for rich)
        if pool_mode == "mean3":
            head = baseline_probe(f_don, y_don, own_don)
            best_c = 0.01
            # Compute LOSO donor AP
            aps = []
            for o in np.unique(own_don):
                m = own_don == o
                h = baseline_probe(f_don[~m], y_don[~m], own_don[~m])
                aps.append(average_precision_score(y_don[m], linear_score(h, f_don[m])))
            donor_ap = float(np.mean(aps))
            rname = "baseline_mean3_C001"
        else:
            head, best_c, donor_ap = fit_loso_logistic(f_don, y_don, own_don)
            rname = "rich_pool_loso_cv"

        # Z-flip sensitivity on this head
        f_s = extract_features(net, x_sub, pool_mode=pool_mode, is_3d=is_3d)
        f_sf = extract_features(net, x_sub_flip, pool_mode=pool_mode, is_3d=is_3d)
        ls, lsf = linear_score(head, f_s), linear_score(head, f_sf)
        z_corr = float(np.corrcoef(ls, lsf)[0, 1])
        z_mad = float(np.abs(ls - lsf).mean() / max(ls.std(), 1e-6))

        # Evaluate rolled benchmarks
        par_pred = linear_score(head, f_par).reshape(-1, 2)
        par_hist = eval_specimen_pairs(par_pred.ravel(), np.arange(len(par_pred) * 2).reshape(-1, 2), par_tiles, historical=True)
        reg_scores = np.stack([linear_score(head, fr) for fr in f_reg])
        par_reg = eval_specimen_pairs(reg_scores, reg_pairs, reg_regions, historical=False)

        spec_hist, spec_mat = {}, {}
        for obj in OBJECTS:
            _, _, labels, matches = tests[obj]
            sc_o = linear_score(head, f_specs[obj])
            spec_hist[obj] = eval_specimen_pairs(sc_o, matches["histogram"][0], matches["histogram"][1])
            spec_mat[obj] = eval_specimen_pairs(sc_o, matches["material"][0], matches["material"][1])

        rec = {
            "best_c": best_c,
            "donor_loso_ap": donor_ap,
            "z_flip_corr": z_corr,
            "z_flip_rel_mad": z_mad,
            "paris_reg39": par_reg,
            "paris_hist861": par_hist,
            "spec_hist_mean": float(np.mean(list(spec_hist.values()))),
            "spec_mat_mean": float(np.mean(list(spec_mat.values()))),
            "spec_hist": spec_hist,
            "spec_mat": spec_mat,
        }

        # Optical fragments (only for 3-plane encoders since optical.npy has 3 planes)
        if not is_3d and optical_bundle is not None:
            opt_x, opt_y, opt_f = optical_bundle
            tr = np.isin(opt_f, [1, 2, 6])
            own_o = np.where(opt_f == 6, "PHerc0051", "PHercParis2")
            f_opt_tr = extract_features(net, opt_x[tr], pool_mode=pool_mode, is_3d=False)
            opt_head = baseline_probe(f_opt_tr, opt_y[tr], own_o[tr]) if pool_mode == "mean3" else fit_loso_logistic(f_opt_tr, opt_y[tr], own_o[tr])[0]
            opt_res = {}
            for fid in (4, 5):
                m = opt_f == fid
                f_te = extract_features(net, opt_x[m], pool_mode=pool_mode, is_3d=False)
                opt_res[f"frag{fid}_opt_head"] = float(average_precision_score(opt_y[m], linear_score(opt_head, f_te)))
                opt_res[f"frag{fid}_rolled_head"] = float(average_precision_score(opt_y[m], linear_score(head, f_te)))
            rec["optical"] = opt_res

            # Gap specificity (raw vs factorized sheet-material gate!)
            if gap_bundle is not None:
                gap_train_raw, gap_eval_raw, gap_eval_near, hold_raw, hold_y = gap_bundle
                f_gap = extract_features(net, fixed3_input(gap_eval_raw), pool_mode=pool_mode, is_3d=False)
                f_hold = extract_features(net, fixed3_input(hold_raw), pool_mode=pool_mode, is_3d=False)
                g_score = linear_score(head, f_gap)
                h_score = linear_score(head, f_hold)
                raw_gap_auc = float(roc_auc_score(np.r_[np.ones((hold_y == 1).sum()), np.zeros(gap_eval_near.sum())], np.r_[h_score[hold_y == 1], g_score[gap_eval_near]]))
                # Factorized gate: train P(sheet) on donor raw3 vs coarse/fine empty gaps (disjoint from holdout_gap!)
                gate = fit_material_gate(x_don11[:, THIN], gap_train_raw)
                p_sheet_h = gate[1].predict_proba(gate[0].transform(ct_material_stats(hold_raw)))[:, 1]
                p_sheet_g = gate[1].predict_proba(gate[0].transform(ct_material_stats(gap_eval_raw)))[:, 1]
                # Combined probability P(sheet) * P(ink | sheet)
                comb_h = p_sheet_h * expit(h_score)
                comb_g = p_sheet_g * expit(g_score)
                gated_gap_auc = float(roc_auc_score(np.r_[np.ones((hold_y == 1).sum()), np.zeros(gap_eval_near.sum())], np.r_[comb_h[hold_y == 1], comb_g[gap_eval_near]]))
                rec["gap_specificity"] = {
                    "raw_ink_vs_nearempty_auc": raw_gap_auc,
                    "gated_ink_vs_nearempty_auc": gated_gap_auc,
                    "raw_nearempty_calls_at_0.5": int((g_score[gap_eval_near] >= 0).sum()),
                    "gated_nearempty_calls_at_0.5": int((comb_g[gap_eval_near] >= 0.5).sum()),
                    "n_nearempty": int(gap_eval_near.sum()),
                }

        res["recipes"][rname] = rec
        print(
            f"  [{tag:16s} | {rname:22s}] donorAP={donor_ap:.3f} | reg39={par_reg:.3f} hist861={par_hist:.3f} "
            f"| specH={rec['spec_hist_mean']:.3f} specM={rec['spec_mat_mean']:.3f} | zFlipR={z_corr:.3f}"
            + (f" | opt4/5={rec['optical']['frag4_opt_head']:.3f}/{rec['optical']['frag5_opt_head']:.3f}" if "optical" in rec else "")
            + (f" | gapAUC={rec['gap_specificity']['raw_ink_vs_nearempty_auc']:.2f}->{rec['gap_specificity']['gated_ink_vs_nearempty_auc']:.2f}" if "gap_specificity" in rec else ""),
            flush=True,
        )

        # Recipe 2 (on rich features): Within-domain standardized logistic (kills scroll-level shift!)
        if pool_mode == "rich":
            clf_ds, c_ds, ap_ds = fit_scroll_standardized_logistic(f_don, y_don, own_don)
            par_pred_ds = score_scroll_standardized(clf_ds, f_par).reshape(-1, 2)
            par_hist_ds = eval_specimen_pairs(par_pred_ds.ravel(), np.arange(len(par_pred_ds) * 2).reshape(-1, 2), par_tiles, historical=True)
            reg_scores_ds = np.stack([score_scroll_standardized(clf_ds, fr) for fr in f_reg])
            par_reg_ds = eval_specimen_pairs(reg_scores_ds, reg_pairs, reg_regions, historical=False)
            sh_ds, sm_ds = {}, {}
            for obj in OBJECTS:
                _, _, _, matches = tests[obj]
                sc_o = score_scroll_standardized(clf_ds, f_specs[obj])
                sh_ds[obj] = eval_specimen_pairs(sc_o, matches["histogram"][0], matches["histogram"][1])
                sm_ds[obj] = eval_specimen_pairs(sc_o, matches["material"][0], matches["material"][1])
            rec_ds = {
                "best_c": c_ds,
                "donor_loso_ap": ap_ds,
                "paris_reg39": par_reg_ds,
                "paris_hist861": par_hist_ds,
                "spec_hist_mean": float(np.mean(list(sh_ds.values()))),
                "spec_mat_mean": float(np.mean(list(sm_ds.values()))),
            }
            res["recipes"]["rich_scroll_standardized"] = rec_ds
            print(
                f"  [{tag:16s} | {'rich_scroll_std':22s}] donorAP={ap_ds:.3f} | reg39={par_reg_ds:.3f} hist861={par_hist_ds:.3f} "
                f"| specH={rec_ds['spec_hist_mean']:.3f} specM={rec_ds['spec_mat_mean']:.3f}",
                flush=True,
            )

            # Recipe 3 (3-plane only): Joint optical + rolled multi-domain adapter
            if not is_3d and optical_bundle is not None:
                opt_x, opt_y, opt_f = optical_bundle
                tr = np.isin(opt_f, [1, 2, 6])
                own_o = np.where(opt_f == 6, "PHerc0051", "PHercParis2")
                f_opt_tr = extract_features(net, opt_x[tr], pool_mode="rich", is_3d=False)
                # Standardize each domain separately, then pool with balanced weights!
                X_joint = np.concatenate([f_don, f_opt_tr], axis=0)
                y_joint = np.concatenate([y_don, opt_y[tr]], axis=0)
                g_joint = np.concatenate([own_don, own_o[tr]], axis=0)
                clf_j, c_j, _ = fit_scroll_standardized_logistic(X_joint, y_joint, g_joint)
                j_par_hist = eval_specimen_pairs(
                    score_scroll_standardized(clf_j, f_par).ravel(),
                    np.arange(len(f_par)).reshape(-1, 2),
                    par_tiles,
                    historical=True,
                )
                j_par_reg = eval_specimen_pairs(
                    np.stack([score_scroll_standardized(clf_j, fr) for fr in f_reg]),
                    reg_pairs,
                    reg_regions,
                )
                j_sh = {
                    obj: eval_specimen_pairs(
                        score_scroll_standardized(clf_j, f_specs[obj]),
                        tests[obj][3]["histogram"][0],
                        tests[obj][3]["histogram"][1],
                    )
                    for obj in OBJECTS
                }
                j_sm = {
                    obj: eval_specimen_pairs(
                        score_scroll_standardized(clf_j, f_specs[obj]),
                        tests[obj][3]["material"][0],
                        tests[obj][3]["material"][1],
                    )
                    for obj in OBJECTS
                }
                j_opt = {}
                for fid in (4, 5):
                    m = opt_f == fid
                    f_te = extract_features(net, opt_x[m], pool_mode="rich", is_3d=False)
                    j_opt[f"frag{fid}"] = float(
                        average_precision_score(opt_y[m], score_scroll_standardized(clf_j, f_te))
                    )
                res["recipes"]["joint_optical_rolled"] = {
                    "best_c": c_j,
                    "paris_reg39": j_par_reg,
                    "paris_hist861": j_par_hist,
                    "spec_hist_mean": float(np.mean(list(j_sh.values()))),
                    "spec_mat_mean": float(np.mean(list(j_sm.values()))),
                    "optical": j_opt,
                }
                print(
                    f"  [{tag:16s} | {'joint_optical_rolled':22s}] reg39={j_par_reg:.3f} hist861={j_par_hist:.3f} "
                    f"| specH={np.mean(list(j_sh.values())):.3f} specM={np.mean(list(j_sm.values())):.3f} "
                    f"| opt4/5={j_opt['frag4']:.3f}/{j_opt['frag5']:.3f}",
                    flush=True,
                )

    # Recipe 4: Selective Fine-Tuning (top 2 blocks + mix + rich-pool head) with scan-transfer augmentations!
    if do_finetune:
        res["recipes"]["selective_finetune_aug"] = run_selective_finetune(
            net, is_3d, inp_don, y_don, own_don, inp_par, par_tiles, inp_reg, reg_pairs, reg_regions, inp_specs, tests, optical_bundle
        )
        rft = res["recipes"]["selective_finetune_aug"]
        print(
            f"  [{tag:16s} | {'selective_finetune':22s}] donorAP={rft['donor_loso_ap']:.3f} | reg39={rft['paris_reg39']:.3f} "
            f"hist861={rft['paris_hist861']:.3f} | specH={rft['spec_hist_mean']:.3f} specM={rft['spec_mat_mean']:.3f}"
            + (f" | opt4/5={rft['optical']['frag4']:.3f}/{rft['optical']['frag5']:.3f}" if "optical" in rft else ""),
            flush=True,
        )

    return res


def run_selective_finetune(base_net, is_3d, inp_don, y_don, own_don, inp_par, par_tiles, inp_reg, reg_pairs, reg_regions, inp_specs, tests, optical_bundle):
    """Unfreeze top 2 transformer blocks + mix + rich-pool head with scan-transfer augmentations (NO z-flip)."""
    import copy

    def make_trainable():
        m = copy.deepcopy(base_net).cuda()
        for p in m.parameters():
            p.requires_grad_(False)
        for blk in m.blocks[-2:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in m.norm.parameters():
            p.requires_grad_(True)
        for p in m.mix.parameters():
            p.requires_grad_(True)
        # Infer rich feature dim
        with torch.no_grad():
            dummy = torch.zeros((1, *inp_don.shape[1:]), device="cuda")
            fdim = pool_features_map(m.features(dummy), "rich").shape[1]
        head = nn.Sequential(nn.LayerNorm(fdim), nn.Dropout(0.3), nn.Linear(fdim, 1)).cuda()
        return m, head

    def augment(xb):
        # 90-deg in-plane rotation, random gain/offset, Gaussian noise (NO z-flip!)
        k = int(torch.randint(4, (1,)).item())
        if k:
            xb = xb.rot90(k, (-2, -1))
        if torch.rand(1).item() < 0.5:
            xb = xb.flip(-1)
        gain = 1.0 + 0.15 * torch.randn(len(xb), *([1] * (xb.ndim - 1)), device=xb.device)
        bias = 0.15 * torch.randn(len(xb), *([1] * (xb.ndim - 1)), device=xb.device)
        xb = xb * gain + bias + 0.10 * torch.randn_like(xb)
        return xb

    @torch.inference_mode()
    def predict_ft(m, head, arr, batch_size=128):
        m.eval(); head.eval()
        out = []
        for i in range(0, len(arr), batch_size):
            p = torch.from_numpy(np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float32)).cuda()
            views = [pool_features_map(m.features(p.rot90(r, (-2, -1))), "rich") for r in range(4)]
            f = torch.stack(views).mean(0)
            out.append(head(f)[:, 0].float().cpu().numpy())
        return np.concatenate(out)

    def fit_one(keep_mask, steps=600, check_mask=None):
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        m, head = make_trainable()
        params = [p for p in m.parameters() if p.requires_grad] + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.05)
        groups = [np.flatnonzero(keep_mask & (own_don == s)) for s in np.unique(own_don[keep_mask])]
        tx = torch.from_numpy(inp_don).cuda()
        ty = torch.from_numpy(y_don.astype(np.float32)).cuda()
        best_ap, best_step = -1.0, steps
        for step in range(1, steps + 1):
            m.train(); head.train()
            ids = np.concatenate([rng.choice(g, 24) for g in groups])
            xb = augment(tx[ids])
            with torch.autocast("cuda", torch.bfloat16):
                f = pool_features_map(m.features(xb), "rich")
                logits = head(f)[:, 0]
                loss = F.binary_cross_entropy_with_logits(logits, ty[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if check_mask is not None and step in (150, 300, 450, 600):
                p = predict_ft(m, head, inp_don[check_mask])
                ap = float(average_precision_score(y_don[check_mask], p))
                if ap > best_ap:
                    best_ap, best_step = ap, step
        return m, head, best_ap, best_step

    # LOSO step selection across the 3 donors
    step_votes, fold_aps = [], []
    for o in np.unique(own_don):
        te = own_don == o
        _, _, ap, bst = fit_one(~te, steps=600, check_mask=te)
        fold_aps.append(ap)
        step_votes.append(bst)
    chosen_steps = int(np.median(step_votes))
    m_full, head_full, _, _ = fit_one(np.ones(len(y_don), bool), steps=chosen_steps)

    par_pred = predict_ft(m_full, head_full, inp_par)
    par_hist = eval_specimen_pairs(par_pred, np.arange(len(par_pred)).reshape(-1, 2), par_tiles, historical=True)
    reg_sc = np.stack([predict_ft(m_full, head_full, r) for r in inp_reg])
    par_reg = eval_specimen_pairs(reg_sc, reg_pairs, reg_regions)
    sh, sm = {}, {}
    for obj in OBJECTS:
        sc_o = predict_ft(m_full, head_full, inp_specs[obj])
        sh[obj] = eval_specimen_pairs(sc_o, tests[obj][3]["histogram"][0], tests[obj][3]["histogram"][1])
        sm[obj] = eval_specimen_pairs(sc_o, tests[obj][3]["material"][0], tests[obj][3]["material"][1])
    out = {
        "chosen_steps": chosen_steps,
        "donor_loso_ap": float(np.mean(fold_aps)),
        "paris_reg39": par_reg,
        "paris_hist861": par_hist,
        "spec_hist_mean": float(np.mean(list(sh.values()))),
        "spec_mat_mean": float(np.mean(list(sm.values()))),
    }
    if not is_3d and optical_bundle is not None:
        opt_x, opt_y, opt_f = optical_bundle
        out["optical"] = {}
        for fid in (4, 5):
            m = opt_f == fid
            out["optical"][f"frag{fid}"] = float(average_precision_score(opt_y[m], predict_ft(m_full, head_full, opt_x[m])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2-steps", type=int, default=16000)
    p.add_argument("--finetune", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    print("Loading benchmark datasets...", flush=True)
    data_bundle = cohort()
    reg_paris = load_registered_paris()
    opt_x = np.load(INK_CACHE / "optical.npy", mmap_mode="r")
    with np.load(INK_CACHE / "optical_sites.npz") as d:
        optical_bundle = (opt_x, d["label"], d["obj"])

    # Gap bundle: train gate on coarse/fine empty gaps; evaluate on holdout_gap near-empty vs holdout positives
    with np.load(GAP_NPZ) as gz, np.load(EMPTY_OUT / "scores.npz") as ez:
        gap_train_raw = np.concatenate(
            [gz["coarse"][ez["coarse_stats"][:, 1] <= 0.05], gz["fine"][ez["fine_stats"][:, 1] <= 0.05]],
            axis=0,
        )
    with np.load(ROOT / "data/plane_angles/holdout_gap.npz") as hg:
        gap_eval_raw = hg["images"][:, 0]
    gap_rows = json.loads((ROOT / "outputs/foundation/plane_angles/holdout_gap_sites.json").read_text())
    gap_eval_near = np.array([r["occupancy"] > 0 for r in gap_rows])
    with np.load(ROOT / "data/plane_angles/holdout.npz") as hh:
        hold_raw = hh["images"][:, 0]
        hold_ids = hh["ids"].tolist()
    h_meta = {r["site_id"]: r["label"] for r in json.loads((ROOT / "outputs/foundation/plane_angles/holdout.json").read_text())}
    hold_y = np.array([h_meta[s] for s in hold_ids])
    gap_bundle = (gap_train_raw, gap_eval_raw, gap_eval_near, hold_raw, hold_y)

    all_results = {}
    # 1. Existing v1 100,800 medium checkpoint + random control
    jobs = [
        ("v1_med_100800", load_v1_net("medium", V1_DIR / "medium_decay_100800.pt", "cuda"), False, True),
        ("v1_med_random", model_for("medium", 31).cuda().eval(), False, False),
    ]
    # 2. New v2 checkpoints (and random controls) if present
    for arm, is_3d in (("v1_matched", False), ("v2_3plane", False), ("v2_7plane", True)):
        ck = V2_DIR / f"{arm}_{args.v2_steps}.pt"
        if ck.exists():
            net = build_arm(arm, 31).cuda()
            net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
            net.eval()
            jobs.append((f"{arm}_{args.v2_steps}", net, is_3d, arm != "v1_matched"))
            jobs.append((f"{arm}_random", build_arm(arm, 31).cuda().eval(), is_3d, False))

    for tag, net, is_3d, ft_ok in jobs:
        print(f"\n=== Evaluating {tag} (is_3d={is_3d}) ===", flush=True)
        all_results[tag] = evaluate_encoder(
            tag, net, is_3d, data_bundle, reg_paris, optical_bundle, gap_bundle, do_finetune=(args.finetune and ft_ok)
        )

    write_json(OUT / "adapter_results.json", all_results)
    print(f"\nSaved full Front 2/3 results to {OUT / 'adapter_results.json'}", flush=True)


if __name__ == "__main__":
    main()
