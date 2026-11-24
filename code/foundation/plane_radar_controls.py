"""Front 1: Decisive radar controls (3-seed random backbones, z*(y,x) alignment, skip ablation)."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paris_visible_align import COARSE, ROOT
from paris_visible_compare import fixed3_input
from plane_angles import NativeSampler
from plane_depth_probe import donor_sites, features
from plane_probe import CACHE as INK_CACHE
from plane_probe import probe, score
from plane_radar_bearing import evaluate as eval_bearing
from plane_radar_bearing import predict as predict_bearing
from plane_radar_bearing import vector_features
from plane_radar_evaluate import arrays, learn, summary, walking_setup
from plane_radar_reconstruct import CELL, SHAPE, detrend, operator, responses
from plane_radar_scan import APERTURES, DATA, DIRECT, OUT as RADAR_OUT
from plane_radar_scan import PITCH, SIDE, TIMES, generator, looks
from plane_scale_probe import load_net
from plane_scale_train import model_for, write_json

OUT = ROOT / "outputs/foundation/plane_radar_controls"
TRAIN = ROOT / "outputs/foundation/plane_convergence/patient"
RANDOM_SEEDS = (0, 1, 31)
ALIGN_Z = np.arange(-8, 9) * 9.6  # 17 planes: -76.8 to +76.8 um, step 9.6 um


def load_rows():
    return [
        r
        for f in ("windows.json", "confirmation_windows.json", "bearing_windows.json")
        for r in json.loads((RADAR_OUT / f).read_text())
    ]


@torch.inference_mode()
def features_ablation(net, x, mode="full", device="cuda", batch_size=128):
    """Extract 144-d features with optional skip/transformer ablation."""
    out = []
    for i in range(0, len(x), batch_size):
        p = torch.from_numpy(np.ascontiguousarray(x[i : i + batch_size], dtype=np.float32)).to(device)
        views = []
        for rot in range(4):
            xr = p.rot90(rot, (-2, -1))
            low = net.stem(xr)
            tok = net.tokens(low).flatten(2).transpose(1, 2)
            tok = (
                net.norm(net.blocks(tok + net.position))
                .transpose(1, 2)
                .reshape(-1, tok.shape[2], 6, 6)
            )
            tok_up = torch.nn.functional.interpolate(
                tok, (12, 12), mode="bilinear", align_corners=False
            )
            if mode == "no_tok":
                tok_up = torch.zeros_like(tok_up)
            elif mode == "no_low":
                low = torch.zeros_like(low)
            f = net.mix(torch.cat((low, tok_up), 1))
            views.append(
                torch.cat(
                    [
                        f[:, :, 5:7, 5:7].mean((2, 3)),
                        f[:, :, 3:9, 3:9].mean((2, 3)),
                        f.mean((2, 3)),
                    ],
                    dim=1,
                )
            )
        out.append(torch.stack(views).mean(0).float().cpu().numpy())
    return np.concatenate(out)


def run_skip_ablation():
    """Part 1C: Quantify how much optical & rolled donor performance comes from conv skip vs transformer."""
    print("\n=== PART 1C: SKIP-CONNECTION vs TRANSFORMER ABLATION ===", flush=True)
    optical = np.load(INK_CACHE / "optical.npy", mmap_mode="r")
    with np.load(INK_CACHE / "optical_sites.npz") as d:
        y_opt, frags = d["label"], d["obj"]
    tr_opt = np.isin(frags, [1, 2, 6])
    own_opt = np.where(frags == 6, "PHerc0051", "PHercParis2")

    (x_don, _, y_don, own_don), _, _ = donor_sites()
    x_don3 = fixed3_input(x_don[:, (3, 5, 7)])

    results = {}
    models = {
        "medium_100800": load_net("medium", TRAIN / "medium_decay_100800.pt", "cuda"),
        "large_100800": load_net("large", TRAIN / "large_decay_100800.pt", "cuda"),
        "medium_random31": model_for("medium", 31).cuda().eval(),
    }
    for name, net in models.items():
        results[name] = {}
        for mode in ("full", "no_tok", "no_low"):
            # Optical fragments 4 & 5
            f_tr = features_ablation(net, optical[tr_opt], mode=mode)
            head_opt = probe(f_tr, y_opt[tr_opt], own_opt[tr_opt])
            opt_ap = {}
            for fid in (4, 5):
                m = frags == fid
                f_te = features_ablation(net, optical[m], mode=mode)
                opt_ap[f"frag{fid}"] = float(average_precision_score(y_opt[m], score(head_opt, f_te)))
            # Leave-one-donor-out rolled AP
            f_don = features_ablation(net, x_don3, mode=mode)
            don_ap = {}
            for o in np.unique(own_don):
                m = own_don == o
                h = probe(f_don[~m], y_don[~m], own_don[~m])
                don_ap[str(o)] = float(average_precision_score(y_don[m], score(h, f_don[m])))
            results[name][mode] = {
                "optical": opt_ap,
                "donor_macro_ap": float(np.mean(list(don_ap.values()))),
                "donor_by_scroll": don_ap,
            }
            print(
                f"  {name:16s} [{mode:6s}] | frag4={opt_ap['frag4']:.3f} frag5={opt_ap['frag5']:.3f} | donor_ap={results[name][mode]['donor_macro_ap']:.3f}",
                flush=True,
            )
    return results


def estimate_sheet_interface(ct_stack):
    """Estimate smooth local sheet-to-gap height z*(y, x) in um from (13, 13, 17) CT mean profiles."""
    # ct_stack: (13, 13, 17) at ALIGN_Z (-76.8 to +76.8 um, step 9.6 um)
    # Smooth slightly laterally (sigma=1.0 cell = 19.2 um) to stabilize interface estimate
    smooth = gaussian_filter(ct_stack.astype(np.float64), sigma=(1.0, 1.0, 0.7))
    # Sheet interior peaks around z ~ -38 um and drops toward +z gap around +38 um.
    # Find steepest negative gradient dI/dz within [-48, +48] um (indices 3..13)
    dz = np.gradient(smooth, 9.6, axis=2)  # (13, 13, 17)
    search_lo, search_hi = 3, 14  # [-48.0, +48.0] um
    sub = -dz[:, :, search_lo:search_hi]  # positive where density falls going +z
    best_i = np.argmax(sub, axis=2) + search_lo
    # Parabolic sub-step refinement
    yy, xx = np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij")
    c0 = -dz[yy, xx, best_i]
    cm = -dz[yy, xx, np.clip(best_i - 1, 0, len(ALIGN_Z) - 1)]
    cp = -dz[yy, xx, np.clip(best_i + 1, 0, len(ALIGN_Z) - 1)]
    denom = 2.0 * (cm - 2.0 * c0 + cp)
    delta = np.where(np.abs(denom) > 1e-6, np.clip((cm - cp) / denom, -0.5, 0.5), 0.0)
    z_star = ALIGN_Z[best_i] + delta * 9.6
    # Extra mild spatial regularization so z* represents smooth surface geometry
    z_star_smooth = gaussian_filter(z_star, sigma=1.0)
    return z_star.ravel(), z_star_smooth.ravel()


def fit_random_donor_heads():
    """Fit identical donor logistic readouts on PHerc0814/0841/1667 for 3 untrained medium seeds."""
    (x_don, _, y_don, own_don), _, _ = donor_sites()
    models = {}
    for seed in RANDOM_SEEDS:
        net = model_for("medium", seed).cuda().eval()
        f = features(net, x_don, "fixed3", "cuda", 128)
        sc, logit = probe(f, y_don, own_don)
        w = logit.coef_[0] / sc.scale_
        b = float(logit.intercept_[0] - sc.mean_ @ w)
        models[f"rand_{seed}"] = (net, w.astype(np.float32), b)
        print(f"  Fitted donor head for untrained medium seed={seed}", flush=True)
    return models


def run_sweep_and_aligned_controls():
    """Parts 1A & 1B: 3-seed random-backbone sweep control + z*(y,x) interface-aligned dense mapping."""
    print("\n=== PARTS 1A & 1B: RANDOM SWEEP CONTROL + z*(y,x) INTERFACE ALIGNMENT ===", flush=True)
    rows = load_rows()
    n = len(rows)
    region = np.array([r["region"] for r in rows])
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "calibration"])
    test = np.array([i for i, r in enumerate(rows) if r["split"] != "calibration"])

    # Load pretrained medium (100,800) + 3 random medium models
    models = fit_random_donor_heads()
    med_net = load_net("medium", TRAIN / "medium_decay_100800.pt", "cuda")
    with np.load(TRAIN / "readout_medium_plateau.npz") as z:
        models["pretrained"] = (med_net, z["site_weights"].astype(np.float32), float(z["site_bias"]))

    sampler = NativeSampler(COARSE, 80)
    sampler.volume.fetch = False

    # Precompute 17-plane sampler offsets (all at z=0 relative to provided centers, we shift centers along normal)
    # Wait: NativeSampler samples (-19.2, 0, +19.2) around each center!
    # So to get a dense 17-plane profile at z in [-76.8..+76.8] um, we can sample 17 centers per site at step 9.6 um,
    # OR even faster: sample 6 non-overlapping 3-plane slabs (18 planes) or 17 single-plane queries!
    # Actually, 169 sites x 6 slabs = 1,014 queries — smaller than the 2,288 sweep queries!
    # Wait: sampling 6 slabs at centers z_c in (-57.6, -38.4, -19.2, 0, +19.2, +38.4, +57.6)?
    # Even cleaner: sample 17 slabs centered at ALIGN_Z = (-76.8..+76.8 step 9.6)? No, we only need
    # 17 single planes -> 6 triplets cover z = (-76.8,-57.6,-38.4), (-67.2,-48.0,-28.8), (-19.2,0,+19.2),
    # (-9.6,+9.6,+28.8), (+38.4,+57.6,+76.8), (+28.8,+48.0,+67.2) -> exact 17 planes in ONLY 6*169 = 1,014 queries!
    # Let's map each of the 17 ALIGN_Z indices cleanly to 6 triplets of (center_z, plane_idx):
    # ALIGN_Z[k] = (-8 + k) * 9.6 for k=0..16.
    # Each NativeSampler call gives (c - 19.2, c, c + 19.2) = (k-2, k, k+2) in units of 9.6 um!
    # So center indices k_c in [2, 3, 8, 9, 14, 15] cover:
    #   k_c=2 -> {0, 2, 4}
    #   k_c=3 -> {1, 3, 5}
    #   k_c=8 -> {6, 8, 10}
    #   k_c=9 -> {7, 9, 11}
    #   k_c=14 -> {12, 14, 16}
    #   k_c=15 -> {13, 15, (17)} -> exact full coverage of all 17 planes k=0..16!
    # Wait: let's also keep exact index map!
    center_ks = [2, 3, 8, 9, 14, 15]
    plane_source = {}
    for ci, kc in enumerate(center_ks):
        for pi, dk in enumerate((-2, 0, 2)):
            k = kc + dk
            if 0 <= k < len(ALIGN_Z) and k not in plane_source:
                plane_source[k] = (ci, pi)
    assert len(plane_source) == len(ALIGN_Z)

    cache_path = OUT / "controls_cache.npz"
    OUT.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        print(f"Loading cached controls from {cache_path}", flush=True)
        cached = dict(np.load(cache_path, allow_pickle=False))
    else:
        t0 = time.monotonic()
        rand_sweeps = {f"rand_{s}": [] for s in RANDOM_SEEDS}
        rand_direct = {f"rand_{s}": [] for s in RANDOM_SEEDS}
        # Aligned & nominal dense stacks:
        # At every site (169), store:
        #   - z_star (raw & smooth)
        #   - ct_profile_nom (169, 17), ct_std_nom (169, 17)
        #   - ct_profile_aligned (169, 11) at z* + [-48..+48 step 9.6]
        #   - pretrained & random logits at nominal z in [-57.6, -38.4, -19.2, 0, +19.2, +38.4, +57.6]
        #   - pretrained & random logits at z*-aligned offsets [-38.4, -19.2, 0, +19.2, +38.4]
        #   - pretrained 144-d features at nominal z=0, z*-aligned z*=0, and z*+[-19.2, 0, +19.2]
        NOM_Z = np.array([-57.6, -38.4, -19.2, 0.0, 19.2, 38.4, 57.6])
        ALN_OFF = np.array([-38.4, -19.2, 0.0, 19.2, 38.4])
        rec = {
            "z_star": [],
            "z_star_smooth": [],
            "ct_mean_nom": [],
            "ct_std_nom": [],
            "ct_mean_aln": [],
            "ct_std_aln": [],
            "pre_feat_nom0": [],
            "pre_feat_aln0": [],
            "pre_feat_nom_pm38": [],  # mean at +38.4 minus -38.4
            "pre_feat_aln_pm19": [],  # concat at z*-19.2, z*, z*+19.2 (or diff)
        }
        for mk in models:
            rec[f"logit_nom_{mk}"] = []
            rec[f"logit_aln_{mk}"] = []

        torch.set_float32_matmul_precision("high")
        for idx_w, row in enumerate(rows):
            name = row["name"]
            with np.load(DATA / f"{name}_geometry.npz") as g:
                centers, axes = g["centers"], g["axes"]
            mid = len(centers) // 2
            origin, basis = centers[mid], axes[mid]
            directions = looks(name)

            # 1) Exact radar sweep + direct coordinates (identical to plane_radar_scan.py)
            coords = (
                APERTURES[:, None, None, :]
                + directions[None, :, None, 0, :] * TIMES[None, None, :, None]
            )
            sweep_c = (coords.reshape(-1, 3) @ basis) / PITCH + origin
            sf = (
                np.broadcast_to(
                    directions[None, :, None, :, :], (*coords.shape[:-1], 3, 3)
                ).reshape(-1, 3, 3)
                @ basis
            )
            direct_c = np.repeat(centers, DIRECT, axis=0)
            df = (directions[None, :DIRECT] @ axes[:, None]).reshape(-1, 3, 3)
            raw_sw, ok_sw = sampler.sample(
                np.concatenate([sweep_c, direct_c]),
                np.eye(3) / PITCH,
                np.concatenate([sf, df]),
            )
            assert ok_sw.all(), f"Missing chunks for {name}"
            x_sw = fixed3_input(raw_sw)
            count = int(np.prod(SHAPE))
            for s in RANDOM_SEEDS:
                mk = f"rand_{s}"
                net, w, b = models[mk]
                f = features(net, x_sw, "legacy_joint", "cuda", 256)
                sc_all = f @ w + b
                rand_sweeps[mk].append(sc_all[:count].reshape(SHAPE).astype(np.float32))
                rand_direct[mk].append(sc_all[count:].reshape(-1, DIRECT).astype(np.float32))

            # 2) Dense 17-plane surface-parallel stack on the 169 grid sites
            # centers: (169, 3), axes: (169, 3, 3) with axes[:, 0] = unit normal in voxels?
            # Check: in plane_radar_scan, basis is unit vectors, and / PITCH converts um to voxels!
            dense_c = np.concatenate(
                [centers + (ALIGN_Z[kc] / PITCH) * axes[:, 0] for kc in center_ks], axis=0
            )
            dense_f = np.tile(axes, (len(center_ks), 1, 1))
            raw_d, ok_d = sampler.sample(dense_c, np.eye(3) / PITCH, dense_f)
            assert ok_d.all(), f"Missing dense chunks for {name}"
            raw_d = raw_d.reshape(len(center_ks), len(centers), 3, 24, 24)
            # Reassemble full 17-plane stack: (169, 17, 24, 24)
            stack17 = np.empty((len(centers), len(ALIGN_Z), 24, 24), dtype=np.float32)
            for k, (ci, pi) in plane_source.items():
                stack17[:, k] = raw_d[ci, :, pi]

            ct_m17 = stack17.mean((2, 3))  # (169, 17)
            ct_s17 = stack17.std((2, 3))
            z_star_raw, z_star_sm = estimate_sheet_interface(ct_m17.reshape(SIDE, SIDE, len(ALIGN_Z)))
            rec["z_star"].append(z_star_raw.astype(np.float32))
            rec["z_star_smooth"].append(z_star_sm.astype(np.float32))
            rec["ct_mean_nom"].append(ct_m17.astype(np.float32))
            rec["ct_std_nom"].append(ct_s17.astype(np.float32))

            # Interpolate 3-plane slabs linearly along depth from stack17 (fast & exact at 9.6 um spacing!)
            def extract_3plane_at(z_centers_um):
                # z_centers_um: (169,) -> returns (169, 3, 24, 24) at z_c + (-19.2, 0, +19.2)
                out3 = np.empty((len(centers), 3, 24, 24), dtype=np.float32)
                for pi, dz in enumerate((-19.2, 0.0, 19.2)):
                    pos = (z_centers_um + dz - ALIGN_Z[0]) / 9.6
                    pos = np.clip(pos, 0.0, len(ALIGN_Z) - 1.0001)
                    j = np.floor(pos).astype(int)
                    frac = (pos - j)[:, None, None]
                    idx_n = np.arange(len(centers))
                    out3[:, pi] = (1.0 - frac) * stack17[idx_n, j] + frac * stack17[idx_n, j + 1]
                return out3

            # Aligned CT profiles at z_star_sm + [-48..+48 step 9.6] (11 planes)
            aln_zs = np.arange(-5, 6) * 9.6
            ct_m_aln = np.empty((len(centers), len(aln_zs)), dtype=np.float32)
            ct_s_aln = np.empty((len(centers), len(aln_zs)), dtype=np.float32)
            idx_n = np.arange(len(centers))
            for zi, off in enumerate(aln_zs):
                pos = np.clip((z_star_sm + off - ALIGN_Z[0]) / 9.6, 0.0, len(ALIGN_Z) - 1.0001)
                j = np.floor(pos).astype(int)
                frac = pos - j
                ct_m_aln[:, zi] = (1.0 - frac) * ct_m17[idx_n, j] + frac * ct_m17[idx_n, j + 1]
                ct_s_aln[:, zi] = (1.0 - frac) * ct_s17[idx_n, j] + frac * ct_s17[idx_n, j + 1]
            rec["ct_mean_aln"].append(ct_m_aln)
            rec["ct_std_aln"].append(ct_s_aln)

            # Build nominal slabs (7 offsets) & z*-aligned slabs (5 offsets)
            nom_slabs = np.concatenate(
                [extract_3plane_at(np.full(len(centers), z0)) for z0 in NOM_Z], axis=0
            )
            aln_slabs = np.concatenate(
                [extract_3plane_at(z_star_sm + z0) for z0 in ALN_OFF], axis=0
            )
            x_nom = fixed3_input(nom_slabs)
            x_aln = fixed3_input(aln_slabs)

            for mk, (net, w, b) in models.items():
                f_nom = features(net, x_nom, "legacy_joint", "cuda", 256)
                f_aln = features(net, x_aln, "legacy_joint", "cuda", 256)
                l_nom = (f_nom @ w + b).reshape(len(NOM_Z), len(centers)).T  # (169, 7)
                l_aln = (f_aln @ w + b).reshape(len(ALN_OFF), len(centers)).T  # (169, 5)
                rec[f"logit_nom_{mk}"].append(l_nom.astype(np.float32))
                rec[f"logit_aln_{mk}"].append(l_aln.astype(np.float32))
                if mk == "pretrained":
                    fn = f_nom.reshape(len(NOM_Z), len(centers), 144)
                    fa = f_aln.reshape(len(ALN_OFF), len(centers), 144)
                    rec["pre_feat_nom0"].append(fn[3].astype(np.float32))  # z=0
                    rec["pre_feat_aln0"].append(fa[2].astype(np.float32))  # z*=0
                    rec["pre_feat_nom_pm38"].append((fn[5] - fn[1]).astype(np.float32))  # +38.4 - -38.4
                    rec["pre_feat_aln_pm19"].append((fa[3] - fa[1]).astype(np.float32))  # z*+19.2 - z*-19.2

            if (idx_w + 1) % 30 == 0 or idx_w == n - 1:
                print(
                    f"  Processed {idx_w + 1}/{n} windows ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        cached = {
            **{f"sw_{k}": np.stack(v) for k, v in rand_sweeps.items()},
            **{f"dr_{k}": np.stack(v) for k, v in rand_direct.items()},
            **{k: np.stack(v) for k, v in rec.items()},
        }
        np.savez_compressed(cache_path, **cached)
        print(f"Saved controls cache to {cache_path}", flush=True)

    # ===== EVALUATE 1A: RANDOM BACKBONES THROUGH FULL SWEEP, MAP & BEARING PIPELINE =====
    print("\n--- 1A RESULTS: PRETRAINED vs 3-SEED UNTRAINED RANDOM BACKBONES (59 TEST REGIONS) ---", flush=True)
    a = arrays(rows)
    y, known = (a[k].reshape(n, -1) for k in ("ink", "known"))

    # Build profiles, dipoles, and bearing features for random seeds
    sweep_results = {}
    bearing_results = {}
    dipole_aucs = {}

    # Pretrained references from stored sweeps
    pre_sw_all = []
    ct_sw_all = []
    dirs_all, dist_all, taper_all, pts_all, tang_all = [], [], [], [], []
    for i, r in enumerate(rows):
        with np.load(DATA / f"{r['name']}_sweeps.npz") as s, np.load(DATA / f"{r['name']}_geometry.npz") as g:
            pts, dirs = s["grid_local"], s["directions"]
            axes = g["axes"]
            _, dist, taper = operator(pts, dirs)
            dirs_all.append(dirs)
            dist_all.append(dist)
            taper_all.append(taper)
            pts_all.append(pts)
            tang_all.append(axes[:, 1:] @ axes[len(axes) // 2].T)
            pre_sw_all.append(s["medium"][: int(np.prod(SHAPE))].reshape(SHAPE))
            ct_sw_all.append(s["ct_mean"][: int(np.prod(SHAPE))].reshape(SHAPE))

    def eval_dipole(sw_list, mask_mode="all"):
        aucs = []
        vals_out = []
        for i in test:
            sw = sw_list[i]
            dirs, dist, taper = dirs_all[i], dist_all[i], taper_all[i]
            normals = dirs[:, 0, 0]
            sign = np.where(normals >= 0, 1.0, -1.0)
            m = (np.abs(normals) >= 2 / 3) if mask_mode == "tangent" else np.ones(len(normals), bool)

            def ev(o):
                idx = (dist + o * sign[None, :, None] - TIMES[0]) / CELL
                ins = (idx >= 0) & (idx <= len(TIMES) - 1)
                j = np.clip(np.floor(idx).astype(int), 0, len(TIMES) - 2)
                f = np.clip(idx - j, 0, 1)
                v = np.take_along_axis(sw, j, axis=2) * (1 - f) + np.take_along_axis(sw, j + 1, axis=2) * f
                wt = (taper * ins)[:, m]
                return (wt * v[:, m]).sum((0, 1)) / np.maximum(wt.sum((0, 1)), 1e-8)

            d = ev(57.6) - ev(-57.6)
            vals_out.append(d)
            aucs.append(roc_auc_score(y[i, known[i]], d[known[i]]))
        return np.array(aucs), vals_out

    ct_dip_aucs, ct_dip_vals = eval_dipole(ct_sw_all, "tangent")
    pre_dip_aucs, pre_dip_vals = eval_dipole(pre_sw_all, "all")
    dipole_aucs["ct_tan_dipole"] = summary(ct_dip_aucs, region[test])
    dipole_aucs["pretrained_dipole"] = summary(pre_dip_aucs, region[test])

    # Pretrained learned Ridge map (exact same spec as plane_radar_evaluate.py)
    ct_fields = [a[k] for k in ("ct_mean_profiles", "ct_std_profiles", "ct_center_profiles")]
    z_ct, _ = learn(ct_fields, y, known, region, train)
    auc_ct_ridge = np.array([roc_auc_score(y[i, known[i]], z_ct[i, known[i]]) for i in test])
    z_pre_sw, _ = learn([a["medium_profiles"]], y, known, region, train)
    auc_pre_ridge = np.array([roc_auc_score(y[i, known[i]], z_pre_sw[i, known[i]]) for i in test])
    z_pre_comb, _ = learn(ct_fields + [a["medium_profiles"]], y, known, region, train)
    auc_pre_comb = np.array([roc_auc_score(y[i, known[i]], z_pre_comb[i, known[i]]) for i in test])
    sweep_results["ct_profiles_ridge"] = summary(auc_ct_ridge, region[test])
    sweep_results["pretrained_profiles_ridge"] = summary(auc_pre_ridge, region[test])
    sweep_results["pretrained_plus_ct_ridge"] = summary(auc_pre_comb, region[test])

    # Evaluate each random seed on identical sweep profiles, dipoles, and residualized dipoles
    rand_ridge_aucs = []
    rand_comb_aucs = []
    rand_dip_aucs_all = []
    rand_orth_aucs_all = []
    for s in RANDOM_SEEDS:
        mk = f"rand_{s}"
        sw_arr = cached[f"sw_{mk}"]
        profs = np.stack(
            [responses(sw_arr[i], dist_all[i], taper_all[i], dirs_all[i]) for i in range(n)]
        )
        # Scrambled control for this random seed
        profs_scr = []
        for i, r in enumerate(rows):
            roll = generator("range-control:" + r["name"]).integers(3, len(TIMES) - 2, size=SHAPE[:2])
            scr = np.take_along_axis(
                sw_arr[i], (np.arange(len(TIMES)) + roll[:, :, None]) % len(TIMES), axis=2
            )
            profs_scr.append(responses(scr, dist_all[i], taper_all[i], dirs_all[i]))
        profs_scr = np.stack(profs_scr)

        z_r, _ = learn([profs], y, known, region, train)
        z_rs, _ = learn([profs_scr], y, known, region, train)
        z_rc, _ = learn(ct_fields + [profs], y, known, region, train)
        auc_r = np.array([roc_auc_score(y[i, known[i]], z_r[i, known[i]]) for i in test])
        auc_rs = np.array([roc_auc_score(y[i, known[i]], z_rs[i, known[i]]) for i in test])
        auc_rc = np.array([roc_auc_score(y[i, known[i]], z_rc[i, known[i]]) for i in test])
        rand_ridge_aucs.append(auc_r)
        rand_comb_aucs.append(auc_rc)

        d_auc, d_vals = eval_dipole(sw_arr, "all")
        rand_dip_aucs_all.append(d_auc)
        # Residualized on ct_tan_dipole
        orth_a = []
        for j, i in enumerate(test):
            m = known[i]
            rz = (d_vals[j] - d_vals[j][m].mean()) / (d_vals[j][m].std() + 1e-8)
            cz = (ct_dip_vals[j] - ct_dip_vals[j][m].mean()) / (ct_dip_vals[j][m].std() + 1e-8)
            beta = (rz[m] @ cz[m]) / (cz[m] @ cz[m] + 1e-8)
            orth_a.append(roc_auc_score(y[i, m], (rz - beta * cz)[m]))
        rand_orth_aucs_all.append(np.array(orth_a))

        sweep_results[f"{mk}_profiles_ridge"] = summary(auc_r, region[test])
        sweep_results[f"{mk}_scrambled_ridge"] = summary(auc_rs, region[test])
        sweep_results[f"{mk}_plus_ct_ridge"] = summary(auc_rc, region[test])
        sweep_results[f"pretrained_minus_{mk}_ridge"] = summary(auc_pre_ridge - auc_r, region[test])
        dipole_aucs[f"{mk}_dipole"] = summary(d_auc, region[test])
        dipole_aucs[f"{mk}_dipole_orth_ct"] = summary(orth_a, region[test])
        print(
            f"  {mk}: ridge={sweep_results[f'{mk}_profiles_ridge']['mean']:.3f} "
            f"(scram={sweep_results[f'{mk}_scrambled_ridge']['mean']:.3f}, +ct={sweep_results[f'{mk}_plus_ct_ridge']['mean']:.3f}), "
            f"dipole={dipole_aucs[f'{mk}_dipole']['mean']:.3f}, orth_ct={dipole_aucs[f'{mk}_dipole_orth_ct']['mean']:.3f}",
            flush=True,
        )

    # Pretrained residualized on ct_tan_dipole + paired pretrained vs mean-of-3-random!
    pre_orth = []
    for j, i in enumerate(test):
        m = known[i]
        pz = (pre_dip_vals[j] - pre_dip_vals[j][m].mean()) / (pre_dip_vals[j][m].std() + 1e-8)
        cz = (ct_dip_vals[j] - ct_dip_vals[j][m].mean()) / (ct_dip_vals[j][m].std() + 1e-8)
        beta = (pz[m] @ cz[m]) / (cz[m] @ cz[m] + 1e-8)
        pre_orth.append(roc_auc_score(y[i, m], (pz - beta * cz)[m]))
    dipole_aucs["pretrained_dipole_orth_ct"] = summary(pre_orth, region[test])
    mean_rand_ridge = np.mean(rand_ridge_aucs, axis=0)
    mean_rand_comb = np.mean(rand_comb_aucs, axis=0)
    mean_rand_dip = np.mean(rand_dip_aucs_all, axis=0)
    sweep_results["random_3seed_mean_ridge"] = summary(mean_rand_ridge, region[test])
    sweep_results["pretrained_minus_random3_ridge"] = summary(auc_pre_ridge - mean_rand_ridge, region[test])
    sweep_results["pretrained_minus_random3_comb"] = summary(auc_pre_comb - mean_rand_comb, region[test])
    dipole_aucs["random_3seed_mean_dipole"] = summary(mean_rand_dip, region[test])
    dipole_aucs["pretrained_minus_random3_dipole"] = summary(pre_dip_aucs - mean_rand_dip, region[test])

    print(
        f"  PRETRAINED: ridge={sweep_results['pretrained_profiles_ridge']['mean']:.3f} (+ct={sweep_results['pretrained_plus_ct_ridge']['mean']:.3f}), "
        f"dipole={dipole_aucs['pretrained_dipole']['mean']:.3f}, orth_ct={dipole_aucs['pretrained_dipole_orth_ct']['mean']:.3f}",
        flush=True,
    )
    print(
        f"  PAIRED PRETRAINED - RANDOM(3-seed mean): "
        f"ridge={sweep_results['pretrained_minus_random3_ridge']['mean']:+.3f} {sweep_results['pretrained_minus_random3_ridge']['ci']}, "
        f"dipole={dipole_aucs['pretrained_minus_random3_dipole']['mean']:+.3f} {dipole_aucs['pretrained_minus_random3_dipole']['ci']}",
        flush=True,
    )

    # Bearing comparison for random vs pretrained
    from plane_radar_bearing import extract as extract_b

    b_windows = [extract_b(r) for r in rows]
    for i, w in enumerate(b_windows):
        name = rows[i]["name"]
        shift = generator("bearing-control:" + name).integers(3, len(TIMES) - 2, size=SHAPE[:2])
        for s in RANDOM_SEEDS:
            mk = f"rand_{s}"
            sw = cached[f"sw_{mk}"][i]
            scr = np.take_along_axis(sw, (np.arange(len(TIMES)) + shift[:, :, None]) % len(TIMES), axis=2)
            w["fields"][mk] = vector_features(sw, dist_all[i], taper_all[i], dirs_all[i], pts_all[i], tang_all[i])
            w["fields"][mk + "_scr"] = vector_features(scr, dist_all[i], taper_all[i], dirs_all[i], pts_all[i], tang_all[i])
            w["fields"][mk + "_lat"] = w["fields"][mk][..., 1::2]
            w["fields"][mk + "_scr_lat"] = w["fields"][mk + "_scr"][..., 1::2]

    for lbl, ks in [
        ("pretrained_med", ["medium"]),
        ("rand_0", ["rand_0"]),
        ("rand_1", ["rand_1"]),
        ("rand_31", ["rand_31"]),
        ("rand_all3", ["rand_0", "rand_1", "rand_31"]),
        ("rand_all3_scr", ["rand_0_scr", "rand_1_scr", "rand_31_scr"]),
        ("rand_all3_scr_lat", ["rand_0_scr_lat", "rand_1_scr_lat", "rand_31_scr_lat"]),
    ]:
        pr = predict_bearing(b_windows, ks)
        bearing_results[lbl] = {}
        for sp in ("test", "confirmation", "bearing_test"):
            idx = [i for i, w in enumerate(b_windows) if w["row"]["split"] == sp]
            regs = np.array([b_windows[i]["row"]["region"] for i in idx])
            per = [eval_bearing(b_windows[i], pr[i]) for i in idx]
            bearing_results[lbl][sp] = summary([p["hit"] for p in per], regs)
        print(
            f"  Bearing {lbl:18s}: test={bearing_results[lbl]['test']['mean']:.3f}, "
            f"conf={bearing_results[lbl]['confirmation']['mean']:.3f}, "
            f"final={bearing_results[lbl]['bearing_test']['mean']:.3f}",
            flush=True,
        )

    # ===== EVALUATE 1B: INTERFACE-ALIGNED z*(y,x) & FEATURE-SPACE MAPPING =====
    print("\n--- 1B RESULTS: z*(y,x) INTERFACE ALIGNMENT & FEATURE-SPACE MAPPING (59 TEST REGIONS) ---", flush=True)
    aligned_results = {}
    # 1. Does z*(y, x) itself predict ink?
    for zkey in ("z_star", "z_star_smooth"):
        aucs = [roc_auc_score(y[i, known[i]], cached[zkey][i, known[i]]) for i in test]
        aligned_results[f"height_{zkey}_auc"] = summary(aucs, region[test])
        print(f"  Local sheet height {zkey:14s} alone AUROC: {aligned_results[f'height_{zkey}_auc']['mean']:.3f} {aligned_results[f'height_{zkey}_auc']['ci']}", flush=True)

    # 2. Raw CT dipole BEFORE vs AFTER z*(y,x) alignment
    # ct_mean_nom: (N, 169, 17) at ALIGN_Z (-76.8..+76.8 step 9.6) -> idx 2=-57.6, idx 14=+57.6, idx 4=-38.4, idx 12=+38.4
    # ct_mean_aln: (N, 169, 11) at z* + [-48..+48 step 9.6] -> idx 1=-38.4, idx 9=+38.4, idx 3=-19.2, idx 7=+19.2, idx 5=0
    for lbl, arr in [
        ("ct_nom_dipole_pm38", cached["ct_mean_nom"][:, :, 12] - cached["ct_mean_nom"][:, :, 4]),
        ("ct_aln_dipole_pm38", cached["ct_mean_aln"][:, :, 9] - cached["ct_mean_aln"][:, :, 1]),
        ("ct_nom_at_0", cached["ct_mean_nom"][:, :, 8]),
        ("ct_aln_at_zstar", cached["ct_mean_aln"][:, :, 5]),
        ("ct_std_nom_at_0", cached["ct_std_nom"][:, :, 8]),
        ("ct_std_aln_at_zstar", cached["ct_std_aln"][:, :, 5]),
    ]:
        aucs = [roc_auc_score(y[i, known[i]], arr[i, known[i]]) for i in test]
        aligned_results[lbl] = summary(aucs, region[test])
        print(f"  {lbl:24s}: AUROC={aligned_results[lbl]['mean']:.3f} {aligned_results[lbl]['ci']}", flush=True)

    # 3. Pretrained vs random donor logits BEFORE vs AFTER z*(y,x) alignment (direct + dipole + learned multi-depth)
    # logit_nom: (N, 169, 7) at [-57.6, -38.4, -19.2, 0, +19.2, +38.4, +57.6]
    # logit_aln: (N, 169, 5) at z* + [-38.4, -19.2, 0, +19.2, +38.4]
    for mk in ("pretrained", "rand_0", "rand_1", "rand_31"):
        ln = cached[f"logit_nom_{mk}"]
        la = cached[f"logit_aln_{mk}"]
        for tag, score_map in [
            (f"{mk}_nom_z0", ln[:, :, 3]),
            (f"{mk}_aln_zstar", la[:, :, 2]),
            (f"{mk}_nom_dip38", ln[:, :, 5] - ln[:, :, 1]),
            (f"{mk}_aln_dip38", la[:, :, 4] - la[:, :, 0]),
        ]:
            aucs = [roc_auc_score(y[i, known[i]], score_map[i, known[i]]) for i in test]
            aligned_results[tag] = summary(aucs, region[test])
        # Learned multi-depth ridge on the 5 aligned depths vs 7 nominal depths
        z_ln, _ = learn([ln], y, known, region, train)
        z_la, _ = learn([la], y, known, region, train)
        aligned_results[f"{mk}_nom_multidepth_ridge"] = summary(
            [roc_auc_score(y[i, known[i]], z_ln[i, known[i]]) for i in test], region[test]
        )
        aligned_results[f"{mk}_aln_multidepth_ridge"] = summary(
            [roc_auc_score(y[i, known[i]], z_la[i, known[i]]) for i in test], region[test]
        )
        print(
            f"  Dense {mk:10s} | nom_z0={aligned_results[f'{mk}_nom_z0']['mean']:.3f}, aln_z*={aligned_results[f'{mk}_aln_zstar']['mean']:.3f}, "
            f"nom_dip38={aligned_results[f'{mk}_nom_dip38']['mean']:.3f}, aln_dip38={aligned_results[f'{mk}_aln_dip38']['mean']:.3f}, "
            f"nom_ridge={aligned_results[f'{mk}_nom_multidepth_ridge']['mean']:.3f}, aln_ridge={aligned_results[f'{mk}_aln_multidepth_ridge']['mean']:.3f}",
            flush=True,
        )

    # 4. Feature-space (144-d, tile-centered, PCA/Ridge) mapping vs scalar-logit mapping!
    for lbl, f_list in [
        ("dense_CT_profile_nom17", [cached["ct_mean_nom"], cached["ct_std_nom"]]),
        ("dense_CT_profile_aln11", [cached["ct_mean_aln"], cached["ct_std_aln"]]),
        ("dense_CT_aln11_plus_zstar", [cached["ct_mean_aln"], cached["ct_std_aln"], cached["z_star_smooth"][..., None]]),
        ("pre_feat144_nom0", [cached["pre_feat_nom0"]]),
        ("pre_feat144_aln0", [cached["pre_feat_aln0"]]),
        ("pre_feat144_nom_all", [cached["pre_feat_nom0"], cached["pre_feat_nom_pm38"]]),
        ("pre_feat144_aln_all", [cached["pre_feat_aln0"], cached["pre_feat_aln_pm19"]]),
        ("pre_feat144_aln_plus_CT_zstar", [cached["pre_feat_aln0"], cached["pre_feat_aln_pm19"], cached["ct_mean_aln"], cached["ct_std_aln"], cached["z_star_smooth"][..., None]]),
    ]:
        z_f, info = learn(f_list, y, known, region, train)
        aucs = [roc_auc_score(y[i, known[i]], z_f[i, known[i]]) for i in test]
        aligned_results[lbl] = {**summary(aucs, region[test]), "cal_auc": info["calibration_auc"]}
        print(
            f"  Feature-map {lbl:32s}: cal={info['calibration_auc']:.3f}, test59={aligned_results[lbl]['mean']:.3f} {aligned_results[lbl]['ci']}",
            flush=True,
        )

    return {
        "sweep_maps": sweep_results,
        "dipoles": dipole_aucs,
        "bearings": bearing_results,
        "interface_aligned": aligned_results,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    skip_res = run_skip_ablation()
    radar_res = run_sweep_and_aligned_controls()
    write_json(OUT / "summary.json", {"skip_ablation": skip_res, **radar_res})
    print(f"\nWrote full Front 1 results to {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
