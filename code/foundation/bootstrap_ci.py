"""Paired 512x512 block-bootstrap 95% confidence intervals for locked evaluation.

Matches the block-bootstrap methodology in NEON_QUESTIONS_CLAUDE_2026-11-24.md:
- Tiles each winding into non-overlapping 512x512 blocks keeping blocks with >=5% labelled area.
- Precomputes 4,096-bin score histograms per block for fast, exact-within-0.004 AP resampling.
- Resamples blocks jointly across two maps (B=4,000 resamples, fixed seed) to report paired delta AP CIs.
- For PHerc0841 (48 tiles), resamples tiles jointly with replacement (B=4,000).
"""

import numpy as np


def _hist_ap_from_counts(pos_h, neg_h):
    """Compute Average Precision from descending-score positive/negative histograms (shape (..., n_bins))."""
    tp = np.cumsum(pos_h[..., ::-1], axis=-1)
    fp = np.cumsum(neg_h[..., ::-1], axis=-1)
    tot_pos = tp[..., -1:]
    prec = tp / np.maximum(tp + fp, 1e-12)
    d_rec = pos_h[..., ::-1] / np.maximum(tot_pos, 1e-12)
    return (prec * d_rec).sum(axis=-1)


def _block_hists_2d(prob, ink, mask, block_size=512, min_frac=0.05, n_bins=4096):
    """Build per-block (pos_hist, neg_hist) on valid finite pixels of a 2D winding crop."""
    h, w = mask.shape
    valid = mask & np.isfinite(prob)
    p = np.clip(np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    # Quantize to [0, n_bins - 1]
    bins = np.clip((p * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)
    pos_list, neg_list = [], []
    for y0 in range(0, h, block_size):
        y1 = min(h, y0 + block_size)
        for x0 in range(0, w, block_size):
            x1 = min(w, x0 + block_size)
            m = valid[y0:y1, x0:x1]
            if m.mean() < min_frac:
                continue
            b = bins[y0:y1, x0:x1][m]
            y = ink[y0:y1, x0:x1][m]
            pos_list.append(np.bincount(b[y], minlength=n_bins).astype(np.float64))
            neg_list.append(np.bincount(b[~y], minlength=n_bins).astype(np.float64))
    return np.stack(pos_list, axis=0), np.stack(neg_list, axis=0)


def _tile_hists_841(probs_48, eval_841, n_bins=4096):
    """Build per-tile (pos_hist, neg_hist) across the 48 PHerc0841 studio tiles."""
    pos_list, neg_list = [], []
    for i, it in enumerate(eval_841):
        m = (it["mask"] > 0) & np.isfinite(probs_48[i])
        if m.sum() == 0:
            continue
        b = np.clip((np.clip(probs_48[i][m], 0.0, 1.0) * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)
        y = it["mask"][m] == 2
        pos_list.append(np.bincount(b[y], minlength=n_bins).astype(np.float64))
        neg_list.append(np.bincount(b[~y], minlength=n_bins).astype(np.float64))
    return np.stack(pos_list, axis=0), np.stack(neg_list, axis=0)


def bootstrap_ap_ci_2d(prob, ink, mask, n_boot=4000, seed=42, block_size=512):
    pos_h, neg_h = _block_hists_2d(prob, ink, mask, block_size=block_size)
    n_blk = len(pos_h)
    pt = float(_hist_ap_from_counts(pos_h.sum(0), neg_h.sum(0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
    # Weight matrix (n_boot, n_blk) via bincount per row
    w = np.zeros((n_boot, n_blk), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_blk)
    np.add.at(w, (rows, idx.ravel()), 1.0)
    aps = _hist_ap_from_counts(w @ pos_h, w @ neg_h)
    lo, hi = np.percentile(aps, [2.5, 97.5])
    return {"ap_boot_pt": pt, "ci95": [float(lo), float(hi)], "n_blocks": int(n_blk)}


def paired_bootstrap_delta_2d(prob_a, prob_b, ink, mask, n_boot=4000, seed=42, block_size=512):
    """Paired delta AP = AP(prob_a) - AP(prob_b) with 95% block-bootstrap CI."""
    pa_pos, pa_neg = _block_hists_2d(prob_a, ink, mask, block_size=block_size)
    pb_pos, pb_neg = _block_hists_2d(prob_b, ink, mask, block_size=block_size)
    n_blk = len(pa_pos)
    pt_a = float(_hist_ap_from_counts(pa_pos.sum(0), pa_neg.sum(0)))
    pt_b = float(_hist_ap_from_counts(pb_pos.sum(0), pb_neg.sum(0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
    w = np.zeros((n_boot, n_blk), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_blk)
    np.add.at(w, (rows, idx.ravel()), 1.0)
    aps_a = _hist_ap_from_counts(w @ pa_pos, w @ pa_neg)
    aps_b = _hist_ap_from_counts(w @ pb_pos, w @ pb_neg)
    deltas = aps_a - aps_b
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": float(pt_a - pt_b),
        "ci95": [float(lo), float(hi)],
        "p_gt_0": float((deltas > 0).mean()),
        "n_blocks": int(n_blk),
    }


def paired_bootstrap_delta_841(probs_a, probs_b, eval_841, n_boot=4000, seed=42):
    """Paired tile-bootstrap delta AP = AP(probs_a) - AP(probs_b) across the 48 PHerc0841 tiles."""
    pa_pos, pa_neg = _tile_hists_841(probs_a, eval_841)
    pb_pos, pb_neg = _tile_hists_841(probs_b, eval_841)
    n_t = len(pa_pos)
    pt_a = float(_hist_ap_from_counts(pa_pos.sum(0), pa_neg.sum(0)))
    pt_b = float(_hist_ap_from_counts(pb_pos.sum(0), pb_neg.sum(0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_t, size=(n_boot, n_t))
    w = np.zeros((n_boot, n_t), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_t)
    np.add.at(w, (rows, idx.ravel()), 1.0)
    deltas = _hist_ap_from_counts(w @ pa_pos, w @ pa_neg) - _hist_ap_from_counts(w @ pb_pos, w @ pb_neg)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": float(pt_a - pt_b),
        "ci95": [float(lo), float(hi)],
        "p_gt_0": float((deltas > 0).mean()),
        "n_tiles": int(n_t),
    }
