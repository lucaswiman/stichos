"""Label files from the cross-scroll tracer's map of a Scroll 1 region (xscroll/<TAG>_<region>.npy): xs_labels.py TAG r1 r2 ...
ink = tracer >= 0.6; background = the lowest 40% of the tracer's values on the scanned surface (it rarely goes below 0.1, so a fixed
threshold labels almost nothing). Optionally (kind 'xsls') ink also where LetterSeg's trace (ink_<LSTAG>_<region>_weak.npy) >= 0.6.
-> outputs/letterseg/lab_xsq_<TAG>_<region>.npy; prints agreement with the standard map (not used)."""
import sys, os, numpy as np
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scorer_loss"); import dense_lib as DL
tag = sys.argv[1]
for r in sys.argv[2:]:
    V = np.load(f"{R}/outputs/scorer_loss/xscroll/{tag}_{r}.npy").astype(np.float32); ne = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0; C = DL.canon(r) > 0.5
    q = np.quantile(V[ne][::50], 0.4); lab = np.zeros(V.shape, np.uint8); lab[(V <= q) & ne] = 1; lab[(V >= 0.6) & ne] = 2; np.save(f"{R}/outputs/letterseg/lab_xsq_{tag}_{r}.npy", lab); k = lab == 2; b = lab == 1
    print(f"{r} xsq: ink {k.mean():.3f} of area, {C[k].mean():.2f} real, recall {k[C].mean():.2f}; background {b.mean():.2f} of area (tracer <= {q:.2f}), real ink in it {C[b].mean():.3f}; base rate {C[ne].mean():.2f}")
    f = f"{R}/outputs/letterseg/ink_foldA_{r}_weak.npy"
    if os.path.exists(f) and r in ("r1", "r2", "r7"):
        L = np.load(f).astype(np.float32); lab2 = lab.copy(); lab2[(L >= 0.6) & ne] = 2; np.save(f"{R}/outputs/letterseg/lab_xsls_{tag}_{r}.npy", lab2); k = lab2 == 2; print(f"   with LetterSeg's trace added: ink {k.mean():.3f} of area, {C[k].mean():.2f} real, recall {k[C].mean():.2f}; both agree: {C[(V >= 0.6) & (L >= 0.6) & ne].mean():.2f} real on {((V >= 0.6) & (L >= 0.6) & ne).mean():.3f} of area")
