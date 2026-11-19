"""Stricter label files from LetterSeg's trace of the weak map (no labels used): mk_labels.py TAG r1 r2 ...
  strict : ink where LetterSeg's ink output >= 0.6 AND the weak map blurred to 0.3 mm is in its top 10% (two different kinds of evidence agree);
           background where LetterSeg's ink output <= 0.05.
Prints how the labels compare with the standard map (not used to make them). -> outputs/letterseg/lab_strict_<TAG>_<region>.npy"""
import sys, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scorer_loss"); import dense_lib as DL
tag = sys.argv[1]
for r in sys.argv[2:]:
    V = np.load(f"{R}/outputs/letterseg/ink_{tag}_{r}_weak.npy").astype(np.float32); P0 = np.load(f"{R}/outputs/scorer_loss/wtl/P0_{r}.npy").astype(np.float32); ne = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0
    Pb = cv2.GaussianBlur(P0, (0, 0), 30); q = np.quantile(Pb[ne][::50], 0.9); lab = np.zeros(V.shape, np.uint8); lab[(V <= 0.05) & ne] = 1; lab[(V >= 0.6) & (Pb >= q) & ne] = 2; np.save(f"{R}/outputs/letterseg/lab_strict_{tag}_{r}.npy", lab)
    C = DL.canon(r) > 0.5; k = lab == 2; b = lab == 1; print(f"{r} strict labels: ink {k.mean():.3f} of area, {C[k].mean():.2f} real, recall {k[C].mean():.2f}; background {b.mean():.2f} of area, real ink in it {C[b].mean():.3f}; left half ink px {int(k[:, :1536].sum())}")
