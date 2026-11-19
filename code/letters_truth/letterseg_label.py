"""Label file from any ink map with LetterSeg: letterseg_label.py TAG REGION MAP.npy OUT.npy [ink_thr=0.6] [bg_thr=0.1]
uint8 map: 2 = ink (the model's ink output >= ink_thr), 1 = background (<= bg_thr), 0 = unlabelled; nothing outside the scanned surface.
Prints how the labels compare with the standard map (not used to make them)."""
import sys, numpy as np, torch
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scorer_loss")
import letterseg as LS, dense_lib as DL, letterseg_eval_lib as LE
tag, reg, mp, out = sys.argv[1:5]; it = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6; bt = float(sys.argv[6]) if len(sys.argv) > 6 else 0.1
net = LS.load(tag); P = np.load(mp).astype(np.float32); ink, cls, ctr = LE.infer(net, P); V = ink.cpu().numpy(); ne = np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0
lab = np.zeros(V.shape, np.uint8); lab[(V <= bt) & ne] = 1; lab[(V >= it) & ne] = 2; np.save(out, lab); C = DL.canon(reg); k = lab == 2; b = lab == 1; ref = DL.Ref(reg)
print(f"{reg} labels from {mp.split('/')[-1]}: ink {k.mean():.3f} of area, {((C[k] > 0.5).mean() if k.any() else 0):.2f} of it real, recall {k[C > 0.5].mean():.2f}; background {b.mean():.2f} of area, real ink in it {(C[b] > 0.5).mean():.3f}; agreement of the source map {ref(P)['all']:.3f}, of the ink output {ref(V)['all']:.3f}", flush=True)
