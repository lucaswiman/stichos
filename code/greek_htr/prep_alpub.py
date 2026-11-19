"""AL-PUB v2 (Kaggle miswindall/al-pub-v2, Apache 2.0; 205,797 crops of single Greek letters from Oxyrhynchus papyri, 70 x 70 px, labels
by crowd consensus) -> the same format as homercomp_crops128.npz: 128 px windows with the letter filling about two thirds.
A crop is enlarged to 98 px and centred in the window; the border is filled by repeating the crop's edge.
The file name ends in <votes for the label>-<votes cast>; that fraction is kept so doubtful labels can be dropped.
usage: prep_alpub.py  -> data/greek_htr/alpub_crops128.npz (X uint8 [N,128,128], Y, V vote fraction, NV votes cast, M papyrus index)"""
import os, re, glob, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
R = "/home/lucaswiman/personal/scrollprize"; D = f"{R}/data/alpub_v2/datasets/miswindall/al-pub-v2/versions/1/ALPUB_v2/images"
NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho", "LunateSigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega"]
fs = sorted(glob.glob(f"{D}/*/*.jpg")); print(len(fs), "files")
def load(f):
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); g = cv2.resize(g, (98, 98), interpolation=cv2.INTER_CUBIC); return cv2.copyMakeBorder(g, 15, 15, 15, 15, cv2.BORDER_REPLICATE)
with ThreadPoolExecutor(16) as ex: X = np.stack(list(ex.map(load, fs, chunksize=512)))
Y = np.array([NAMES.index(f.split("/")[-2]) for f in fs]); vt = [os.path.basename(f).rsplit("_", 1)[1][:-4].split("-") for f in fs]; V = np.array([int(a) / max(int(b), 1) for a, b in vt], np.float32); NV = np.array([int(b) for a, b in vt])
pid = [re.match(r"(.*?)_\d+_\d+_", os.path.basename(f)).group(1) for f in fs]; u = {p: i for i, p in enumerate(sorted(set(pid)))}; M = np.array([u[p] for p in pid])
np.savez(f"{R}/data/greek_htr/alpub_crops128.npz", X=X, Y=Y, V=V, NV=NV, M=M); print(X.shape, "papyri", len(u), "vote fraction >= 0.7:", int((V >= 0.7).sum()), ">= 0.9:", int((V >= 0.9).sum()))
