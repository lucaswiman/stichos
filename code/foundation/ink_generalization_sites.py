"""Derive independent optical sites, CT groove controls, and donor training pairs."""
import argparse
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from ink_generalization_data import DATA, prepare
from original_crackle_evaluate import baseline
from original_crackle_model import load, normalize, scan

BLOCK = 256


def read(i, name):
    return np.load(DATA / str(i) / (str(name) + ".npy"), mmap_mode="r")


def interior(mask, radius):
    return cv2.erode(mask.astype("uint8"), np.ones((2*radius+1, 2*radius+1), "uint8")).astype(bool)


def calibration(yy, xx):
    return ((yy // BLOCK) * 3 + (xx // BLOCK) * 7) % 9 < 2


def safe_blocks(yy, xx):
    return (yy % BLOCK >= 34) & (xx % BLOCK >= 34) & (yy % BLOCK < BLOCK-34) & (xx % BLOCK < BLOCK-34)


def base_scores(i):
    dest = DATA / str(i) / "crackle.npy"
    if dest.exists():
        return
    image = read(i, "28")
    scores = scan(load(0), image)
    scores += scan(load(1), image)
    np.save(dest, scores * .5)


def sites(i, donor=False):
    base_scores(i)
    prepare(i, labels=True)
    material = interior(read(i, "mask") == 255, 12)
    label = read(i, "inklabels")
    pos = material & interior(label == 255, 3)
    neg = material & interior(label == 0, 5)
    image = np.asarray(read(i, "28"))
    scores = read(i, "crackle")
    groove = baseline(image)
    grooved = groove >= np.quantile(groove[::4,::4][material[::4,::4]], .75)
    dest = DATA / str(i)
    np.save(dest / "class.npy", np.where(pos, 2, np.where(neg, 1, 0)).astype("uint8"))
    np.save(dest / "grooved.npy", grooved)
    print("sites", i, pos.sum(), (neg & grooved).sum(), flush=True)
    if not donor:
        return
    # Approximate visible CT brightness and rms on the local neighborhood.
    x = normalize(image)
    mean = cv2.GaussianBlur(x, (0,0), 4)
    std = np.sqrt(np.maximum(cv2.GaussianBlur(x*x,(0,0),4)-mean*mean, 1e-8))
    grid = np.mgrid[36:image.shape[0]-36:6,36:image.shape[1]-36:6].reshape(2,-1).T
    yy, xx = grid.T
    grid = grid[safe_blocks(yy, xx) & ~calibration(yy, xx)]
    yy, xx = grid.T
    bg = grid[neg[yy, xx] & grooved[yy, xx]]
    fg = grid[pos[yy, xx]]
    def desc(coords):
        y,x = coords.T
        return np.column_stack((mean[y,x], std[y,x], groove[y,x]))
    bg_features = desc(bg)
    scale = np.maximum(bg_features.std(0), 1e-8)
    tree = cKDTree(np.column_stack((bg / 100, bg_features / scale)))
    dist, idx = tree.query(np.column_stack((fg / 100, desc(fg) / scale)))
    good = (np.linalg.norm(fg-bg[idx],axis=1) < 220) & (dist < 3.)
    fg, bg = fg[good], bg[idx[good]]
    v = scores[fg[:,0], fg[:,1]]
    np.savez_compressed(dest/"pairs.npz", ink=fg, bare=bg, hard=v <= np.median(v))
    print("matched donor", i, len(fg), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ids", type=int, nargs="+")
    p.add_argument("--donor", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    for i in a.ids:
        sites(i, a.donor)
